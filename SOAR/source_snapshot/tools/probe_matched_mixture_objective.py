"""Match the three-parameter residual before explaining a detector regression.

Deterministic image-held-out diagnostic only, never detector/test fitting.
Controls separately change hypothesis space, labels, and reduction proxy.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from diagnose_prototype_predictions import sha256
from probe_multimodal_private_prototypes import unit, image_group_bank, mixture_evidence
from probe_multimodal_seen_preservation import image_fold
from probe_loso_prototype_evidence import balanced_weights
from probe_spatial_boundary_evidence import fit_boundary_probe, query_views
from probe_private_background_evidence import image_weights
from probe_private_proposal_ranking import summarize, pooled_interval


def offset_objective(theta, design, offset, target, weight):
    score = offset + design @ theta
    return (float(weight @ (np.logaddexp(0., score) - target * score)),
            design.T @ (weight * (expit(score) - target)))


def fit_offset(evidence, offset, target, weight, query_evidence, query_offset):
    """Exactly z′=z+aM+bJ+d; no refitting of z or background logit."""
    evidence = np.asarray(evidence, dtype=float); weight = np.asarray(weight, dtype=float)
    if evidence.ndim != 2 or evidence.shape[1] != 2:
        raise ValueError('Exactly two evidence columns required')
    if any(np.asarray(a).shape != (len(evidence),) for a in (offset, target, weight)):
        raise ValueError('Aligned one-dimensional targets, offsets and weights required')
    if (weight < 0).any() or weight.sum() <= 0 or (target < 0).any() or (target > 1).any():
        raise ValueError('Valid BCE weights/targets required')
    weight = weight / weight.sum()
    design = np.c_[evidence, np.ones(len(evidence))]
    query = np.c_[query_evidence, np.ones(len(query_evidence))]
    _, singular, vt = np.linalg.svd(np.sqrt(weight[:, None]) * design, full_matrices=False)
    if len(singular) != 3 or singular[-1] <= singular[0] * max(design.shape) * np.finfo(float).eps:
        raise ValueError('Rank deficient residual, no silent dimension removal')
    transform = vt.T / singular
    x = design @ transform
    result = minimize(offset_objective, np.zeros(3), args=(x, offset, target, weight),
        jac=True, method='L-BFGS-B', options=dict(maxiter=2000, gtol=1e-8, ftol=1e-12))
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError('Offset fit failed: ' + str(result.message))
    theta = transform @ result.x
    scores = query_offset + query @ theta
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite fitted scores')
    return scores, dict(parameters=3, coefficients=theta.tolist(),
        weighted_train_bce=float(result.fun), iterations=int(result.nit),
        grad_norm=float(np.linalg.norm(result.jac)),
        condition=float(singular[0]/singular[-1]),
        query_mean_abs_correction=float(np.mean(np.abs(query @ theta))),
        query_rms_correction=float(np.sqrt(np.mean((query @ theta)**2))))


def label_targets(cache):
    """Raw proposal assignment proxy, decoded validity, and prior quality target.

    Cache omits injected GT and pre-NMS/training-sampled proposals. No claim that
    the proposal proxy replays the sampler or complete original detection loss.
    """
    status = cache['status'][:, 0]
    return dict(validity=(status == 0).astype(float),
                proposal=(cache['raw_iou'] >= .5).astype(float),
                quality=(cache['best_iou'][:, None] >= np.arange(50, 100, 5)[None, :] / 100).mean(1))


def analyze(cache):
    ids = cache['image_id']; folds = image_fold(ids); status = cache['status'][:, 0]
    raw = np.asarray(cache['private_raw'], dtype=float); u = np.asarray(cache['task_basis'], dtype=float)
    x = unit(raw - (raw @ u) @ u.T); logits = np.asarray(cache['logits'], dtype=float)
    target = label_targets(cache)
    names = ('free_validity', 'offset_validity', 'offset_proposal', 'offset_proposal_image', 'offset_quality')
    scores = {name:np.full(len(x), np.nan) for name in names}
    scores['actual_logit'] = logits[:, 0].copy(); fits = []
    for fold in (0, 1):
        query = folds == fold; support = ~query
        sp = support & (status == 0); sn = support & np.isin(status, [1, 2])
        fg = image_group_bank(x[sp], ids[sp], cache['matched_group'][sp, 0])
        bg = image_group_bank(x[sn], ids[sn])
        assert not set(ids[query]) & (set(fg['images']) | set(bg['images']))
        e, _ = mixture_evidence(x, ids, fg, bg, float(cache['logit_scale']))
        wp, wn = balanced_weights(cache['matched_group'][sp, 0], ids[sp], ids[sn])
        ix = np.r_[np.flatnonzero(sp), np.flatnonzero(sn)]
        weights = np.r_[wp, wn]
        fitted = {}
        design = np.c_[logits, e]
        _, scores['free_validity'][query], fitted['free_validity'] = fit_boundary_probe(
            design[ix], target['validity'][ix], weights, design[query])
        for name, label, w in (
            ('offset_validity', 'validity', weights),
            ('offset_proposal', 'proposal', weights),
            ('offset_proposal_image', 'proposal', image_weights(ids[ix])),
            ('offset_quality', 'quality', weights)):
            scores[name][query], fitted[name] = fit_offset(e[ix], logits[ix, 0], target[label][ix], w,
                                                          e[query], logits[query, 0])
        fits.append(dict(query_fold=fold, support_images=len(np.unique(ids[ix])),
            support_detections=len(ix), positive_detections=int(sp.sum()),
            negative_detections=int(sn.sum()), query_images=len(np.unique(ids[query])), fits=fitted,
            proposal_validity_disagreements=int((target['proposal'][ix] != target['validity'][ix]).sum()),
            weighted_target_means={k:float(np.average(v[ix], weights=weights)) for k,v in target.items()}))
    assert all(np.isfinite(v).all() for v in scores.values())
    rows = []
    for group in range(4):
        _, _, views = query_views(cache, group)
        for view, (p, n) in views.items():
            metrics = {k:summarize(v, p, n, ids) for k,v in scores.items()}
            # Primary paired questions, fixed in advance; no threshold/weight scans.
            comparisons = {name:pooled_interval(scores['actual_logit'], scores[name], p, n, ids)
                           for name in ('offset_validity', 'offset_proposal', 'offset_quality')}
            per_fold = {f:{k:summarize(v, p & (folds==f), n & (folds==f), ids) for k,v in scores.items()}
                        for f in (0, 1)}
            rows.append(dict(group=group, view=view, metrics=metrics, versus_actual=comparisons, per_fold=per_fold))
        print(json.dumps(dict(group=group, deltas={r['view']:r['versus_actual'] for r in rows if r['group']==group})), flush=True)
    use = status != 3
    disagreement = (target['proposal'] != target['validity']) & use
    target_audit = dict(nonduplicate_detections=int(use.sum()), disagreement_detections=int(disagreement.sum()),
        disagreement_images=len(np.unique(ids[disagreement])),
        disagreement_fraction=float(disagreement.sum()/use.sum()),
        proxy_positive_but_invalid=int(((target['proposal']==1)&(target['validity']==0)&use).sum()),
        proxy_negative_but_valid=int(((target['proposal']==0)&(target['validity']==1)&use).sum()))
    return fits, rows, target_audit


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('work_dir', type=Path); args = parser.parse_args()
    work = args.work_dir.resolve(); assert json.loads((work/'protocol_audit.json').read_text())['status']=='completed'
    source_path = Path(json.loads((work/'detector_error_report.json').read_text())['json'])
    source = json.loads(source_path.read_text()); assert source['split']=='train only'
    path = Path(source['feature_cache']); assert sha256(path)==source['feature_cache_sha256']
    cache = dict(np.load(path, allow_pickle=False)); fits, rows, target_audit = analyze(cache)
    now = datetime.now().astimezone()
    prefix = Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_matched_mixture_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat = ('Frozen TRAIN post-NMS reference features; no new detector or test fitting. Two complementary '
        'image folds, banks exclude query fold, support scoring excludes own image. Detector already saw '
        'all training groups/images: conditional readout validation, not detector OOD. Free-validity is the '
        'previous five-parameter probe; offset arms are exactly z+aM+bJ+d with original score fixed. '
        'Validity vs proposal arms share identical examples/weights/banks, changing labels only. '
        'Raw proposal max-IoU>=.5 matches assignment rule but not GT injection, proposal sampling or '
        'pre-NMS training distribution. Image-only weights are a separate reduction PROXY, not full '
        'sampler replay. Quality reuses the previously tested threshold-mean target, not a new threshold '
        'scan. This is the final reference cache, not the failed candidate final state (not saved). '
        'All solvers optimize frozen convex diagnostics to numerical convergence; this differs from '
        'joint one-epoch AdamW. Bootstrap is conditional on fixed fits/banks and excludes support and '
        'repeated-selection uncertainty. AUC with original matches is not AP or causal regression proof.')
    payload = dict(date=now.isoformat(), command=' '.join(sys.argv), dataset_root=source['dataset_root'],
        annotation=source['annotation'], split='train only', images=source['images'], gt=source['gt'],
        detections=source['detections'], counts50=source['counts50'], fits=fits, results=rows,
        target_audit=target_audit, caveat=caveat, hashes={str(p.resolve()):sha256(p) for p in
            [path,source_path,Path(__file__)]+[Path(__file__).with_name(k) for k in
             ('probe_multimodal_private_prototypes.py','probe_multimodal_seen_preservation.py',
              'probe_spatial_boundary_evidence.py','probe_loso_prototype_evidence.py',
              'probe_private_proposal_ranking.py')]})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Matched prototype readout and supervision audit','', 'Date: '+payload['date'],
        'Dataset: '+payload['dataset_root'], 'Annotation: '+payload['annotation'], 'Command: '+payload['command'],
        f'Train only: {source["images"]} images, {source["gt"]} GT, {source["detections"]} detections; car includes SUV.',
        caveat,'', '| Group | Stratum | Pos/neg detections | Pos/neg images | Actual AUC | Free validity | Offset validity | Offset proposal | Offset proposal/image | Offset quality |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        m=row['metrics']; a=m['actual_logit']
        if not a['available']: continue
        vals=' | '.join(f'{m[k]["pooled_auc"]:.6f}' for k in
            ('actual_logit','free_validity','offset_validity','offset_proposal','offset_proposal_image','offset_quality'))
        lines.append(f'| {["car","van","truck","bus"][row["group"]]} | {row["view"]} | '
            f'{a["positives"]}/{a["negatives"]} | {a["positive_images"]}/{a["negative_images"]} | {vals} |')
    lines += ['', 'Target disagreement audit: '+json.dumps(target_audit), '',
        '| Original error status | Detections | % detections | Images | % images |', '|---|---:|---:|---:|---:|']
    for name,count in source['counts50'].items():
        lines.append(f'| {name} | {count["detections"]} | {count["detections"]/source["detections"]:.2%} | '
                     f'{count["images"]} | {count["images"]/source["images"]:.2%} |')
    lines += ['', 'Image/group strata overlap. Parameter convergence does not establish end-to-end AP improvement.', '']
    prefix.with_suffix('.md').write_text('\n'.join(lines)); print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__': main()

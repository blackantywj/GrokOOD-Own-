"""Predeclared train-only held-image/group screen for compact spatial evidence."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from diagnose_prototype_predictions import sha256
from probe_actual_detector_errors import masks
from probe_loso_prototype_evidence import balanced_weights, logistic_objective
from probe_private_proposal_ranking import summarize, pooled_interval


def fit_boundary_probe(train, target, weights, query):
    """Same unpenalized logistic objective in an invertibly whitened frame.

    No PCA truncation/ridge or parameter selection: reject deficient rank rather
    than silently changing the hypothesis. Statistics use only support rows.
    Whitening here repairs a CPU diagnostic solver, NOT detector features.
    """
    mean = np.average(train, axis=0, weights=weights)
    std = np.sqrt(np.average((train - mean) ** 2, axis=0, weights=weights))
    std = np.where(std > 1e-12, std, 1.)
    x = np.c_[(train - mean) / std, np.ones(len(train))]
    q = np.c_[(query - mean) / std, np.ones(len(query))]
    _, singular, vt = np.linalg.svd(np.sqrt(weights[:, None]) * x, full_matrices=False)
    tolerance = singular[0] * max(x.shape) * np.finfo(float).eps
    if len(singular) != x.shape[1] or singular[-1] <= tolerance:
        raise ValueError('Rank-deficient support design; no silent dimension removal')
    transform = vt.T / singular
    a, b = x @ transform, q @ transform
    result = minimize(logistic_objective, np.zeros(a.shape[1]), args=(a, target, weights),
                      jac=True, method='L-BFGS-B',
                      options=dict(maxiter=2000, gtol=1e-8, ftol=1e-12))
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError('Whitened diagnostic fit failed: ' + str(result.message))
    return a @ result.x, b @ result.x, dict(converged=True, iterations=int(result.nit),
        weighted_train_bce=float(result.fun), grad_norm=float(np.linalg.norm(result.jac)),
        parameter_norm=float(np.linalg.norm(transform @ result.x)), parameters=len(result.x),
        weighted_design_condition=float(singular[0] / singular[-1]),
        solver='Full-rank invertible support whitening; identical unpenalized logistic objective')


def designs(cache):
    e = np.asarray(cache['boundary'], dtype=float)
    x = np.asarray(cache['factual'], dtype=float)
    u = np.asarray(cache['task_basis'], dtype=float)
    logits = np.asarray(cache['logits'], dtype=float)
    if e.shape != (len(x), 6) or u.shape != (x.shape[1], 4):
        raise ValueError('Expected six boundary descriptors and four common axes')
    c = (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)) @ u
    ec = (e[:, :, None] * c[:, None, :]).reshape(len(x), 24)
    result = dict(refit_logits=logits, boundary=np.c_[logits, e],
                  conditioned_boundary=np.c_[logits, e, ec])
    if not all(np.isfinite(a).all() for a in result.values()):
        raise ValueError('Nonfinite diagnostic inputs')
    return result


def query_views(cache, group):
    sp, sn, views = masks(cache, group)
    # Precise-vs-loose compares already valid .5-matched detections of THIS group.
    # Best all-GT decoded IoU is diagnostic only, never an inference input.
    positive = views['all_errors'][0]
    views['precise_vs_loose'] = (positive & (cache['best_iou'] >= .75),
                                 positive & (cache['best_iou'] < .75))
    return sp, sn, views


def analyze(cache):
    inputs = designs(cache); ids = cache['image_id']; rows = []
    for group in range(4):
        sp, sn, views = query_views(cache, group)
        if not sp.any() or not sn.any():
            rows.append(dict(group=group, available=False)); continue
        wp, wn = balanced_weights(cache['matched_group'][sp, 0], ids[sp], ids[sn])
        ix = np.r_[np.flatnonzero(sp), np.flatnonzero(sn)]
        target = np.r_[np.ones(sp.sum()), np.zeros(sn.sum())]
        scores = dict(actual_logit=cache['logits'][:, 0]); fits = {}
        for name, design in inputs.items():
            _, scores[name], fits[name] = fit_boundary_probe(design[ix], target, np.r_[wp, wn], design)
        evaluated = {}
        for name, (p, n) in views.items():
            metrics = {key: summarize(value, p, n, ids) for key, value in scores.items()}
            comparisons = {key: pooled_interval(scores['refit_logits'], scores[key], p, n, ids)
                           for key in ('boundary', 'conditioned_boundary')}
            evaluated[name] = dict(metrics=metrics, versus_refit=comparisons)
        rows.append(dict(group=group, available=True, support_images=len(np.unique(ids[ix])),
                         support_positive_detections=int(sp.sum()), support_negative_detections=int(sn.sum()),
                         fits=fits, views=evaluated))
        print(json.dumps(dict(group=group, deltas={k: v['versus_refit'] for k, v in evaluated.items()})), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('work_dir', type=Path); args = parser.parse_args()
    work = args.work_dir.resolve()
    assert json.loads((work / 'protocol_audit.json').read_text())['status'] == 'completed'
    source_path = Path(json.loads((work / 'detector_error_report.json').read_text())['json'])
    source = json.loads(source_path.read_text()); assert source['split'] == 'train only'
    path = Path(source['feature_cache']); assert sha256(path) == source['feature_cache_sha256']
    cache = dict(np.load(path, allow_pickle=False)); rows = analyze(cache)
    now = datetime.now().astimezone()
    prefix = Path(__file__).resolve().parents[1] / 'dataset_stats' / ('atr_umod_spatial_boundary_' + now.strftime('%Y%m%d_%H%M%S'))
    caveat = ('Train-only actual post-NMS detections, original matching held fixed. Every image containing '
        'the query group is excluded from probe fitting/standardization. Base detector and fixed common '
        'axes saw all seen groups; conditional readout transfer, not detector OOD or AP. Six raw 7x7 '
        'feature-difference magnitudes, optionally conditioned on four unit-factual task-plane coordinates. '
        'No test fitting, new detector, tuning, extra threshold or NMS change. Conditional query-image '
        'bootstrap holds support fits fixed; repeated exploratory selection uncertainty is not included. '
        'Support TP vs pureBG/localization negatives; duplicates evaluated but not negative fit targets. '
        'Precise/loose are .5-matched query-group TPs partitioned by best decoded all-GT IoU .75. '
        'Current record is postselection; changed scores would require re-NMS and re-matching for AP. '
        'All diagnostic fits use full-rank support-only invertible whitening for numerical conditioning; '
        'same unpenalized logistic objective and hypothesis space, no PCA/ridge or detector whitening.')
    payload = dict(date=now.isoformat(), command=' '.join(sys.argv), dataset_root=source['dataset_root'],
        annotation=source['annotation'], split='train only', images=source['images'], gt=source['gt'],
        detections=source['detections'], counts50=source['counts50'], results=rows, caveat=caveat,
        hashes={str(p.resolve()): sha256(p) for p in (path, source_path, Path(__file__),
            Path(__file__).with_name('spatial_boundary_observation.py'),
            Path(__file__).with_name('probe_actual_detector_errors.py'),
            Path(__file__).with_name('probe_loso_prototype_evidence.py'),
            Path(__file__).with_name('probe_private_proposal_ranking.py'))})
    prefix.with_suffix('.json').write_text(json.dumps(payload, indent=2))
    lines = ['# Spatial boundary evidence on held training groups', '',
        'Date: ' + payload['date'], 'Dataset: ' + payload['dataset_root'],
        'Annotation: ' + payload['annotation'], 'Command: ' + payload['command'],
        f'Split: train only; {source["images"]} images, {source["gt"]} GT, {source["detections"]} detections.',
        'car includes SUV.', caveat, '',
        '| Group | Stratum | Pos/neg detections | Pos/neg images | Refit AUC | +Boundary | +Conditioned | Conditioned delta [95%CI] |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        if not row['available']: continue
        for name, view in row['views'].items():
            m = view['metrics']; d = view['versus_refit']['conditioned_boundary']
            if d is None: continue
            a = m['refit_logits']
            lines.append(f'| {["car", "van", "truck", "bus"][row["group"]]} | {name} | '
                f'{a["positives"]}/{a["negatives"]} | {a["positive_images"]}/{a["negative_images"]} | '
                f'{a["pooled_auc"]:.6f} | {m["boundary"]["pooled_auc"]:.6f} | '
                f'{m["conditioned_boundary"]["pooled_auc"]:.6f} | {d["delta"]:+.6f} '
                f'[{d["ci95"][0]:+.6f}, {d["ci95"][1]:+.6f}] |')
    lines += ['', '| Original error status | Detections | % detections | Images | % images |',
              '|---|---:|---:|---:|---:|']
    for name, count in source['counts50'].items():
        lines.append(f'| {name} | {count["detections"]} | {count["detections"]/source["detections"]:.2%} | '
                     f'{count["images"]} | {count["images"]/source["images"]:.2%} |')
    lines += ['', 'Group queries overlap in images/errors. AUC is not AP; no success claim.', '']
    prefix.with_suffix('.md').write_text('\n'.join(lines)); print(prefix.with_suffix('.md'), flush=True)


if __name__ == '__main__':
    main()

"""Train-only, image-cross-fitted nonlinear foreground/error prototype evidence.

The diagnostic fits no detector, never reads test labels, and does not choose a
temperature. Existing exp(logit_scale) fixes concentration. Feature records are
post-NMS, so this is conditional ranking evidence, not detection AP.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp
from diagnose_prototype_predictions import sha256
from probe_actual_detector_errors import masks
from probe_loso_prototype_evidence import balanced_weights
from probe_spatial_boundary_evidence import fit_boundary_probe, query_views
from probe_private_proposal_ranking import summarize, pooled_interval


def unit(x):
    x = np.asarray(x, dtype=float)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def image_group_bank(x, image_ids, groups=None):
    """One normalized mean per image/group; backgrounds have one group only."""
    x = np.asarray(x, dtype=float); image_ids = np.asarray(image_ids)
    groups = np.zeros(len(x), dtype=int) if groups is None else np.asarray(groups)
    if x.ndim != 2 or image_ids.shape != (len(x),) or groups.shape != (len(x),):
        raise ValueError('Aligned features, image IDs and groups required')
    vectors, images, labels = [], [], []
    for image_id, group in np.unique(np.c_[image_ids, groups], axis=0):
        use = (image_ids == image_id) & (groups == group)
        mean = x[use].mean(0)
        if np.linalg.norm(mean) < 1e-12:
            raise ValueError('Zero-mean prototype; no invented direction')
        vectors.append(unit(mean)); images.append(image_id); labels.append(group)
    if not vectors:
        raise ValueError('Empty prototype bank')
    return dict(vectors=np.stack(vectors), images=np.asarray(images), groups=np.asarray(labels))


def balanced_partition(logits, groups):
    """Equal groups then equal image prototypes: log E exp(a), E a."""
    labels = np.unique(groups)
    if not len(labels):
        raise ValueError('Empty mixture')
    logs, means = [], []
    for group in labels:
        values = logits[:, groups == group]
        logs.append(logsumexp(values, axis=1) - np.log(values.shape[1]))
        means.append(values.mean(1))
    return logsumexp(np.stack(logs, 1), axis=1) - np.log(len(labels)), np.mean(means, axis=0)


def mixture_evidence(x, ids, foreground, background, concentration):
    """Exact leave-own-image-out for ALL scores, including support-fit rows.

    Evidence columns: mean-margin; higher-order Jensen residual. Their sum is
    the full log mixture ratio. Excluding one image rebalances surviving groups.
    """
    if not np.isfinite(concentration) or concentration <= 0:
        raise ValueError('Positive finite existing detector concentration required')
    x = np.asarray(x, dtype=float); ids = np.asarray(ids)
    if x.ndim != 2 or ids.shape != (len(x),) or not np.isfinite(x).all():
        raise ValueError('Finite aligned query features and image IDs required')
    output = np.zeros((len(x), 2)); counts = []
    for image_id in np.unique(ids):
        ix = np.flatnonzero(ids == image_id)
        partitions = []
        for bank in (foreground, background):
            keep = bank['images'] != image_id
            if not keep.any():
                raise ValueError('No support prototype after own-image exclusion')
            # No query GT/labels enter this calculation.
            logits = concentration * (x[ix] @ bank['vectors'][keep].T)
            partitions.append(balanced_partition(logits, bank['groups'][keep]))
        (lp, mp), (ln, mn) = partitions
        output[ix, 0] = mp - mn
        output[ix, 1] = (lp - mp) - (ln - mn)
        counts.append(dict(image_id=int(image_id), foreground=int((foreground['images'] != image_id).sum()),
                           background=int((background['images'] != image_id).sum())))
    if not np.isfinite(output).all():
        raise ValueError('Nonfinite mixture evidence')
    return output, counts


def analyze(cache):
    raw = np.asarray(cache['private_raw'], dtype=float)
    u = np.asarray(cache['task_basis'], dtype=float)
    x = unit(raw - (raw @ u) @ u.T)
    ids = cache['image_id']; logits = np.asarray(cache['logits'], dtype=float)
    concentration = float(cache['logit_scale'])
    rows = []
    for group in range(4):
        sp, sn, views = query_views(cache, group)
        if not sp.any() or not sn.any():
            rows.append(dict(group=group, available=False, reason='Empty support')); continue
        foreground = image_group_bank(x[sp], ids[sp], cache['matched_group'][sp, 0])
        # Negative examples include localization errors, not only easy empty BG.
        background = image_group_bank(x[sn], ids[sn])
        held_ids = set(cache['gt_image_id'][cache['gt_group'] == group])
        assert not held_ids & (set(foreground['images']) | set(background['images']))
        e, counts = mixture_evidence(x, ids, foreground, background, concentration)
        wp, wn = balanced_weights(cache['matched_group'][sp, 0], ids[sp], ids[sn])
        ix = np.r_[np.flatnonzero(sp), np.flatnonzero(sn)]
        y = np.r_[np.ones(sp.sum()), np.zeros(sn.sum())]
        designs = dict(refit_logits=logits, mean=np.c_[logits, e[:, 0]],
                       multimodal=np.c_[logits, e])
        fits, scores = {}, dict(actual_logit=logits[:, 0])
        for name, design in designs.items():
            _, scores[name], fits[name] = fit_boundary_probe(design[ix], y, np.r_[wp, wn], design)
        evaluated = {}
        for view, (p, n) in views.items():
            evaluated[view] = dict(metrics={k: summarize(v, p, n, ids) for k, v in scores.items()},
                multimodal_vs={name: pooled_interval(scores[name], scores['multimodal'], p, n, ids)
                               for name in ('refit_logits', 'mean')})
        rows.append(dict(group=group, available=True, support_images=len(np.unique(ids[ix])),
            support_positive_detections=int(sp.sum()), support_negative_detections=int(sn.sum()),
            foreground_prototypes=len(foreground['images']), background_prototypes=len(background['images']),
            concentration=concentration, fits=fits, excluded_own_image_counts=counts, views=evaluated))
        print(json.dumps(dict(group=group, deltas={k:v['multimodal_vs'] for k,v in evaluated.items()})), flush=True)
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
    prefix = Path(__file__).resolve().parents[1] / 'dataset_stats' / ('atr_umod_multimodal_private_' + now.strftime('%Y%m%d_%H%M%S'))
    caveat = ('Post-NMS training detections of unchanged best28 observation repeat. Detector saw all seen '
        'groups; all query-group images excluded from prototype construction and logistic fitting. '
        'Support scoring also excludes its own image prototypes, preventing trivial self-matching. '
        'One prototype per positive image/group and one per negative image; positives group/image '
        'balanced, negatives image balanced. Negative bank is pureBG plus localization errors; '
        'duplicates excluded from fitting. Existing model exp(logit_scale) fixes concentration. '
        'Diagnostic control: two original logits, then mean prototype margin; candidate adds only '
        'the exact nonlinear Jensen residual. No temperature/weight/rank scan or detector update. '
        'Support-only invertible solver whitening; no rank reduction. Query-image conditional '
        'bootstrap holds bank/readout fixed. Frozen matching, not AP or strict detector OOD. '
        'A finite vMF-mixture score motivates the formula but no AP or OOD guarantee follows.')
    dependencies = ['probe_actual_detector_errors.py', 'probe_spatial_boundary_evidence.py',
                    'probe_loso_prototype_evidence.py', 'probe_private_proposal_ranking.py']
    payload = dict(date=now.isoformat(), command=' '.join(sys.argv), dataset_root=source['dataset_root'],
        annotation=source['annotation'], split='train only', images=source['images'], gt=source['gt'],
        detections=source['detections'], counts50=source['counts50'], caveat=caveat, results=rows,
        hashes={str(p.resolve()): sha256(p) for p in [path, source_path, Path(__file__)] +
                [Path(__file__).with_name(k) for k in dependencies]})
    prefix.with_suffix('.json').write_text(json.dumps(payload, indent=2))
    lines = ['# Multimodal private prototype diagnostic', '', 'Date: ' + payload['date'],
        'Dataset: ' + payload['dataset_root'], 'Annotation: ' + payload['annotation'],
        'Command: ' + payload['command'],
        f'Train only: {source["images"]} images, {source["gt"]} GT, {source["detections"]} detections; car includes SUV.',
        caveat, '', '| Group | Stratum | Pos/neg detections | Pos/neg images | Refit AUC | +Mean | +Multimodal | Delta vs refit [95%CI] |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        if not row['available']: continue
        for name, view in row['views'].items():
            m = view['metrics']; a = m['refit_logits']; d = view['multimodal_vs']['refit_logits']
            if d is None: continue
            lines.append(f'| {["car", "van", "truck", "bus"][row["group"]]} | {name} | '
                f'{a["positives"]}/{a["negatives"]} | {a["positive_images"]}/{a["negative_images"]} | '
                f'{a["pooled_auc"]:.6f} | {m["mean"]["pooled_auc"]:.6f} | {m["multimodal"]["pooled_auc"]:.6f} | '
                f'{d["delta"]:+.6f} [{d["ci95"][0]:+.6f}, {d["ci95"][1]:+.6f}] |')
    lines += ['', '| Original error status | Detections | % detections | Images | % images |',
              '|---|---:|---:|---:|---:|']
    for name, count in source['counts50'].items():
        lines.append(f'| {name} | {count["detections"]} | {count["detections"]/source["detections"]:.2%} | '
                     f'{count["images"]} | {count["images"]/source["images"]:.2%} |')
    lines += ['', 'Group queries and image counts overlap. Conditional screening only; no AP gain claim.', '']
    prefix.with_suffix('.md').write_text('\n'.join(lines)); print(prefix.with_suffix('.md'), flush=True)


if __name__ == '__main__':
    main()

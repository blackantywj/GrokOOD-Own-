"""GT-assisted TRAIN-only ceilings; never an inference or model result.

At each IoU threshold separately, permit reassignment of already selected GTs
through augmenting paths. Successful insertions form a maximum-cardinality
matching at EVERY score prefix (the transversal-matroid greedy algorithm).
Thus these TP sequences bound any fixed-score choice of one box per original
NMS cluster. Choices/matches may differ across thresholds: NOT attainable AP.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

import numpy as np
import torch
from mmdet.core import bbox_overlaps
from diagnose_calibration_train_ap import detection_ap
from diagnose_prototype_predictions import sha256


def prefix_matching(edges, order=None):
    """Maximum matching at each row prefix, preserving all earlier successes.

    Return success labels in ORIGINAL row order, not the final row-to-GT map.
    These are oracle detection statuses, not ordinary greedy COCO matches.
    """
    edges = np.asarray(edges, dtype=bool)
    if edges.ndim != 2:
        raise ValueError('Need row-by-GT adjacency')
    order = np.arange(len(edges)) if order is None else np.asarray(order)
    if not np.array_equal(np.sort(order), np.arange(len(edges))):
        raise ValueError('Order must be a permutation')
    adjacency = [np.flatnonzero(row) for row in edges]
    owner = np.full(edges.shape[1], -1, dtype=int)
    accepted = np.zeros(len(edges), dtype=bool)

    def augment(row, seen):
        for gt in adjacency[row]:
            if seen[gt]:
                continue
            seen[gt] = True
            if owner[gt] < 0 or augment(owner[gt], seen):
                owner[gt] = row
                return True
        return False

    count = 0
    for row in order:
        if count == edges.shape[1]:
            break
        accepted[row] = augment(row, np.zeros(edges.shape[1], dtype=bool))
        count += int(accepted[row])
    return accepted


def interpolated_ap(tp, scores, gt_count):
    """COCO101 recall-point all-area AP, one class, no ignores/crowds."""
    tp = np.asarray(tp, dtype=bool)
    scores = np.asarray(scores)
    if tp.ndim == 1:
        tp = tp[:, None]
    if len(tp) != len(scores) or gt_count <= 0:
        raise ValueError('Aligned statuses and positive GT denominator required')
    order = np.argsort(-scores, kind='stable')
    hit = tp[order].cumsum(0)
    precision = hit / (np.arange(1, len(hit)+1)[:, None] + np.spacing(1))
    recall = hit / gt_count
    precision = np.maximum.accumulate(precision[::-1], axis=0)[::-1]
    values = []
    for k in range(tp.shape[1]):
        ix = np.searchsorted(recall[:, k], np.linspace(0, 1, 101), side='left')
        q = np.zeros(101)
        valid = ix < len(hit)
        q[valid] = precision[ix[valid], k]
        values.append(float(q.mean()))
    return np.asarray(values)


def cluster_overlaps(overlap, owners, count):
    """Union of candidate-to-GT edges for each original NMS winner."""
    overlap, owners = np.asarray(overlap), np.asarray(owners)
    if overlap.ndim != 2 or owners.shape != (len(overlap),):
        raise ValueError('Aligned candidate overlaps and owners required')
    if (owners < -1).any() or (owners >= count).any():
        raise ValueError('Invalid owner')
    result = np.zeros((count, overlap.shape[1]), dtype=overlap.dtype)
    keep = owners >= 0
    np.maximum.at(result, owners[keep], overlap[keep])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('work_dir', type=Path)
    args = parser.parse_args()
    work = args.work_dir.resolve()
    screen = json.loads((work/'consensus_train_screen.json').read_text())
    assert json.loads((work/'protocol_audit.json').read_text())['status'] == 'completed'
    paths = [Path(screen[k]) for k in ('cache', 'consensus_cache')]
    for path, key in zip(paths, ('cache_sha256', 'consensus_cache_sha256')):
        assert sha256(path) == screen[key]
    data, extra = [dict(np.load(path, allow_pickle=False)) for path in paths]
    thresholds = np.linspace(.5, .95, 10)
    # COCO accumulates ascending image ids, then stable descending per-image
    # scores. Preserve that order also for exact ties across images.
    rows = np.concatenate([r[np.argsort(-data['score'][r], kind='stable')]
        for image in np.unique(data['gt_image_id'])
        for r in [np.flatnonzero(data['image_id'] == image)]])
    original = data['status'][rows] == 0
    scores = data['score'][rows]
    raw_ap = interpolated_ap(original, scores, len(data['gt_boxes']))
    actual = detection_ap(data, data['score'])
    np.testing.assert_allclose([raw_ap.mean(), raw_ap[0], raw_ap[5]],
        [actual['map'], actual['ap50'], actual['ap75']], atol=1e-12, rtol=0)
    matched = {key: np.zeros_like(data['status'], dtype=bool)
               for key in ('winner_rematch', 'cluster_choice')}
    stages = ('raw_proposals', 'decoded_all', 'above_score', 'cluster_union', 'winners')
    coverage = {key: np.zeros((len(data['gt_boxes']), 10), dtype=bool) for key in stages}
    cardinalities = {key: np.zeros(10, dtype=int) for key in stages}
    for image in np.unique(data['gt_image_id']):
        det = np.flatnonzero(data['image_id'] == image)
        pre = np.flatnonzero(extra['pre_image_id'] == image)
        gt = np.flatnonzero(data['gt_image_id'] == image)
        boxes = torch.from_numpy(data['gt_boxes'][gt])
        overlap = bbox_overlaps(torch.from_numpy(extra['pre_boxes'][pre]), boxes).numpy()
        raw = bbox_overlaps(torch.from_numpy(extra['pre_raw_boxes'][pre]), boxes).numpy()
        owner = extra['owner'][pre]
        cluster = cluster_overlaps(overlap, owner, len(det))
        winner = data['proposal_index'][det]
        np.testing.assert_array_equal(extra['pre_boxes'][pre[winner]], data['boxes'][det])
        assert (cluster >= overlap[winner]).all()
        # Existing reference inference threshold, NOT an oracle-tuned cutoff.
        above = extra['pre_scores'][pre] > .05
        matrices = dict(raw_proposals=raw, decoded_all=overlap, above_score=overlap[above],
                        cluster_union=cluster, winners=overlap[winner])
        det_order = np.argsort(-data['score'][det], kind='stable')
        for key, matrix in matrices.items():
            for k, threshold in enumerate(thresholds):
                edges = matrix >= threshold
                coverage[key][gt, k] = edges.any(0)
                order = det_order if key in ('winners', 'cluster_union') else None
                accepted = prefix_matching(edges, order)
                cardinalities[key][k] += int(accepted.sum())
                if key == 'winners':
                    matched['winner_rematch'][det, k] = accepted
                elif key == 'cluster_union':
                    matched['cluster_choice'][det, k] = accepted
    metrics = dict(original=dict(map=float(raw_ap.mean()), ap50=float(raw_ap[0]), ap75=float(raw_ap[5])))
    for key, statuses in matched.items():
        values = interpolated_ap(statuses[rows], scores, len(data['gt_boxes']))
        metrics[key] = dict(map=float(values.mean()), ap50=float(values[0]), ap75=float(values[5]))
        # Every original successful prefix must remain attainable in the graph.
        order = np.argsort(-scores, kind='stable')
        assert (statuses[rows][order].cumsum(0) >= original[order].cumsum(0)).all()
        # A separate oracle removes all FPs; each threshold uses different TP labels.
        upper = [interpolated_ap(np.ones(int(statuses[:, k].sum()), dtype=bool),
                    np.ones(int(statuses[:, k].sum())), len(data['gt_boxes']))[0] for k in range(10)]
        metrics[key+'_perfect_rejection'] = dict(map=float(np.mean(upper)),
                    ap50=float(upper[0]), ap75=float(upper[5]))
    counts, groups = {}, {}
    for g, name in enumerate(('car', 'van', 'truck', 'bus')):
        mask = data['gt_group'] == g
        counts[name] = dict(gt=int(mask.sum()), images=len(np.unique(data['gt_image_id'][mask])))
        groups[name] = {key: dict(covered50=int(value[mask, 0].sum()),
            covered75=int(value[mask, 5].sum()), coverage50=float(value[mask, 0].mean()),
            coverage75=float(value[mask, 5].mean())) for key, value in coverage.items()}
    from mmcv import Config
    cfg = Config.fromfile(str(work/'slip-rs_convnext-l_vehicle_freight_consensusprobe_polyak_e1_20261009.py'))
    assert cfg.model.test_cfg.rcnn.score_thr == .05
    now = datetime.now().astimezone()
    prefix = Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_cluster_headroom_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat = ('TRAIN GT-oracle diagnosis only, NOT detector results, new fitted models or TEST AP. '
        'Original scores/count retained in matching arms. Rematching via augmenting paths can alter '
        'previous GT matches; cluster-choice additionally permits any existing original-owned candidate. '
        'At each IoU threshold it maximizes TP count at every score prefix. Each threshold can use '
        'different boxes and matches, so the AP envelope is NOT necessarily jointly attainable. '
        'Perfect rejection removes every oracle FP separately per threshold, also not deployable. '
        'Stage cardinalities are one-to-one maximum matching; per-group coverage allows shared '
        'proposals across GT and is NOT one-to-one recall. All raw/decoded rows include below-score '
        'proposals, no new boxes. Resized coordinates; all-area metrics only. No test fitting or scans.')
    payload = dict(date=now.isoformat(), command=' '.join(sys.argv),
        dataset_root=cfg.data.train.img_prefix, annotation=cfg.data.train.ann_file,
        split='512 selected training images', images=len(np.unique(data['gt_image_id'])),
        gt=len(data['gt_boxes']), detections=len(rows), counts=counts, metrics=metrics,
        thresholds=thresholds.tolist(), stage_match_counts={k:v.tolist() for k,v in cardinalities.items()},
        groups=groups, caveat=caveat, hashes={str(p):sha256(p) for p in paths+[Path(__file__)]})
    prefix.with_suffix('.json').write_text(json.dumps(payload, indent=2))
    lines = ['# TRAIN-only candidate and ranking headroom', '', 'Date: '+payload['date'],
        'Dataset: '+payload['dataset_root'], 'Annotation: '+payload['annotation'],
        'Split: '+payload['split'], 'Command: '+payload['command'], '', caveat, '',
        '| Diagnostic (not a model) | AP envelope | AP50 | AP75 |', '|---|---:|---:|---:|']
    for key, m in metrics.items():
        lines.append(f'| {key} | {m["map"]:.6f} | {m["ap50"]:.6f} | {m["ap75"]:.6f} |')
    lines += ['', '| Stage | One-to-one matched @.5 (%GT) | @.75 (%GT) |', '|---|---:|---:|']
    for key, counts_ in cardinalities.items():
        lines.append(f'| {key} | {counts_[0]} ({counts_[0]/payload["gt"]:.2%}) | {counts_[5]} ({counts_[5]/payload["gt"]:.2%}) |')
    lines += ['', '| Group | GT (%total) | Images (%selected) | Raw coverage .5/.75 | All decoded | Above score | Cluster union | Winner |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, count in counts.items():
        vals = ['%.2f%% / %.2f%%' % (100*groups[name][s]['coverage50'], 100*groups[name][s]['coverage75']) for s in stages]
        lines.append(f'| {name} | {count["gt"]} ({count["gt"]/payload["gt"]:.2%}) | {count["images"]} ({count["images"]/payload["images"]:.2%}) | '+ ' | '.join(vals)+' |')
    lines += ['', 'car includes SUV. Images overlap across groups. Original detector replay matches COCO to 1e-12.', '']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(prefix.with_suffix('.md')), metrics=metrics,
        stage_match_counts=payload['stage_match_counts']), indent=2), flush=True)


if __name__ == '__main__':
    main()

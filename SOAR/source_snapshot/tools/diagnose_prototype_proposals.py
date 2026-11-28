"""Measure RPN coverage and one-to-one recall, then relate to final GT matches.

No additional inference, scoring threshold, model or annotation change.
RPN boxes are restored from resized coordinates with recorded scale factors.
Proposal IoU is measured before regression and is not a strict upper bound
on final detection: bbox regression can improve a lower-IoU proposal.
"""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from diagnose_prototype_predictions import evaluate_export, group_name, sha256


def original_proposals(record):
    if record.get('flip', False):
        raise ValueError('Unexpected flipped test image; do not assume an inverse transform')
    values = np.asarray(record['proposals'], dtype=np.float64)
    scales = np.asarray(record['scale_factor'], dtype=np.float64)
    if scales.size == 1:
        scales = np.repeat(scales, 4)
    if values.ndim != 2 or values.shape[1] != 5 or scales.shape != (4,):
        raise ValueError('Malformed proposal shape or scale metadata')
    if not np.isfinite(values).all() or not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError('Nonfinite proposal or nonpositive scale')
    order = np.argsort(-values[:, 4], kind='stable')
    return values[order, :4]/scales[None, :]


def pairwise_iou(gt, proposals):
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 4)
    proposals = np.asarray(proposals, dtype=np.float64).reshape(-1, 4)
    left = np.maximum(gt[:, None, :2], proposals[None, :, :2])
    right = np.minimum(gt[:, None, 2:], proposals[None, :, 2:])
    intersection = np.maximum(right-left, 0).prod(-1)
    gt_area = np.maximum(gt[:, 2:]-gt[:, :2], 0).prod(-1)
    p_area = np.maximum(proposals[:, 2:]-proposals[:, :2], 0).prod(-1)
    union = gt_area[:, None]+p_area[None, :]-intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def greedy_matched_ious(overlaps):
    """Global highest-IoU one-to-one greedy matching in each image."""
    overlaps = np.asarray(overlaps, dtype=np.float64).copy()
    result = np.zeros(overlaps.shape[0], dtype=np.float64)
    for _ in range(min(overlaps.shape)):
        row, col = np.unravel_index(overlaps.argmax(), overlaps.shape)
        if overlaps[row, col] < 0:
            break
        result[row] = overlaps[row, col]
        overlaps[row, :] = -1
        overlaps[:, col] = -1
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--proposal-manifest', required=True)
    parser.add_argument('--output-prefix')
    args = parser.parse_args()
    path = Path(args.proposal_manifest).resolve()
    manifest = json.loads(path.read_text())
    assert manifest['observer_only']
    assert sha256(manifest['proposals']) == manifest['sha256']
    final = evaluate_export(manifest['prediction_manifest'])
    prediction_manifest = json.loads(Path(manifest['prediction_manifest']).read_text())
    annotation = json.loads(Path(manifest['annotation']).read_text())
    assert final['annotation'] == manifest['annotation']
    images = {im['id']: im for im in annotation['images']}
    by_image = defaultdict(list)
    for ann in annotation['annotations']:
        if not (ann.get('iscrowd', 0) or ann.get('ignore', 0)):
            by_image[ann['image_id']].append(ann)
    with Path(manifest['proposals']).open('rb') as stream:
        proposals = pickle.load(stream)
    ids = prediction_manifest['image_ids']
    assert len(proposals) == len(ids) == len(images) == manifest['images']
    rows = []
    per_image = []
    for image_id, record in zip(ids, proposals):
        expected = Path(images[image_id]['file_name'])
        observed = Path(record['filename'])
        assert observed == expected or observed.as_posix().endswith('/'+expected.as_posix()), (
            image_id, str(expected), str(observed))
        assert tuple(record['original_shape'][:2]) == (
            images[image_id]['height'], images[image_id]['width'])
        boxes = original_proposals(record)
        per_image.append(dict(image_id=image_id, gt=len(by_image[image_id]), proposals=len(boxes)))
        anns = by_image[image_id]
        if not anns:
            continue
        gt = np.array([a['bbox'] for a in anns], dtype=np.float64)
        gt[:, 2:] += gt[:, :2]
        overlaps = pairwise_iou(gt, boxes)
        matches = {k: greedy_matched_ious(overlaps[:, :k]) for k in (100, 300, 1500, 3000)}
        best = overlaps.max(axis=1) if len(boxes) else np.zeros(len(anns))
        for j, ann in enumerate(anns):
            measured = final['records'][ann['id']]
            assert measured['image_id'] == image_id and measured['group'] == group_name(ann)
            rows.append(dict(gt_id=ann['id'], image_id=image_id, group=group_name(ann),
                best_proposal_iou=float(best[j]),
                matched_proposal_ious={str(k): float(v[j]) for k, v in matches.items()},
                final_matched50=measured['matched50'], final_matched75=measured['matched75']))
    assert len(rows) == len(final['records'])
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['group']].append(row)
    grouped['all_vehicle'] = rows
    summaries = {}
    for name, group in grouped.items():
        count = len(group)
        summaries[name] = dict(gt=count, images=len({r['image_id'] for r in group}),
            instance_fraction=count/len(rows),
            mean_best_proposal_iou=float(np.mean([r['best_proposal_iou'] for r in group])),
            proposal_coverage50=sum(r['best_proposal_iou'] >= .5 for r in group)/count,
            proposal_coverage75=sum(r['best_proposal_iou'] >= .75 for r in group)/count,
            proposal_recall={str(k): {
                str(t): sum(r['matched_proposal_ious'][str(k)] >= t for r in group)/count
                for t in (.5, .75)} for k in (100, 300, 1500, 3000)},
            final_recall50=sum(r['final_matched50'] for r in group)/count,
            final_recall75=sum(r['final_matched75'] for r in group)/count,
            covered50_but_final_missed50=sum(r['best_proposal_iou'] >= .5 and not r['final_matched50'] for r in group),
            final_recovered_from_sub50_proposal=sum(r['best_proposal_iou'] < .5 and r['final_matched50'] for r in group))
    now = datetime.now().astimezone()
    destination = Path(args.output_prefix) if args.output_prefix else Path(__file__).resolve().parents[1]/(
        'dataset_stats/atr_umod_prototype_proposals_'+now.strftime('%Y%m%d_%H%M%S'))
    destination.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.md', '.json'):
        if destination.with_suffix(suffix).exists():
            raise FileExistsError(destination.with_suffix(suffix))
    payload = dict(generated_at=now.isoformat(), command=' '.join(sys.argv),
        annotation=manifest['annotation'], annotation_sha256=sha256(manifest['annotation']),
        split='original freight-known test; car/SUV displayed as car',
        images=len(images), gt=len(rows), proposal_manifest=str(path),
        proposal_sha256=manifest['sha256'], prediction_sha256=final['prediction_sha256'],
        original_metrics=final['metrics'], per_image=per_image, gt_records=rows, summaries=summaries,
        caveats=['RPN matching is greedy one-to-one at each stated budget; coverage and mean best IoU use ALL exported proposals and can reuse them.',
                 'RPN proposals precede bbox regression; low initial IoU does not guarantee a final miss.',
                 'A covered but missed GT does not distinguish classification, regression and NMS failures.',
                 'This is an absolute diagnostic of this model, not a measured proposal improvement over another model.'])
    destination.with_suffix('.json').write_text(json.dumps(payload, indent=2))
    lines = ['# ATR-UMOD proposal-stage diagnosis', '',
        f'Date: {now.isoformat()}', f'Dataset: {Path(manifest["annotation"]).parent}',
        f'Annotation: {manifest["annotation"]}', f'Split: {payload["split"]}',
        f'Command: {payload["command"]}', '',
        f'Test images: {len(images)}; vehicle GT: {len(rows)}; average proposals/image: '
        f'{np.mean([r["proposals"] for r in per_image]):.2f}.', '',
        '| Group | GT | Images | GT fraction | RPN R50@1500 | RPN R50@3000 | RPN R75@3000 | Mean best RPN IoU (all) | Final R50 | Final R75 | Covered50 but missed |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in ('car', 'van', 'truck', 'bus', 'freight_car', 'all_vehicle'):
        s = summaries[name]
        lines.append(f'| {name} | {s["gt"]} | {s["images"]} | {s["instance_fraction"]:.2%} | '
            f'{s["proposal_recall"]["1500"]["0.5"]:.4f} | {s["proposal_recall"]["3000"]["0.5"]:.4f} | {s["proposal_recall"]["3000"]["0.75"]:.4f} | '
            f'{s["mean_best_proposal_iou"]:.4f} | {s["final_recall50"]:.4f} | {s["final_recall75"]:.4f} | '
            f'{s["covered50_but_final_missed50"]} |')
    lines += ['', 'Each GT has one subtype; image counts overlap. Each top-k uses all available proposals when fewer exist. Coverage and best-IoU columns use all proposals, not the 1500 budget.', '']
    lines += payload['caveats']
    destination.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(report=str(destination.with_suffix('.md')), summaries=summaries), indent=2))


if __name__ == '__main__':
    main()

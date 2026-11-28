"""Attribute geometric coverage losses across the observed detector stages.

This is coverage, not one-to-one recall or an AP decomposition. A proposal
can overlap multiple GT. All score thresholds come from the actual NMS call.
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
from diagnose_prototype_proposals import original_proposals, pairwise_iou


def stage_coverage(gt, proposals, decoded, vehicle_scores, final, score_threshold, iou_threshold):
    gt = np.asarray(gt).reshape(-1, 4)
    decoded = np.asarray(decoded).reshape(-1, 4)
    scores = np.asarray(vehicle_scores).reshape(-1)
    if len(decoded) != len(scores) or not np.isfinite(scores).all():
        raise ValueError('Invalid decoded-score correspondence')
    stages = (proposals, decoded, decoded[scores > score_threshold], final)
    best = []
    for boxes in stages:
        overlap = pairwise_iou(gt, boxes)
        best.append(overlap.max(1) if overlap.shape[1] else np.zeros(len(gt)))
    a, b, c, d = [values >= iou_threshold for values in best]
    if (c & ~b).any() or (d & ~c).any():
        raise ValueError('Score/NMS stages do not preserve box subsets')
    return dict(proposed=a, refined=b, scored=c, final=d,
        refinement_lost=a & ~b,
        refinement_recovered=~a & b,
        score_threshold_lost=b & ~c,
        nms_or_cap_lost=c & ~d,
        best_proposal_iou=best[0], best_refined_iou=best[1], best_final_iou=best[3])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output-prefix')
    args = parser.parse_args()
    source = Path(args.manifest).resolve()
    manifest = json.loads(source.read_text())
    assert manifest['observer_only'] and manifest['retained_boxes_exactly_match_original_predictions']
    assert sha256(manifest['stages']) == manifest['sha256']
    proposal_meta = json.loads(Path(manifest['proposal_manifest']).read_text())
    assert sha256(proposal_meta['proposals']) == proposal_meta['sha256']
    final = evaluate_export(manifest['prediction_manifest'])
    prediction_meta = json.loads(Path(manifest['prediction_manifest']).read_text())
    annotation = json.loads(Path(manifest['annotation']).read_text())
    assert final['annotation'] == manifest['annotation'] == proposal_meta['annotation']
    with Path(manifest['stages']).open('rb') as stream:
        stages = pickle.load(stream)
    with Path(proposal_meta['proposals']).open('rb') as stream:
        proposals = pickle.load(stream)
    ids = prediction_meta['image_ids']
    assert len(stages) == len(proposals) == len(ids) == manifest['images']
    by_image = defaultdict(list)
    for ann in annotation['annotations']:
        if not (ann.get('iscrowd', 0) or ann.get('ignore', 0)):
            by_image[ann['image_id']].append(ann)
    rows, observed_thresholds = [], set()
    for image_id, decoded, proposal in zip(ids, stages, proposals):
        anns = by_image[image_id]
        if not anns:
            continue
        gt = np.asarray([a['bbox'] for a in anns], dtype=np.float64)
        gt[:, 2:] += gt[:, :2]
        proposal_boxes = original_proposals(proposal)
        threshold = float(decoded['score_thr'])
        observed_thresholds.add(threshold)
        final_boxes = decoded['retained_boxes'][decoded['retained_labels'] == 0, :4]
        measured = {t: stage_coverage(gt, proposal_boxes, decoded['boxes'],
            decoded['scores'][:, 0], final_boxes, threshold, t) for t in (.5, .75)}
        for index, ann in enumerate(anns):
            record = dict(gt_id=ann['id'], image_id=image_id, group=group_name(ann))
            for threshold, values in measured.items():
                record[str(threshold)] = {k: float(v[index]) if 'iou' in k else bool(v[index])
                                          for k, v in values.items()}
            record['matched50'] = final['records'][ann['id']]['matched50']
            record['matched75'] = final['records'][ann['id']]['matched75']
            rows.append(record)
    groups = defaultdict(list)
    for row in rows:
        groups[row['group']].append(row)
    groups['all_vehicle'] = rows
    keys = ('proposed', 'refined', 'scored', 'final', 'refinement_lost',
            'refinement_recovered', 'score_threshold_lost', 'nms_or_cap_lost')
    summaries = {}
    for name, group in groups.items():
        summaries[name] = dict(gt=len(group), images=len({r['image_id'] for r in group}),
            gt_fraction=len(group)/len(rows), thresholds={})
        for threshold in ('0.5', '0.75'):
            counts = {key: sum(r[threshold][key] for r in group) for key in keys}
            counts['final_coverage_but_unmatched'] = sum(r[threshold]['final'] and not
                r['matched50' if threshold == '0.5' else 'matched75'] for r in group)
            summaries[name]['thresholds'][threshold] = counts
    now = datetime.now().astimezone()
    destination = Path(args.output_prefix) if args.output_prefix else Path(__file__).resolve().parents[1]/(
        'dataset_stats/atr_umod_detection_stages_'+now.strftime('%Y%m%d_%H%M%S'))
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.with_suffix('.json').exists() or destination.with_suffix('.md').exists():
        raise FileExistsError(destination)
    payload = dict(generated_at=now.isoformat(), command=' '.join(sys.argv), manifest=str(source),
        split='original freight-known test; car/SUV reported as car', annotation=manifest['annotation'],
        annotation_sha256=sha256(manifest['annotation']), images=len(ids), gt=len(rows),
        score_thresholds=sorted(observed_thresholds), summaries=summaries, records=rows,
        original_metrics=final['metrics'], ap1500_unrounded=final['ap1500_unrounded'],
        caveat='Per-GT geometric coverage can reuse boxes; counts are not additive AP causes. NMS/cap are combined.')
    destination.with_suffix('.json').write_text(json.dumps(payload, indent=2))
    lines = ['# Original detector stage diagnosis', '', f'Date: {now.isoformat()}',
        f'Dataset: {Path(manifest["annotation"]).parent}', f'Annotation: {manifest["annotation"]}',
        f'Split: {payload["split"]}', f'Command: {payload["command"]}', '',
        f'Test images: {len(ids)}; GT: {len(rows)}; actual score thresholds: {sorted(observed_thresholds)}.', '',
        '| Group | IoU | GT | Images | GT fraction | Proposal coverage | Refined coverage | Score-passing coverage | Final coverage | Refinement lost | Score lost | NMS/cap lost |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name in ('car', 'van', 'truck', 'bus', 'freight_car', 'all_vehicle'):
        s = summaries[name]
        for threshold, counts in s['thresholds'].items():
            cover = ' | '.join(f'{counts[k]/s["gt"]:.4f}' for k in keys[:4])
            lost = ' | '.join(str(counts[k]) for k in ('refinement_lost', 'score_threshold_lost', 'nms_or_cap_lost'))
            lines.append(f'| {name} | {threshold} | {s["gt"]} | {s["images"]} | {s["gt_fraction"]:.2%} | {cover} | {lost} |')
    lines += ['', payload['caveat'], 'Image counts overlap; one annotation has one original subtype.',
        'Coverage changes locate where boxes are lost but do not prove which training objective caused them.',
        'The model and original evaluation are unchanged; no test-selected score/NMS settings are used.', '']
    destination.with_suffix('.md').write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(destination.with_suffix('.md')), summaries=summaries), indent=2))


if __name__ == '__main__':
    main()

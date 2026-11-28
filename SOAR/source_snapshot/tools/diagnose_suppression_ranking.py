"""Observe higher-score overlap witnesses; do not change scores or NMS."""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import pickle
import sys
import numpy as np
from diagnose_prototype_predictions import group_name, sha256
from diagnose_prototype_proposals import pairwise_iou


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    args = parser.parse_args()
    meta = json.loads(Path(args.manifest).read_text())
    assert meta['observer_only'] and meta['retained_boxes_exactly_match_original_predictions']
    assert sha256(meta['stages']) == meta['sha256']
    prediction = json.loads(Path(meta['prediction_manifest']).read_text())
    annotation = json.loads(Path(meta['annotation']).read_text())
    with Path(meta['stages']).open('rb') as f:
        stages = pickle.load(f)
    anns = defaultdict(list)
    for a in annotation['annotations']:
        if not (a.get('iscrowd', 0) or a.get('ignore', 0)):
            anns[a['image_id']].append(a)
    records, capped = [], 0
    assert len(stages) == len(prediction['image_ids'])
    for image_id, d in zip(prediction['image_ids'], stages):
        capped += int(d['max_num'] > 0 and len(d['retained_boxes']) >= d['max_num'])
        if not anns[image_id]:
            continue
        gt = np.asarray([a['bbox'] for a in anns[image_id]], dtype=np.float64)
        gt[:, 2:] += gt[:, :2]
        keep = d['scores'][:, 0] > d['score_thr']
        boxes, scores = d['boxes'][keep], d['scores'][keep, 0]
        final = d['retained_boxes'][d['retained_labels'] == 0]
        ciou, fiou = pairwise_iou(gt, boxes), pairwise_iou(gt, final[:, :4])
        if not len(boxes):
            continue
        best = ciou.argmax(1)
        before = ciou[np.arange(len(gt)), best]
        after = fiou.max(1) if len(final) else np.zeros(len(gt))
        for threshold in (.5, .75):
            for i in np.flatnonzero((before >= threshold) & (after < threshold)):
                j = best[i]
                overlap = pairwise_iou(boxes[j:j+1], final[:, :4])[0]
                eligible = np.flatnonzero((overlap > d['nms_config']['iou_threshold']) & (final[:, 4] >= scores[j]))
                witness = int(eligible[np.argmax(final[eligible, 4])]) if len(eligible) else None
                other = False
                if witness is not None:
                    nearest = fiou[:, witness].argmax()
                    other = bool(nearest != i and fiou[nearest, witness] >= .5)
                records.append(dict(image=image_id, gt=anns[image_id][i]['id'], group=group_name(anns[image_id][i]),
                    threshold=threshold, candidate_iou=float(before[i]), final_iou=float(after[i]),
                    witness=witness is not None, witness_matches_other_gt=other))
    summary = {}
    for group in ('car', 'van', 'truck', 'bus', 'freight_car', 'all_vehicle'):
        summary[group] = {}
        for threshold in (.5, .75):
            rows = [r for r in records if r['threshold'] == threshold and (group == 'all_vehicle' or r['group'] == group)]
            summary[group][str(threshold)] = dict(lost_gt=len(rows), images=len({r['image'] for r in rows}),
                witnesses=sum(r['witness'] for r in rows), other_gt=sum(r['witness_matches_other_gt'] for r in rows),
                witness_fraction=sum(r['witness'] for r in rows)/len(rows) if rows else None)
    now = datetime.now().astimezone()
    out = Path(__file__).resolve().parents[1]/('dataset_stats/atr_umod_suppression_ranking_'+now.strftime('%Y%m%d_%H%M%S'))
    payload = dict(date=now.isoformat(), command=' '.join(sys.argv), annotation=meta['annotation'],
        source=str(Path(args.manifest).resolve()), annotation_sha256=sha256(meta['annotation']),
        split='original freight-known test; car includes SUV', images=len(stages), cap_reached_images=capped,
        summaries=summary, records=records, caveat='Overlap witnesses are not exact NMS internal indices or proof of loss causality.')
    with out.with_suffix('.json').open('x') as f:
        json.dump(payload, f, indent=2)
    lines = ['# Suppression ranking observations', '', 'Date: '+payload['date'], 'Annotation: '+payload['annotation'],
        'Split: '+payload['split'], 'Command: '+payload['command'], f'Images: {len(stages)}; cap reached: {capped}', '',
        '| Group | IoU | Lost GT | Images | Witnesses | Fraction | Matches other GT |', '|---|---:|---:|---:|---:|---:|---:|']
    for g, thresholds in summary.items():
        for t, s in thresholds.items():
            lines.append(f'| {g} | {t} | {s["lost_gt"]} | {s["images"]} | {s["witnesses"]} | {s["witness_fraction"]} | {s["other_gt"]} |')
    lines += ['', payload['caveat'], 'Higher-scored overlapping boxes coexist with loss of better-localized boxes. No evaluation setting changed.']
    with out.with_suffix('.md').open('x') as f:
        f.write(chr(10).join(lines)+chr(10))
    print(json.dumps(dict(report=str(out.with_suffix('.md')), cap_reached_images=capped, summaries=summary), indent=2))


if __name__ == '__main__':
    main()

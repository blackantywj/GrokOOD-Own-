#!/usr/bin/env python3
"""Cross-class evidence for selecting ATR-UMOD OOD test subtypes.

The detector is single-class (vehicle), so a prediction has no subtype label.
For diagnostics, each prediction is assigned to the source subtype having the
largest IoU in that image when the IoU is at least 0.50; otherwise it is
assigned to background.  This is not a multiclass confusion matrix.
"""
from __future__ import annotations

import argparse
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


FOCUS = ['car', 'suv', 'van', 'truck', 'bus', 'freight_car']
BACKGROUND = ['excavator', 'motorcycle', 'crane', 'tank_truck', 'trailer']


def iou_xywh(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / (aw * ah + bw * bh - inter + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--coco', required=True)
    ap.add_argument('--predictions', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    coco = json.loads(Path(args.coco).read_text())
    images = sorted(coco['images'], key=lambda x: x['id'])
    anns = defaultdict(list)
    for ann in coco['annotations']:
        anns[ann['image_id']].append({
            'bbox': [float(v) for v in ann['bbox']],
            'subtype': ann.get('source_class', ann.get('orig_class', 'unknown')),
        })
    with open(args.predictions, 'rb') as f:
        outputs = pickle.load(f)
    if len(outputs) != len(images):
        raise ValueError(f'prediction/image mismatch: {len(outputs)} vs {len(images)}')

    subtype_counts = Counter(a['subtype'] for values in anns.values() for a in values)
    image_counts = {s: sum(any(a['subtype'] == s for a in anns[i['id']]) for i in images)
                    for s in subtype_counts}

    cooccur = {s: {t: 0 for t in FOCUS} for s in FOCUS}
    overlap_counts = {s: {t: {'iou01': 0, 'iou50': 0} for t in FOCUS} for s in FOCUS}
    assign_counts = Counter()
    assigned_scores = defaultdict(list)
    matched_gt = Counter()
    assigned_by_gt = defaultdict(Counter)

    for image, output in zip(images, outputs):
        image_id = image['id']
        image_anns = anns[image_id]
        present = {a['subtype'] for a in image_anns}
        for s in FOCUS:
            for t in FOCUS:
                if s in present and t in present:
                    cooccur[s][t] += 1
        for a in image_anns:
            s = a['subtype']
            if s not in FOCUS:
                continue
            for b in image_anns:
                t = b['subtype']
                if t not in FOCUS or s == t:
                    continue
                ov = iou_xywh(a['bbox'], b['bbox'])
                if ov >= 0.10:
                    overlap_counts[s][t]['iou01'] += 1
                if ov >= 0.50:
                    overlap_counts[s][t]['iou50'] += 1

        arrays = output[0] if isinstance(output, tuple) else output
        arrays = arrays if isinstance(arrays, (list, tuple)) else [arrays]
        preds = []
        for arr in arrays:
            arr = np.asarray(arr)
            if arr.size:
                preds.extend(arr[:, :5].tolist())
        preds.sort(key=lambda x: float(x[4]), reverse=True)
        for x1, y1, x2, y2, score in preds:
            pb = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
            best = ('background', 0.0)
            for a in image_anns:
                ov = iou_xywh(pb, a['bbox'])
                if ov > best[1]:
                    best = (a['subtype'], ov)
            label, best_iou = best
            if best_iou < 0.50:
                label = 'background'
            assign_counts[label] += 1
            if label in FOCUS:
                assigned_scores[label].append(float(score))

        # Greedy one-to-one matching gives a less duplicate-sensitive count.
        used = set()
        for x1, y1, x2, y2, score in preds:
            pb = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
            candidates = []
            for j, a in enumerate(image_anns):
                if j in used or a['subtype'] not in FOCUS:
                    continue
                ov = iou_xywh(pb, a['bbox'])
                if ov >= 0.50:
                    candidates.append((ov, j, a['subtype']))
            if candidates:
                ov, j, subtype = max(candidates)
                used.add(j)
                matched_gt[subtype] += 1
                assigned_by_gt[subtype][label if 'label' in locals() else subtype] += 1

    total_focus = sum(subtype_counts[s] for s in FOCUS)
    report = {
        'coco': str(Path(args.coco).resolve()),
        'predictions': str(Path(args.predictions).resolve()),
        'num_images': len(images),
        'num_annotations': sum(subtype_counts.values()),
        'focus': FOCUS,
        'background_candidates': BACKGROUND,
        'counts': {s: subtype_counts[s] for s in FOCUS + BACKGROUND},
        'image_counts': {s: image_counts.get(s, 0) for s in FOCUS + BACKGROUND},
        'cooccurrence_images': cooccur,
        'gt_pair_overlap': overlap_counts,
        'prediction_assignment_counts': dict(assign_counts),
        'greedy_matched_gt': dict(matched_gt),
        'prediction_score_stats': {
            s: {
                'count': len(v),
                'mean': float(np.mean(v)) if v else 0.0,
                'median': float(np.median(v)) if v else 0.0,
                'p90': float(np.quantile(v, 0.90)) if v else 0.0,
            } for s, v in assigned_scores.items()
        },
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({
        'counts': report['counts'],
        'cooccurrence_images': report['cooccurrence_images'],
        'prediction_assignment_counts': report['prediction_assignment_counts'],
        'greedy_matched_gt': report['greedy_matched_gt'],
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

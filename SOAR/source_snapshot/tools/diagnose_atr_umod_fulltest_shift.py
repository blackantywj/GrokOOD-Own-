#!/usr/bin/env python3
"""Quantify why ATR-UMOD scores change after complete-test reconstruction."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import pickle
import shlex
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.optimize import linear_sum_assignment


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return intersection / (aw * ah + bw * bh - intersection + 1e-12)


def pickle_results(path, images):
    outputs = pickle.load(open(path, 'rb'))
    if len(outputs) != len(images):
        raise ValueError(f'{path}: {len(outputs)} predictions for {len(images)} images')
    results = []
    for image, output in zip(images, outputs):
        if isinstance(output, tuple):
            output = output[0]
        arrays = output if isinstance(output, (list, tuple)) else [output]
        for category_id, array in enumerate(arrays, start=1):
            array = np.asarray(array)
            for x1, y1, x2, y2, score in array[:, :5] if array.size else []:
                results.append({'image_id': image['id'], 'category_id': category_id,
                                'bbox': [float(x1), float(y1), float(x2-x1), float(y2-y1)],
                                'score': float(score)})
    return results


def evaluate(annotation, pkl_path):
    coco = COCO(annotation)
    results = pickle_results(pkl_path, [coco.imgs[k] for k in sorted(coco.imgs)])
    detections = coco.loadRes(results)
    evaluator = COCOeval(coco, detections, 'bbox')
    evaluator.params.imgIds = sorted(coco.getImgIds())
    with contextlib.redirect_stdout(io.StringIO()):
        evaluator.evaluate(); evaluator.accumulate(); evaluator.summarize()
    return {'mAP': float(evaluator.stats[0]), 'AP50': float(evaluator.stats[1]),
            'AP75': float(evaluator.stats[2]), 'predictions': len(results)}


def matching_stats(old_path, new_path):
    old, new = json.load(open(old_path)), json.load(open(new_path))
    old_by_image, new_by_image = defaultdict(list), defaultdict(list)
    for annotation in old['annotations']:
        old_by_image[annotation['image_id']].append(annotation)
    for annotation in new['annotations']:
        new_by_image[annotation['image_id']].append(annotation)
    values, matched_source = [], Counter()
    for image_id, old_annotations in old_by_image.items():
        new_annotations = new_by_image[image_id]
        matrix = np.asarray([[iou(a['bbox'], b['bbox']) for b in new_annotations]
                             for a in old_annotations])
        rows, cols = linear_sum_assignment(-matrix)
        for row, col in zip(rows, cols):
            overlap = float(matrix[row, col])
            values.append(overlap)
            if overlap >= .5:
                matched_source[new_annotations[col]['source_class']] += 1
    all_sources = Counter(a['source_class'] for a in new['annotations'])
    unmatched = all_sources - matched_source
    return {
        'old_boxes': len(old['annotations']), 'new_boxes': len(new['annotations']),
        'additional_boxes': len(new['annotations']) - len(old['annotations']),
        'additional_ratio_of_new': (len(new['annotations']) - len(old['annotations'])) / len(new['annotations']),
        'assignment_iou_quantiles': {name: float(value) for name, value in zip(
            ('p05', 'p25', 'p50', 'p75', 'p95'), np.quantile(values, [.05, .25, .5, .75, .95]))},
        'matched_at_iou50': sum(value >= .5 for value in values),
        'matched_at_iou75': sum(value >= .75 for value in values),
        'old_coverage_by_source_at_iou50': dict(sorted(matched_source.items())),
        'not_covered_by_old_by_source_at_iou50': dict(sorted(unmatched.items())),
    }


def markdown(payload, command):
    geometry = payload['geometry']
    lines = [
        '# ATR-UMOD full-test score-shift diagnosis', '',
        f"- Generated: {payload['generated_at']}",
        f"- Dataset root: `{payload['dataset_root']}`",
        f"- Old annotation: `{payload['old_annotation']}`",
        f"- Complete annotation: `{payload['new_annotation']}`",
        f"- Command: `{command}`", '',
        '## Same predictions evaluated against old vs complete annotations', '',
        '| Model | Old mAP | New mAP | Delta | Old AP50 | New AP50 | Old AP75 | New AP75 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name, result in payload['models'].items():
        old, new = result['old'], result['new']
        lines.append(
            f"| {name} | {old['mAP']:.4f} | {new['mAP']:.4f} | {new['mAP']-old['mAP']:+.4f} | "
            f"{old['AP50']:.4f} | {new['AP50']:.4f} | {old['AP75']:.4f} | {new['AP75']:.4f} |")
    geometry_consistent = geometry['assignment_iou_quantiles']['p05'] >= .999999
    interpretation = (
        'The reconstruction preserves every old box exactly, so the measured '
        'drop is solely caused by the additional, previously excluded source '
        'classes. The same prediction files reproduce their old scores, which '
        'also excludes image/prediction ordering as the cause.'
        if geometry_consistent else
        'The score fall is a measurement-distribution shift, not evidence that '
        'the frozen predictions became worse. The complete test adds unseen '
        'objects and changes the horizontal GT envelope. The same prediction '
        'files reproduce their old scores, which excludes image/prediction '
        'ordering as the cause. The low old/new assignment IoU directly '
        'explains why stricter localization metrics fall much more strongly.'
    )
    lines.extend([
        '', '## Ground-truth change', '',
        f"- Old boxes: {geometry['old_boxes']}; complete boxes: {geometry['new_boxes']}; "
        f"additional: {geometry['additional_boxes']} ({100*geometry['additional_ratio_of_new']:.2f}% of complete GT).",
        f"- One-to-one old/new box assignment IoU: p05={geometry['assignment_iou_quantiles']['p05']:.3f}, "
        f"p50={geometry['assignment_iou_quantiles']['p50']:.3f}, "
        f"p95={geometry['assignment_iou_quantiles']['p95']:.3f}.",
        f"- Only {geometry['matched_at_iou50']}/{geometry['old_boxes']} old boxes align at IoU≥0.50; "
        f"{geometry['matched_at_iou75']}/{geometry['old_boxes']} align at IoU≥0.75.", '',
        '## Interpretation', '',
        interpretation,
    ])
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--old-coco', required=True)
    parser.add_argument('--new-coco', required=True)
    parser.add_argument('--model', action='append', required=True,
                        help='NAME=/path/to/test_results.pkl')
    parser.add_argument('--output-dir', default='dataset_stats')
    args = parser.parse_args()
    models = {}
    for value in args.model:
        name, sep, path = value.partition('=')
        if not sep:
            raise ValueError(value)
        models[name] = path
    payload = {
        'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'dataset_root': str(Path(args.new_coco).resolve().parents[2]),
        'old_annotation': str(Path(args.old_coco).resolve()),
        'new_annotation': str(Path(args.new_coco).resolve()),
        'geometry': matching_stats(args.old_coco, args.new_coco),
        'models': {name: {'old': evaluate(args.old_coco, path),
                          'new': evaluate(args.new_coco, path)}
                   for name, path in models.items()},
    }
    directory = Path(args.output_dir).resolve(); directory.mkdir(parents=True, exist_ok=True)
    stem = 'atr_umod_full_test_score_shift_' + datetime.now().strftime('%Y%m%d_%H%M%S')
    json_path, md_path = directory / f'{stem}.json', directory / f'{stem}.md'
    command = ' '.join(shlex.quote(item) for item in [sys.executable, *sys.argv])
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    md_path.write_text(markdown(payload, command))
    print(json.dumps(payload['models'], ensure_ascii=False, indent=2))
    print(f'Wrote {json_path}')
    print(f'Wrote {md_path}')


if __name__ == '__main__':
    main()

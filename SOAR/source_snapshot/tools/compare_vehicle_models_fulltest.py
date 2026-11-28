#!/usr/bin/env python3
"""Compare single-class vehicle predictions on complete ATR-UMOD test.

The main metric treats all 11 source classes as the one COCO category
``vehicle``.  The companion subtype metrics use the ``source_class`` saved in
the same COCO annotations and ignore predictions on other source classes.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import pickle
import shlex
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from evaluate_vehicle_subtypes import (
    isolated_metrics,
    load_fine_gt,
    load_predictions,
    parse_models,
)


def coco_results(path: str, images: list[dict]) -> list[dict]:
    with open(path, 'rb') as file:
        outputs = pickle.load(file)
    if len(outputs) != len(images):
        raise ValueError(f'{path}: predictions={len(outputs)}, images={len(images)}')
    flattened = []
    for image, output in zip(images, outputs):
        if isinstance(output, tuple):
            output = output[0]
        arrays = output if isinstance(output, (list, tuple)) else [output]
        for category_index, array in enumerate(arrays, start=1):
            array = np.asarray(array)
            if not array.size:
                continue
            for x1, y1, x2, y2, score in array[:, :5]:
                flattened.append({
                    'image_id': int(image['id']), 'category_id': category_index,
                    'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                    'score': float(score),
                })
    return flattened


def overall_vehicle_metrics(coco: COCO, results: list[dict]) -> dict:
    detections = coco.loadRes(results)
    evaluator = COCOeval(coco, detections, 'bbox')
    evaluator.params.imgIds = sorted(coco.getImgIds())
    with contextlib.redirect_stdout(io.StringIO()):
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = evaluator.stats
    return {
        'mAP': float(stats[0]), 'AP50': float(stats[1]), 'AP75': float(stats[2]),
        'AR100': float(stats[8]), 'num_predictions': len(results),
    }


def subtype_metrics(records, predictions, subtypes) -> dict:
    thresholds = np.arange(0.50, 0.96, 0.05)
    output = {}
    for subtype in subtypes:
        at_thresholds = [
            isolated_metrics(records, predictions, subtype, float(threshold))
            for threshold in thresholds
        ]
        at50 = at_thresholds[0]
        output[subtype] = {
            'mAP': float(np.mean([item['ap'] for item in at_thresholds])),
            'AP50': at50['ap'], 'Recall50': at50['recall'], 'GT': at50['gt'],
            'ignored_non_target_predictions50': at50['ignored_predictions'],
        }
    return output


def report_markdown(payload: dict, command: str) -> str:
    lines = [
        '# ATR-UMOD complete-test vehicle model comparison', '',
        f"- Generated: {payload['generated_at']}",
        f"- Dataset root: `{payload['dataset_root']}`",
        f"- COCO annotation: `{payload['coco_annotation']}`",
        f"- Detector target: all source boxes are category `vehicle`.",
        f"- Fine-label source: {payload['label_source']}.",
        f"- Command: `{command}`", '',
        '## Complete single-class vehicle metrics', '',
        '| Model | mAP | AP50 | AP75 | AR@100 | Predictions |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for name, metrics in payload['models'].items():
        overall = metrics['overall_vehicle']
        lines.append(
            f"| {name} | {overall['mAP']:.4f} | {overall['AP50']:.4f} | "
            f"{overall['AP75']:.4f} | {overall['AR100']:.4f} | "
            f"{overall['num_predictions']} |")
    lines.extend([
        '', '## Source subtype coverage', '',
        '| Subtype | GT boxes | GT images | Share of all GT boxes |',
        '|---|---:|---:|---:|',
    ])
    total = payload['num_annotations']
    for subtype, count in payload['subtype_counts'].items():
        lines.append(
            f'| {subtype} | {count} | {payload["subtype_image_counts"][subtype]} '
            f'| {100 * count / total:.2f}% |')
    lines.extend([
        '', '## Subtype-isolated comparison', '',
        'Only the selected subtype is TP/FN. Detections overlapping any other '
        'source subtype are ignored, so other categories do not count as false '
        'positives for the selected subtype.', '',
    ])
    model_names = list(payload['models'])
    lines.append('| Subtype | GT | ' + ' | '.join(
        f'{name} mAP / AP50 / R50' for name in model_names) + ' |')
    lines.append('|---|---:|' + '|'.join('---:' for _ in model_names) + '|')
    for subtype in payload['subtype_counts']:
        cells = []
        for name in model_names:
            item = payload['models'][name]['subtype_isolated'][subtype]
            cells.append(f"{item['mAP']:.4f} / {item['AP50']:.4f} / {item['Recall50']:.4f}")
        lines.append(f"| {subtype} | {payload['subtype_counts'][subtype]} | " + ' | '.join(cells) + ' |')
    lines.extend([
        '', '## Conclusion', '',
        'The overall table is the actual one-class COCO evaluation on every '
        'annotated test object.  The per-subtype tables are diagnostic slices '
        'of that same test set; they are not a multi-class detector mAP.',
    ])
    return '\n'.join(lines) + '\n'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--coco')
    parser.add_argument('--xml-dir')
    parser.add_argument('--model', action='append',
                        help='NAME=/path/to/test_results.pkl; repeatable')
    parser.add_argument('--output-dir', default='dataset_stats')
    parser.add_argument('--reuse-result-json',
                        help='Re-render a prior comparison JSON without evaluating again.')
    args = parser.parse_args()

    if args.reuse_result_json:
        payload = json.loads(Path(args.reuse_result_json).read_text())
        out_dir = Path(args.output_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        stem = f'atr_umod_full_test_three_model_comparison_{stamp}'
        json_path, md_path = out_dir / f'{stem}.json', out_dir / f'{stem}.md'
        command = ' '.join(shlex.quote(value) for value in [sys.executable, *sys.argv])
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
        md_path.write_text(report_markdown(payload, command))
        print(f'Wrote {json_path}')
        print(f'Wrote {md_path}')
        return
    if not args.model:
        parser.error('at least one --model is required unless --reuse-result-json is used')
    if not args.coco or not args.xml_dir:
        parser.error('--coco and --xml-dir are required for a new evaluation')

    model_paths = parse_models(args.model)
    images, records, _, label_source = load_fine_gt(args.coco, args.xml_dir)
    coco = COCO(args.coco)
    subtype_counts = Counter(record['subtype'] for record in records)
    subtype_image_counts = {
        subtype: len({record['image_id'] for record in records
                      if record['subtype'] == subtype})
        for subtype in sorted(subtype_counts)
    }
    results = {}
    for name, path in model_paths.items():
        flattened = coco_results(path, images)
        predictions = load_predictions(path, images)
        results[name] = {
            'prediction_path': str(Path(path).resolve()),
            'overall_vehicle': overall_vehicle_metrics(coco, flattened),
            'subtype_isolated': subtype_metrics(records, predictions,
                                                sorted(subtype_counts)),
        }

    payload = {
        'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'dataset_root': str(Path(args.coco).resolve().parents[2]),
        'coco_annotation': str(Path(args.coco).resolve()),
        'xml_dir': str(Path(args.xml_dir).resolve()),
        'label_source': label_source,
        'num_images': len(images), 'num_annotations': len(records),
        'subtype_counts': dict(sorted(subtype_counts.items())),
        'subtype_image_counts': subtype_image_counts,
        'models': results,
    }
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    stem = f'atr_umod_full_test_three_model_comparison_{stamp}'
    json_path, md_path = out_dir / f'{stem}.json', out_dir / f'{stem}.md'
    command = ' '.join(shlex.quote(value) for value in [sys.executable, *sys.argv])
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    md_path.write_text(report_markdown(payload, command))
    print(json.dumps({name: data['overall_vehicle'] for name, data in results.items()},
                     ensure_ascii=False, indent=2))
    print(f'Wrote {json_path}')
    print(f'Wrote {md_path}')


if __name__ == '__main__':
    main()

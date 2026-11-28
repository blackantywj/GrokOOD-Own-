#!/usr/bin/env python3
"""Evaluate vehicle detectors per fine subtype with other types ignored.

The detector predicts a single ``vehicle`` class, while the source XML files
retain fine labels.  For a requested subtype, detections that overlap any
non-target GT are ignored (not false positives); only target GT participate in
TP/FN.  This gives a true isolated one-vs-subtype measure instead of treating
other vehicles as errors of the current subtype.
"""
import argparse
import json
import pickle
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def xywh_iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0.0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0.0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    return inter / (aw * ah + bw * bh - inter + 1e-12)


def xml_box(obj):
    polygon = [float(node.text) for node in obj.findall('./polygon/*')]
    if polygon:
        xs, ys = polygon[::2], polygon[1::2]
        return [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
    robndbox = obj.find('./robndbox')
    if robndbox is None:
        return None
    cx, cy = float(robndbox.findtext('cx')), float(robndbox.findtext('cy'))
    w, h = float(robndbox.findtext('w')), float(robndbox.findtext('h'))
    return [cx - w / 2, cy - h / 2, w, h]


def load_fine_gt(coco_path, xml_dir, match_iou=0.05):
    coco = json.loads(Path(coco_path).read_text())
    images = sorted(coco['images'], key=lambda item: item['id'])
    anns_by_image = defaultdict(list)
    for ann in coco['annotations']:
        anns_by_image[ann['image_id']].append(ann)

    records = []
    direct_source_labels = all(
        ann.get('source_class') or ann.get('orig_class')
        for ann in coco['annotations'])
    if direct_source_labels:
        for ann in coco['annotations']:
            records.append({
                'image_id': ann['image_id'],
                'bbox': [float(v) for v in ann['bbox']],
                'subtype': ann.get('source_class', ann.get('orig_class')),
            })
        return images, records, [], 'direct COCO source_class/orig_class labels'

    # Compact transport_migration annotations retain the fine taxonomy as a
    # per-major domain_id.  Prefer these labels when XML files are absent.
    if all('domain_id' in ann for ann in coco['annotations']):
        names = ['car', 'bus', 'camping_car', 'Cargo Truck', 'dump truck',
                 'pickup', 'small-vehicle', 'Trailer', 'Truck Tractor', 'van']
        for ann in coco['annotations']:
            domain = int(ann.get('domain_id', -1))
            if int(ann.get('category_id', -1)) == 1 and 0 <= domain < len(names):
                subtype = names[domain]
            elif int(ann.get('category_id', -1)) == 1:
                subtype = 'unknown'
            else:
                subtype = 'non_vehicle'
            records.append({'image_id': ann['image_id'],
                            'bbox': [float(v) for v in ann['bbox']],
                            'subtype': subtype})
        return images, records, [], 'direct COCO domain_id labels (vehicle taxonomy)'

    match_ious = []
    for image in images:
        image_id = image['id']
        anns = anns_by_image[image_id]
        xml_path = Path(xml_dir) / (Path(image['file_name']).stem + '.xml')
        objs = ET.parse(xml_path).findall('./object')
        xml_entries = [(obj.findtext('name'), xml_box(obj)) for obj in objs]
        xml_entries = [(name, box) for name, box in xml_entries if box is not None]

        labels = ['unknown'] * len(anns)
        if anns and xml_entries:
            ious = np.asarray([
                [xywh_iou(ann['bbox'], box) for _, box in xml_entries]
                for ann in anns
            ])
            rows, cols = linear_sum_assignment(-ious)
            for row, col in zip(rows, cols):
                overlap = float(ious[row, col])
                match_ious.append(overlap)
                if overlap >= match_iou:
                    labels[row] = xml_entries[col][0]
        for ann, label in zip(anns, labels):
            records.append({
                'image_id': image_id,
                'bbox': [float(v) for v in ann['bbox']],
                'subtype': label,
            })
    return images, records, match_ious, 'IoU matching against XML labels'


def load_predictions(path, images):
    with open(path, 'rb') as file:
        outputs = pickle.load(file)
    if len(outputs) != len(images):
        raise ValueError(
            f'{path}: predictions={len(outputs)} but test images={len(images)}')
    result = defaultdict(list)
    for image, output in zip(images, outputs):
        # MMDetection bbox output: list[classes] of (x1,y1,x2,y2,score).
        if isinstance(output, tuple):
            output = output[0]
        arrays = output if isinstance(output, (list, tuple)) else [output]
        for array in arrays:
            array = np.asarray(array)
            if array.size == 0:
                continue
            for x1, y1, x2, y2, score in array[:, :5]:
                result[image['id']].append(
                    ([float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                     float(score)))
    return result


def interpolated_ap(recalls, precisions):
    if not len(recalls):
        return 0.0
    points = np.linspace(0.0, 1.0, 101)
    return float(np.mean([
        precisions[recalls >= point].max() if np.any(recalls >= point) else 0.0
        for point in points
    ]))


def isolated_metrics(records, predictions, subtype, iou_threshold):
    target_by_image = defaultdict(list)
    ignored_by_image = defaultdict(list)
    for record in records:
        collection = (target_by_image if record['subtype'] == subtype
                      else ignored_by_image)
        collection[record['image_id']].append(record['bbox'])
    total_gt = sum(len(boxes) for boxes in target_by_image.values())
    ranked = []
    for image_id, detections in predictions.items():
        ranked.extend((score, image_id, bbox) for bbox, score in detections)
    ranked.sort(reverse=True, key=lambda item: item[0])

    used = {image_id: np.zeros(len(boxes), dtype=bool)
            for image_id, boxes in target_by_image.items()}
    tp, fp = [], []
    ignored_predictions = 0
    for _, image_id, bbox in ranked:
        targets = target_by_image.get(image_id, [])
        best_index, best_iou = -1, 0.0
        for index, target in enumerate(targets):
            overlap = xywh_iou(bbox, target)
            if overlap > best_iou:
                best_iou, best_index = overlap, index
        if best_iou >= iou_threshold and not used[image_id][best_index]:
            used[image_id][best_index] = True
            tp.append(1.0)
            fp.append(0.0)
            continue
        # Other fine types must not count against the target subtype.
        if any(xywh_iou(bbox, ignored) >= iou_threshold
               for ignored in ignored_by_image.get(image_id, [])):
            ignored_predictions += 1
            continue
        tp.append(0.0)
        fp.append(1.0)

    if total_gt == 0:
        return dict(ap=0.0, recall=0.0, gt=0, predictions=len(ranked),
                    ignored_predictions=ignored_predictions)
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    recalls = tp / total_gt
    precisions = tp / np.maximum(tp + fp, 1e-12)
    return dict(
        ap=interpolated_ap(recalls, precisions),
        recall=float(recalls[-1]) if len(recalls) else 0.0,
        gt=total_gt,
        predictions=len(ranked),
        ignored_predictions=ignored_predictions,
    )


def parse_models(values):
    models = {}
    for value in values:
        name, sep, path = value.partition('=')
        if not sep or not name or not path:
            raise ValueError('--model must be NAME=/absolute/or/relative/path.pkl')
        models[name] = path
    return models


def markdown_report(payload, command):
    lines = [
        '# ATR-UMOD original-test isolated vehicle-subtype evaluation', '',
        f"- Generated: {payload['generated_at']}",
        f"- COCO detection annotations: `{payload['coco_annotations']}`",
        f"- Fine-label XML source: `{payload['xml_dir']}`",
        f"- Command: `{command}`", '',
        '## Protocol', '',
        'For subtype *k*, only GT boxes with subtype *k* define TP/FN. '
        'Predictions overlapping any other annotated subtype at the current IoU '
        'threshold are ignored, rather than counted as false positives. Thus '
        'other vehicle types do not interfere with the result for *k*.', '',
        f"Fine-label source: {payload['label_source']}.", '',
        '## Fine-label mapping statistics', '',
        '| Subtype | Instances | Images | Ratio of mapped instances |',
        '|---|---:|---:|---:|',
    ]
    mapped_total = sum(payload['subtype_instance_counts'].values())
    for subtype, count in sorted(payload['subtype_instance_counts'].items(),
                                 key=lambda item: (-item[1], item[0])):
        images = payload['subtype_image_counts'][subtype]
        ratio = 100.0 * count / max(mapped_total, 1)
        lines.append(f'| {subtype} | {count} | {images} | {ratio:.2f}% |')
    lines.extend(['', '## Isolated model metrics', ''])
    for model, by_type in payload['metrics'].items():
        lines.extend([f'### {model}', '',
                      '| Subtype | AP50 | AP50:95 | Recall@0.50 | GT | Ignored non-target detections@0.50 |',
                      '|---|---:|---:|---:|---:|---:|'])
        for subtype, metric in by_type.items():
            lines.append(
                f"| {subtype} | {metric['ap50']:.4f} | {metric['map']:.4f} | "
                f"{metric['recall50']:.4f} | {metric['gt']} | "
                f"{metric['ignored_predictions50']} |")
        lines.append('')
    lines.extend([
        '## Conclusion', '',
        'Metrics are subtype-isolated. They measure whether a single vehicle '
        'detector finds a selected subtype while excluding boxes and predictions '
        'belonging to every other subtype from that subtype\'s error accounting.'
    ])
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--coco', required=True)
    parser.add_argument('--xml-dir', required=True)
    parser.add_argument('--model', action='append', required=True)
    parser.add_argument('--subtypes', default='car,suv,van,truck,bus')
    parser.add_argument('--match-iou', type=float, default=0.05)
    parser.add_argument('--output-dir', default='dataset_stats')
    args = parser.parse_args()

    models = parse_models(args.model)
    subtypes = [item.strip() for item in args.subtypes.split(',') if item.strip()]
    images, records, match_ious, label_source = load_fine_gt(
        args.coco, args.xml_dir, args.match_iou)
    subtype_instances = Counter(record['subtype'] for record in records)
    subtype_images = {
        subtype: len({record['image_id'] for record in records
                      if record['subtype'] == subtype})
        for subtype in subtype_instances
    }

    metrics = {}
    thresholds = np.arange(0.50, 0.96, 0.05)
    for name, path in models.items():
        predictions = load_predictions(path, images)
        metrics[name] = {}
        for subtype in subtypes:
            per_threshold = [isolated_metrics(records, predictions, subtype, float(t))
                             for t in thresholds]
            at50 = per_threshold[0]
            metrics[name][subtype] = dict(
                ap50=at50['ap'],
                map=float(np.mean([item['ap'] for item in per_threshold])),
                recall50=at50['recall'],
                gt=at50['gt'],
                ignored_predictions50=at50['ignored_predictions'],
            )

    payload = dict(
        generated_at=datetime.now().astimezone().isoformat(timespec='seconds'),
        coco_annotations=str(Path(args.coco).resolve()),
        xml_dir=str(Path(args.xml_dir).resolve()),
        match_iou=args.match_iou,
        xml_match_count=len(match_ious),
        xml_match_iou_quantiles=(
            {key: float(value) for key, value in zip(
                ('min', 'p05', 'p50', 'p95', 'max'),
                np.quantile(match_ious, [0, .05, .50, .95, 1]))}
            if match_ious else None),
        label_source=label_source,
        subtype_instance_counts=dict(sorted(subtype_instances.items())),
        subtype_image_counts=dict(sorted(subtype_images.items())),
        metrics=metrics,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    stem = f'atr_umod_original_test_subtype_model_eval_{stamp}'
    json_path = out_dir / f'{stem}.json'
    md_path = out_dir / f'{stem}.md'
    command = ' '.join(sys.argv)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    md_path.write_text(markdown_report(payload, command))
    print(json.dumps(payload['metrics'], ensure_ascii=False, indent=2))
    print(f'Wrote {json_path.resolve()}')
    print(f'Wrote {md_path.resolve()}')


if __name__ == '__main__':
    main()

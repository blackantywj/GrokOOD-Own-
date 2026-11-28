#!/usr/bin/env python3
"""Build the complete ATR-UMOD test split as one COCO ``vehicle`` class.

Every source XML object is retained.  ``category_id`` intentionally remains
one so a vehicle detector can be evaluated unchanged; ``source_class`` keeps
the original ATR-UMOD subtype for exact post-hoc per-subtype metrics.
"""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


CLASS_ORDER = (
    'car', 'suv', 'van', 'truck', 'freight_car', 'bus', 'motorcycle',
    'excavator', 'tank_truck', 'trailer', 'crane',
)


def number(node: ET.Element, name: str) -> float | None:
    value = node.findtext(name)
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def horizontal_box(obj: ET.Element, width: int, height: int) -> list[float] | None:
    """Use the annotated polygon envelope, falling back to an axis-aligned box."""
    polygon = obj.find('polygon')
    if polygon is not None:
        xs = [number(polygon, f'x{i}') for i in range(1, 5)]
        ys = [number(polygon, f'y{i}') for i in range(1, 5)]
        if all(value is not None for value in (*xs, *ys)):
            # Keep the raw polygon envelope.  The established train/old-test
            # COCO files retain coordinates beyond an image border, so clipping
            # here would change the localization target for truncated objects.
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            if x2 > x1 and y2 > y1:
                return [x1, y1, x2 - x1, y2 - y1]

    box = obj.find('bndbox')
    if box is not None:
        x1, y1 = number(box, 'xmin'), number(box, 'ymin')
        x2, y2 = number(box, 'xmax'), number(box, 'ymax')
        if None not in (x1, y1, x2, y2):
            if x2 > x1 and y2 > y1:
                return [x1, y1, x2 - x1, y2 - y1]

    rotated = obj.find('robndbox')
    if rotated is not None:
        cx, cy = number(rotated, 'cx'), number(rotated, 'cy')
        box_width, box_height = number(rotated, 'w'), number(rotated, 'h')
        if None not in (cx, cy, box_width, box_height):
            x1 = cx - box_width / 2
            y1 = cy - box_height / 2
            x2 = cx + box_width / 2
            y2 = cy + box_height / 2
            if x2 > x1 and y2 > y1:
                return [x1, y1, x2 - x1, y2 - y1]
    return None


def write_report(stats_dir: Path, payload: dict, command: str) -> tuple[Path, Path]:
    stats_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    stem = f'atr_umod_full_vehicle_test_rebuild_{stamp}'
    json_path, md_path = stats_dir / f'{stem}.json', stats_dir / f'{stem}.md'
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    total = payload['num_annotations']
    lines = [
        '# ATR-UMOD complete test rebuilt for single-class vehicle evaluation', '',
        f"- Generated: {payload['generated_at']}",
        f"- Dataset root: `{payload['dataset_root']}`",
        f"- Source split / annotation: test / `{payload['xml_dir']}`",
        f"- Output annotation: `{payload['output_annotation']}`",
        f"- Command: `{command}`", '',
        '## Split summary', '',
        '| Images | Instances | Detector categories | Source subtypes |',
        '|---:|---:|---:|---:|',
        f"| {payload['num_images']} | {total} | vehicle (1) | {len(payload['source_class_counts'])} |", '',
        '## Original subtype coverage', '',
        '| Source subtype | Instances | Images containing subtype | Instance ratio |',
        '|---|---:|---:|---:|',
    ]
    for name, count in payload['source_class_counts'].items():
        lines.append(
            f'| {name} | {count} | {payload["source_class_image_counts"][name]} '
            f'| {100.0 * count / total:.2f}% |')
    lines.extend([
        '', '## Conclusion', '',
        'All 11 source subtypes and all valid XML boxes are preserved.  Every '
        'annotation has COCO category `vehicle`, while `source_class` remains '
        'available for exact subtype-isolated evaluation.',
    ])
    md_path.write_text('\n'.join(lines) + '\n')
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--xml-dir', default='ATR-UMOD/extracted/test/labels')
    parser.add_argument('--output', default=(
        'ATR-UMOD/vehicle_finetune/original_test_allclasses/annotations.json'))
    parser.add_argument('--stats-dir', default='dataset_stats')
    args = parser.parse_args()

    xml_dir, output = Path(args.xml_dir).resolve(), Path(args.output).resolve()
    if not xml_dir.is_dir():
        raise FileNotFoundError(xml_dir)
    domain_ids = {name: index for index, name in enumerate(CLASS_ORDER)}
    images, annotations = [], []
    counts, image_sets = Counter(), defaultdict(set)
    ann_id = 1
    source_object_count = 0
    for image_id, xml_path in enumerate(sorted(xml_dir.glob('*.xml')), start=1):
        root = ET.parse(xml_path).getroot()
        width = int(float(root.findtext('size/width', '0')))
        height = int(float(root.findtext('size/height', '0')))
        if width <= 0 or height <= 0:
            raise ValueError(f'{xml_path}: invalid image size {width}x{height}')
        images.append({
            'id': image_id, 'file_name': f'{xml_path.stem}.jpg',
            'width': width, 'height': height,
        })
        for obj in root.findall('object'):
            source_object_count += 1
            source_class = (obj.findtext('name') or '').strip().lower()
            if source_class not in domain_ids:
                raise ValueError(f'{xml_path}: unexpected source class {source_class!r}')
            bbox = horizontal_box(obj, width, height)
            if bbox is None:
                raise ValueError(f'{xml_path}: invalid box for {source_class}')
            annotations.append({
                'id': ann_id, 'image_id': image_id, 'category_id': 1,
                'bbox': [float(value) for value in bbox],
                'area': float(bbox[2] * bbox[3]), 'iscrowd': 0,
                'source_class': source_class, 'orig_class': source_class,
                'domain_id': domain_ids[source_class],
            })
            counts[source_class] += 1
            image_sets[source_class].add(image_id)
            ann_id += 1

    payload = {
        'images': images,
        'annotations': annotations,
        'categories': [{'id': 1, 'name': 'vehicle', 'supercategory': 'vehicle'}],
        'metadata': {
            'source_dataset': 'ATR-UMOD',
            'source_split': 'test',
            'source_annotation_format': 'VOC XML oriented polygons',
            'detector_target': 'vehicle',
            'source_subtypes': list(CLASS_ORDER),
            'source_subtype_domain_ids': domain_ids,
            'bbox_conversion': 'unclipped axis-aligned envelope of annotated polygon',
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')

    expected = set(CLASS_ORDER)
    if set(counts) != expected or len(annotations) != source_object_count:
        raise AssertionError(f'incomplete reconstruction: {dict(counts)}')
    report = {
        'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'dataset_root': str(xml_dir.parents[2]), 'xml_dir': str(xml_dir),
        'output_annotation': str(output), 'num_images': len(images),
        'num_annotations': len(annotations),
        'source_class_counts': dict(sorted(counts.items())),
        'source_class_image_counts': dict(sorted(
            (name, len(ids)) for name, ids in image_sets.items())),
    }
    command = ' '.join(shlex.quote(item) for item in [sys.executable, *sys.argv])
    json_path, md_path = write_report(Path(args.stats_dir).resolve(), report, command)
    print(f'Wrote {output}')
    print(f'Wrote {json_path}')
    print(f'Wrote {md_path}')
    print(json.dumps(report['source_class_counts'], ensure_ascii=False))


if __name__ == '__main__':
    main()

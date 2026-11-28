#!/usr/bin/env python3
"""Build the symmetric ATR-UMOD truck-OOD vehicle protocol.

Training keeps an image only when every annotated object belongs to the five
known subtypes: car, suv, van, freight_car, or bus.  Thus every image that
contains truck (or one of the five weak vehicle subtypes) is removed in full.

Testing retains boxes for the five known subtypes plus held-out truck.  The
five weak subtypes remain present in the images but are omitted from positive
annotations, matching the established freight-car-OOD evaluation protocol.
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

from build_atr_umod_full_vehicle_test import horizontal_box


KNOWN = ('car', 'suv', 'van', 'freight_car', 'bus')
HELD_OUT = 'truck'
WEAK_BACKGROUND = ('excavator', 'motorcycle', 'crane', 'tank_truck', 'trailer')
ALL_CLASSES = set(KNOWN) | {HELD_OUT} | set(WEAK_BACKGROUND)


def load_objects(xml_path: Path) -> tuple[ET.Element, list[tuple[str, list[float]]]]:
    root = ET.parse(xml_path).getroot()
    width = int(float(root.findtext('size/width', '0')))
    height = int(float(root.findtext('size/height', '0')))
    if width <= 0 or height <= 0:
        raise ValueError(f'{xml_path}: invalid image size {width}x{height}')
    objects = []
    for obj in root.findall('object'):
        name = (obj.findtext('name') or '').strip().lower()
        if name not in ALL_CLASSES:
            raise ValueError(f'{xml_path}: unexpected class {name!r}')
        bbox = horizontal_box(obj, width, height)
        if bbox is None:
            # The established ATR-UMOD training COCO annotation preserves a
            # small number of border-degenerate polygon envelopes (for
            # example a width-zero bus at x=640 in 01740.xml).  Preserve that
            # historical conversion rather than silently changing the data.
            polygon = obj.find('polygon')
            try:
                xs = [float(polygon.findtext(f'x{i}')) for i in range(1, 5)]
                ys = [float(polygon.findtext(f'y{i}')) for i in range(1, 5)]
            except (AttributeError, TypeError, ValueError):
                raise ValueError(f'{xml_path}: invalid box for {name}')
            bbox = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
        objects.append((name, [float(value) for value in bbox]))
    return root, objects


def make_image(image_id: int, xml_path: Path, root: ET.Element) -> dict:
    return {
        'id': image_id,
        'file_name': f'{xml_path.stem}.jpg',
        'width': int(float(root.findtext('size/width', '0'))),
        'height': int(float(root.findtext('size/height', '0'))),
    }


def build_train(xml_dir: Path) -> tuple[dict, dict]:
    domain_ids = {name: index for index, name in enumerate(KNOWN)}
    images, annotations = [], []
    counts, image_sets = Counter(), defaultdict(set)
    excluded_by_class = Counter()
    excluded_images = 0
    degenerate_annotations = 0
    ann_id = 1
    for xml_path in sorted(xml_dir.glob('*.xml')):
        root, objects = load_objects(xml_path)
        names = {name for name, _ in objects}
        disallowed = names - set(KNOWN)
        if not objects or disallowed:
            excluded_images += 1
            excluded_by_class.update(disallowed)
            continue
        image_id = len(images) + 1
        images.append(make_image(image_id, xml_path, root))
        for name, bbox in objects:
            degenerate_annotations += int(bbox[2] <= 0 or bbox[3] <= 0)
            annotations.append({
                'id': ann_id,
                'image_id': image_id,
                'category_id': 1,
                'bbox': bbox,
                'area': float(bbox[2] * bbox[3]),
                'iscrowd': 0,
                'domain_id': domain_ids[name],
                'domain_name': name,
                'source_class': name,
                'orig_class': name,
            })
            counts[name] += 1
            image_sets[name].add(image_id)
            ann_id += 1
    payload = {
        'images': images,
        'annotations': annotations,
        'categories': [{'id': 1, 'name': 'vehicle', 'supercategory': 'vehicle'}],
        'domain_ids': domain_ids,
        'metadata': {
            'source_dataset': 'ATR-UMOD',
            'source_split': 'train',
            'ood_protocol': 'truck held out; freight_car known',
            'known_subtypes': list(KNOWN),
            'held_out_subtype': HELD_OUT,
            'image_filter': 'retain only images whose every object is known',
        },
    }
    stats = {
        'images': len(images),
        'annotations': len(annotations),
        'class_instances': dict(counts),
        'class_images': {name: len(image_sets[name]) for name in KNOWN},
        'excluded_images': excluded_images,
        'excluded_image_reason_counts': dict(excluded_by_class),
        'degenerate_annotations_preserved': degenerate_annotations,
    }
    return payload, stats


def build_test(xml_dir: Path) -> tuple[dict, dict]:
    positive = set(KNOWN) | {HELD_OUT}
    all_domain_ids = {
        name: index for index, name in enumerate((*KNOWN, HELD_OUT, *WEAK_BACKGROUND))
    }
    images, annotations = [], []
    kept_counts, kept_image_sets = Counter(), defaultdict(set)
    background_counts, background_image_sets = Counter(), defaultdict(set)
    ann_id = 1
    degenerate_annotations = 0
    for image_id, xml_path in enumerate(sorted(xml_dir.glob('*.xml')), start=1):
        root, objects = load_objects(xml_path)
        images.append(make_image(image_id, xml_path, root))
        for name, bbox in objects:
            if name not in positive:
                background_counts[name] += 1
                background_image_sets[name].add(image_id)
                continue
            degenerate_annotations += int(bbox[2] <= 0 or bbox[3] <= 0)
            annotations.append({
                'id': ann_id,
                'image_id': image_id,
                'category_id': 1,
                'bbox': bbox,
                'area': float(bbox[2] * bbox[3]),
                'iscrowd': 0,
                'source_class': name,
                'orig_class': name,
                'domain_id': all_domain_ids[name],
            })
            kept_counts[name] += 1
            kept_image_sets[name].add(image_id)
            ann_id += 1
    payload = {
        'images': images,
        'annotations': annotations,
        'categories': [{'id': 1, 'name': 'vehicle', 'supercategory': 'vehicle'}],
        'metadata': {
            'source_dataset': 'ATR-UMOD',
            'source_split': 'test',
            'ood_protocol': 'truck held out; freight_car known',
            'positive_subtypes': list((*KNOWN, HELD_OUT)),
            'background_subtypes': list(WEAK_BACKGROUND),
        },
    }
    stats = {
        'images': len(images),
        'annotations': len(annotations),
        'class_instances': dict(kept_counts),
        'class_images': {
            name: len(kept_image_sets[name]) for name in (*KNOWN, HELD_OUT)
        },
        'background_instances_removed': dict(background_counts),
        'background_images': {
            name: len(background_image_sets[name]) for name in WEAK_BACKGROUND
        },
        'degenerate_annotations_preserved': degenerate_annotations,
    }
    return payload, stats


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')


def write_stats(stats_dir: Path, train_stats: dict, test_stats: dict,
                train_xml: Path, test_xml: Path, train_output: Path,
                test_output: Path) -> tuple[Path, Path]:
    stats_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    stem = f'atr_umod_freight_known_truck_ood_{stamp}'
    generated = datetime.now().astimezone().isoformat(timespec='seconds')
    command = ' '.join(shlex.quote(item) for item in [sys.executable, *sys.argv])
    report = {
        'generated_at': generated,
        'dataset_root': str(train_xml.parents[2]),
        'command': command,
        'known_subtypes': list(KNOWN),
        'held_out_subtype': HELD_OUT,
        'train_annotation_source': str(train_xml),
        'test_annotation_source': str(test_xml),
        'train_output': str(train_output),
        'test_output': str(test_output),
        'train': train_stats,
        'test': test_stats,
    }
    json_path = stats_dir / f'{stem}.json'
    md_path = stats_dir / f'{stem}.md'
    write_json(json_path, report)
    train_total = train_stats['annotations']
    test_total = test_stats['annotations']
    lines = [
        '# ATR-UMOD freight-car-known / truck-OOD split', '',
        f'- Generated: {generated}',
        f'- Dataset root: `{report["dataset_root"]}`',
        f'- Command: `{command}`',
        f'- Train source: `{train_xml}`',
        f'- Test source: `{test_xml}`',
        f'- Train output: `{train_output}`',
        f'- Test output: `{test_output}`', '',
        '## Protocol', '',
        '- Known train subtypes: car, suv, van, freight_car, bus.',
        '- Held-out OOD subtype: truck.',
        '- A training image is retained only if all of its boxes are known.',
        '- Test positives contain the five known subtypes plus truck; the five weak subtypes are omitted and act as background.', '',
        '## Split summary', '',
        '| Split | Images | Positive instances |',
        '|---|---:|---:|',
        f'| train | {train_stats["images"]} | {train_total} |',
        f'| test | {test_stats["images"]} | {test_total} |', '',
        '## Train class distribution', '',
        '| Subtype | Instances | Images | Instance ratio |',
        '|---|---:|---:|---:|',
    ]
    for name in KNOWN:
        count = train_stats['class_instances'].get(name, 0)
        lines.append(
            f'| {name} | {count} | {train_stats["class_images"].get(name, 0)} | '
            f'{100.0 * count / max(train_total, 1):.2f}% |')
    lines.extend(['', '## Test positive distribution', '',
                  '| Subtype | Status | Instances | Images | Instance ratio |',
                  '|---|---|---:|---:|---:|'])
    for name in (*KNOWN, HELD_OUT):
        count = test_stats['class_instances'].get(name, 0)
        status = 'OOD' if name == HELD_OUT else 'known'
        lines.append(
            f'| {name} | {status} | {count} | '
            f'{test_stats["class_images"].get(name, 0)} | '
            f'{100.0 * count / max(test_total, 1):.2f}% |')
    lines.extend(['', '## Conclusion', '',
                  f'The new training split contains {train_stats["images"]} images and no truck annotations or truck-containing images. '
                  f'The test split contains {test_stats["class_instances"].get(HELD_OUT, 0)} truck boxes across '
                  f'{test_stats["class_images"].get(HELD_OUT, 0)} images as the held-out vehicle subtype.'])
    md_path.write_text('\n'.join(lines) + '\n')
    return json_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-xml-dir', default='ATR-UMOD/extracted/train/labels')
    parser.add_argument('--test-xml-dir', default='ATR-UMOD/extracted/test/labels')
    parser.add_argument('--train-output', default=(
        'ATR-UMOD/vehicle_finetune/ood_truck_known_train/annotations_dosl.json'))
    parser.add_argument('--test-output', default=(
        'ATR-UMOD/vehicle_finetune/ood_truck_known_test/annotations.json'))
    parser.add_argument('--stats-dir', default='dataset_stats')
    args = parser.parse_args()

    train_xml = Path(args.train_xml_dir).resolve()
    test_xml = Path(args.test_xml_dir).resolve()
    train_output = Path(args.train_output).resolve()
    test_output = Path(args.test_output).resolve()
    train_payload, train_stats = build_train(train_xml)
    test_payload, test_stats = build_test(test_xml)
    write_json(train_output, train_payload)
    write_json(test_output, test_payload)
    json_path, md_path = write_stats(
        Path(args.stats_dir).resolve(), train_stats, test_stats,
        train_xml, test_xml, train_output, test_output)
    print(json.dumps({
        'train': train_stats,
        'test': test_stats,
        'stats_json': str(json_path),
        'stats_markdown': str(md_path),
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

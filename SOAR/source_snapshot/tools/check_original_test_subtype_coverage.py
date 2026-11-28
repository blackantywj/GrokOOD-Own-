#!/usr/bin/env python3
"""Red/green check: single-class COCO must retain every XML source subtype."""
import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path


DEFAULT_COCO = Path('/home/cumt/workspace/SLIP-RS/ATR-UMOD/vehicle_finetune/original_test/annotations.json')
DEFAULT_XML_DIR = Path('/home/cumt/workspace/SLIP-RS/ATR-UMOD/extracted/test/labels')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--coco', type=Path, default=DEFAULT_COCO)
    parser.add_argument('--xml-dir', type=Path, default=DEFAULT_XML_DIR)
    args = parser.parse_args()
    coco = json.loads(args.coco.read_text())
    xml_counts = Counter()
    for path in args.xml_dir.glob('*.xml'):
        for obj in ET.parse(path).findall('./object'):
            xml_counts[obj.findtext('name')] += 1
    coco_classes = {item['name'] for item in coco['categories']}
    coco_counts = Counter(item.get('source_class') for item in coco['annotations'])
    print('XML subtype instances:', dict(sorted(xml_counts.items())))
    print('COCO categories:', sorted(coco_classes))
    print('COCO annotations:', len(coco['annotations']))
    print('COCO source_class instances:', dict(sorted(coco_counts.items())))
    if coco_classes != {'vehicle'}:
        print('RED: detector target must be exactly the single class vehicle.')
        return 1
    if None in coco_counts or coco_counts != xml_counts:
        print('RED: COCO source_class coverage differs from the XML source.')
        return 1
    print('GREEN: all XML source subtypes are retained under vehicle.')
    return 0


if __name__ == '__main__':
    sys.exit(main())

#!/usr/bin/env python3
"""Build the OOD test annotation used for freight_car evaluation.

The detector remains single-class ``vehicle``.  Known classes and freight_car
are retained as positive boxes; the five weak unseen classes are omitted from
the COCO positives and therefore act as background during evaluation.
Source subtype fields are preserved for post-hoc isolated metrics.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path


KEEP = {'car', 'suv', 'van', 'truck', 'bus', 'freight_car'}
BACKGROUND = {'excavator', 'motorcycle', 'crane', 'tank_truck', 'trailer'}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    data = json.loads(source.read_text())
    kept, removed = [], []
    for ann in data.get('annotations', []):
        subtype = ann.get('source_class', ann.get('orig_class'))
        if subtype in KEEP:
            kept.append(ann)
        elif subtype in BACKGROUND:
            removed.append(ann)
        else:
            raise ValueError(f'unexpected source subtype: {subtype!r}')
    result = dict(data)
    result['annotations'] = kept
    metadata = dict(result.get('metadata', {}))
    metadata.update({
        'ood_protocol': 'freight_car positive; five weak unseen subtypes as background',
        'kept_source_subtypes': sorted(KEEP),
        'background_source_subtypes': sorted(BACKGROUND),
        'source_annotation': str(source),
        'generated_at': datetime.now().astimezone().isoformat(timespec='seconds'),
    })
    result['metadata'] = metadata
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    counts = Counter(a.get('source_class', a.get('orig_class')) for a in kept)
    removed_counts = Counter(a.get('source_class', a.get('orig_class')) for a in removed)
    report = {
        'generated_at': metadata['generated_at'],
        'source': str(source), 'output': str(output),
        'num_images': len(result.get('images', [])),
        'num_kept_annotations': len(kept),
        'num_background_annotations_removed': len(removed),
        'kept_counts': dict(sorted(counts.items())),
        'background_counts': dict(sorted(removed_counts.items())),
    }
    report_path = output.with_suffix('.stats.json')
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

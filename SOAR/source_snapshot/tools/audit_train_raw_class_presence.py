"""Read-only raw VISIBLE XML audit for selected vehicle training images."""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from diagnose_prototype_predictions import sha256


def main():
    root = Path('/home/cumt/workspace/SLIP-RS/ATR-UMOD')
    ann = root/'vehicle_finetune/annotations_dosl.json'
    label_dir = root/'extracted/train/labels'
    data = json.loads(ann.read_text())
    counts, images = Counter(), defaultdict(set)
    missing, malformed, mismatches = [], [], []
    derived = defaultdict(Counter)
    for row in data['annotations']:
        derived[row['image_id']][row['domain_name']] += 1
    for image in data['images']:
        path = label_dir/(Path(image['file_name']).stem+'.xml')
        if not path.is_file(): missing.append(str(path)); continue
        try:
            raw = Counter((o.findtext('name') or '').strip().lower() for o in ET.parse(path).getroot().findall('object'))
        except ET.ParseError as exc:
            malformed.append(dict(path=str(path), error=str(exc))); continue
        for name, count in raw.items():
            counts[name] += count; images[name].add(image['id'])
        if raw != derived[image['id']]:
            mismatches.append(dict(image_id=image['id'], file_name=image['file_name'], raw=dict(raw), derived=dict(derived[image['id']])))
    total, objects = len(data['images']), sum(counts.values())
    known = {'car','suv','van','truck','bus'}
    unknown_ids = set().union(*(v for k,v in images.items() if k not in known))
    now = datetime.now().astimezone()
    prefix = Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_raw_train_presence_'+now.strftime('%Y%m%d_%H%M%S'))
    report = dict(date=now.isoformat(), command=' '.join(sys.argv), dataset_root=str(root),
        split='selected visible train images', annotation=str(ann), raw_labels=str(label_dir),
        images=total, raw_objects=objects, derived_objects=len(data['annotations']),
        classes={k:dict(objects=v, object_fraction=v/max(objects,1), images=len(images[k]), image_fraction=len(images[k])/total) for k,v in sorted(counts.items())},
        selected_images_with_nontraining_classes=len(unknown_ids), missing=missing, malformed=malformed,
        class_count_mismatches=mismatches,
        scope='All XML object names counted, including invalid/difficult geometry. Visible labels only; no infrared merging. '
              'Raw annotation absence cannot rule out genuinely unannotated objects or train/test near-duplicate images.',
        hashes={str(p):sha256(p) for p in (ann,Path(__file__))})
    prefix.with_suffix('.json').write_text(json.dumps(report,indent=2))
    lines=['# Raw training-class presence audit','', 'Date: '+report['date'], 'Command: '+report['command'],
        'Dataset: '+str(root), 'Derived annotations: '+str(ann), 'Raw visible labels: '+str(label_dir),
        f'Selected train images: {total}; raw objects: {objects}; derived entries: {len(data["annotations"])}.',
        report['scope'],'', '| Raw class | Objects | % objects | Images | % selected images |','|---|---:|---:|---:|---:|']
    for k,v in report['classes'].items():
        lines.append(f'| {k} | {v["objects"]} | {v["object_fraction"]:.2%} | {v["images"]} | {v["image_fraction"]:.2%} |')
    lines += ['', f'Images containing raw labels outside the five training fine classes: {len(unknown_ids)}.',
        f'Missing XML: {len(missing)}; malformed XML: {len(malformed)}; per-image class-count disagreements: {len(mismatches)}.',
        'Images can contain multiple groups. This audit does not modify any image, annotation or training protocol.', '']
    prefix.with_suffix('.md').write_text('\n'.join(lines)); print(prefix.with_suffix('.md'))
    print(json.dumps({k:report[k] for k in ('images','raw_objects','derived_objects','selected_images_with_nontraining_classes')}))
    print('missing',len(missing),'malformed',len(malformed),'class_count_mismatches',len(mismatches))


if __name__=='__main__': main()

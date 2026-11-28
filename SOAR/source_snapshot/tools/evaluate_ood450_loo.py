"""Source-TRAIN held-group evaluation; never opens the freight TEST annotation."""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from analyze_common_private_subtypes import isolated_fast
from diagnose_detection_stages import stage_coverage
from diagnose_prototype_predictions import evaluate_export, group_name, sha256
from diagnose_prototype_proposals import original_proposals
from evaluate_vehicle_subtypes import load_predictions


def evaluate_fold_arm(manifest_path, held_group):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    annotation_path = Path(manifest['annotation'])
    annotation = json.loads(annotation_path.read_text())
    rows = [dict(image_id=a['image_id'], bbox=a['bbox'], subtype=group_name(a))
            for a in annotation['annotations'] if not (a.get('iscrowd', 0) or a.get('ignore', 0))]
    groups = sorted({r['subtype'] for r in rows})
    assert held_group in groups and set(groups) <= {'car', 'van', 'truck', 'bus'}
    assert 'freight_car' not in groups
    images = annotation['images']
    assert [r['id'] for r in images] == manifest['image_ids']
    exact = evaluate_export(manifest_path)
    predictions = load_predictions(manifest['predictions'], images)
    subtype_metrics = {group: isolated_fast(rows, predictions, group) for group in groups}
    stage_meta = json.loads((manifest_path.parent/'validation_stages_export.json').read_text())
    proposal_meta = json.loads(Path(stage_meta['proposal_manifest']).read_text())
    assert stage_meta['retained_boxes_exactly_match_original_predictions']
    assert stage_meta['annotation'] == proposal_meta['annotation'] == str(annotation_path)
    assert sha256(stage_meta['stages']) == stage_meta['sha256']
    assert sha256(proposal_meta['proposals']) == proposal_meta['sha256']
    with Path(stage_meta['stages']).open('rb') as f:
        stages = pickle.load(f)
    with Path(proposal_meta['proposals']).open('rb') as f:
        proposals = pickle.load(f)
    assert len(stages) == len(proposals) == len(images)
    by_image = defaultdict(list)
    for row in rows:
        by_image[row['image_id']].append(row)
    counts = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for image, stage, proposal in zip(images, stages, proposals):
        gt_rows = by_image[image['id']]
        if not gt_rows:
            continue
        gt = np.asarray([a['bbox'] for a in gt_rows], dtype=np.float64)
        gt[:, 2:] += gt[:, :2]
        final_boxes = stage['retained_boxes'][stage['retained_labels'] == 0, :4]
        for threshold in (.5, .75):
            measured = stage_coverage(gt, original_proposals(proposal), stage['boxes'],
                                     stage['scores'][:, 0], final_boxes,
                                     float(stage['score_thr']), threshold)
            for i, row in enumerate(gt_rows):
                for key in (row['subtype'], 'all_vehicle'):
                    dest = counts[key][str(threshold)]
                    dest['gt'] += 1
                    for metric, values in measured.items():
                        dest[metric] += float(values[i])
    coverage = {g: {t: {k: v if k == 'gt' else v / values['gt']
                        for k, v in values.items()} for t, values in thresholds.items()}
                for g, thresholds in counts.items()}
    return dict(manifest=str(manifest_path), annotation=str(annotation_path),
                annotation_sha256=sha256(annotation_path), held_group=held_group,
                images=len(images), gt=len(rows), groups=groups,
                exact_vehicle={k: v for k, v in exact.items() if k != 'records'},
                subtype_metrics=subtype_metrics, stage_coverage=coverage,
                note='TRAIN held-group only; not freight-car performance or original TEST AP. '
                     'Isolated AP retains background FP; stage coverage can reuse boxes.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--held-group', choices=['van', 'truck', 'bus'], required=True)
    parser.add_argument('--output-prefix', type=Path, required=True)
    args = parser.parse_args()
    prefix = args.output_prefix.resolve()
    assert not prefix.with_suffix('.json').exists() and not prefix.with_suffix('.md').exists()
    result = evaluate_fold_arm(args.manifest, args.held_group)
    result.update(date=datetime.now().astimezone().isoformat(), command=' '.join(sys.argv))
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix('.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    lines = ['# TRAIN-only LOO evaluation', '', 'Date: '+result['date'],
             'Annotation: '+result['annotation'], 'Split: TRAIN whole-image leave-'+args.held_group+'-out',
             'Command: '+result['command'], '', result['note'], '',
             f'Images: {result["images"]}; GT: {result["gt"]}.', '',
             '| Group | Held out | AP | AP50 | AP75 | R50 | R75 |',
             '|---|---|---:|---:|---:|---:|---:|']
    for group, m in result['subtype_metrics'].items():
        lines.append(f'| {group} | {group == args.held_group} | {m["map"]:.8f} | '
                     f'{m["ap50"]:.8f} | {m["ap75"]:.8f} | {m["recall50"]:.8f} | {m["recall75"]:.8f} |')
    lines += ['', '| Group | IoU | Proposal coverage | Decoded | Score-passing | Final |',
              '|---|---:|---:|---:|---:|---:|']
    for group, thresholds in result['stage_coverage'].items():
        for threshold, values in thresholds.items():
            lines.append('| '+group+' | '+threshold+' | '+' | '.join(
                f'{values[k]:.6f}' for k in ('proposed', 'refined', 'scored', 'final'))+' |')
    prefix.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(report=str(prefix.with_suffix('.md')),
                          held_group=args.held_group,
                          held_metrics=result['subtype_metrics'][args.held_group]), indent=2))


if __name__ == '__main__':
    main()

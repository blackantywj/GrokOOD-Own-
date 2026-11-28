"""Read-only TRAIN-held-group ranking diagnosis; never fits on freight TEST.

Assign each decoded box to its maximum-IoU GT for this diagnostic only.
Conditional positive ranking is NOT AP, a counterfactual NMS result, or a
causal decomposition. No detector score/box/evaluation setting is changed.
"""
import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from diagnose_prototype_predictions import group_name, sha256
from diagnose_prototype_proposals import pairwise_iou


def image_ranking(gt, boxes, scores):
    gt = np.asarray(gt, dtype=float).reshape(-1, 4)
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    scores = np.asarray(scores, dtype=float).reshape(-1)
    if len(scores) != len(boxes) or not all(np.isfinite(x).all() for x in (gt, boxes, scores)):
        raise ValueError('Finite corresponding boxes/scores required')
    overlap = pairwise_iou(gt, boxes)
    if not len(gt):
        return []
    if not len(boxes):
        return [dict(positive_candidates=0) for _ in gt]
    owner = overlap.argmax(axis=0)
    maximum = overlap.max(axis=0)
    bg = np.sort(scores[maximum == 0])  # genuine IoU-zero background, no fitted threshold
    rows = []
    for j in range(len(gt)):
        eligible = np.flatnonzero((owner == j) & (maximum >= .5))
        row = dict(positive_candidates=len(eligible))
        if len(eligible):
            q = overlap[j, eligible]
            s = scores[eligible]
            # Scores can tie under AMP. Report mean IoU over all top-score
            # ties instead of favorably/arbitrarily selecting a tie.
            top = s == s.max()
            q_top = float(q[top].mean())
            row.update(best_iou=float(q.max()), top_score_iou=q_top,
                       ranking_regret=float(q.max()-q_top),
                       high_quality_available=bool(q.max() >= .75),
                       top_score_high_quality_fraction=float((q[top] >= .75).mean()))
            if len(bg):
                # P(positive score > background score) + .5 P(tie), per GT.
                pos_score = float(s.max())
                low = np.searchsorted(bg, pos_score, side='left')
                high = np.searchsorted(bg, pos_score, side='right')
                row['positive_background_concordance'] = float((low+.5*(high-low))/len(bg))
        rows.append(row)
    return rows


def summarize(rows):
    valid = [r for r in rows if r['positive_candidates']]
    result = dict(gt=len(rows), images=len({r['image_id'] for r in rows}),
                  eligible_gt=len(valid), eligible_fraction=len(valid)/len(rows) if rows else None)
    for key in ('positive_candidates', 'best_iou', 'top_score_iou', 'ranking_regret',
                'positive_background_concordance'):
        values = [r[key] for r in valid if key in r]
        result[key] = float(np.mean(values)) if values else None
    available = [r for r in valid if r['high_quality_available']]
    result['high_quality_gt'] = len(available)
    result['top_score_quality75_given_available'] = float(np.mean(
        [r['top_score_high_quality_fraction'] for r in available])) if available else None
    return result


def diagnose_arm(root, fold, arm, allowed_annotation, expected_hash):
    meta_path = root/f'{fold}_{arm}'/'validation_stages_export.json'
    meta = json.loads(meta_path.read_text())
    assert meta['observer_only'] and meta['retained_boxes_exactly_match_original_predictions']
    annotation_path = Path(meta['annotation']).resolve()
    assert str(annotation_path) == allowed_annotation
    assert sha256(annotation_path) == expected_hash
    assert sha256(meta['stages']) == meta['sha256']
    prediction = json.loads(Path(meta['prediction_manifest']).read_text())
    assert prediction['annotation'] == str(annotation_path)
    annotation = json.loads(annotation_path.read_text())
    by_image = defaultdict(list)
    for a in annotation['annotations']:
        assert group_name(a) in {'car', 'van', 'truck', 'bus'}, 'Non-source class forbidden'
        if not (a.get('ignore', 0) or a.get('iscrowd', 0)):
            by_image[a['image_id']].append(a)
    with Path(meta['stages']).open('rb') as stream:
        stages = pickle.load(stream)
    assert len(stages) == len(prediction['image_ids'])
    rows = []
    for image_id, stage in zip(prediction['image_ids'], stages):
        annotations = by_image[image_id]
        gt = np.asarray([a['bbox'] for a in annotations], dtype=float).reshape(-1, 4)
        gt[:, 2:] += gt[:, :2]
        measured = image_ranking(gt, stage['boxes'], stage['scores'][:, 0])
        for a, row in zip(annotations, measured):
            row.update(image_id=image_id, gt_id=a['id'], group=group_name(a))
            rows.append(row)
    groups = sorted({r['group'] for r in rows})
    return dict(annotation=str(annotation_path), annotation_sha256=expected_hash,
                stage_manifest=str(meta_path), stage_sha256=meta['sha256'],
                summaries={g: summarize([r for r in rows if r['group'] == g]) for g in groups},
                records=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output-prefix', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    manifest = json.loads(Path(plan['data_manifest']).read_text())
    root = Path(plan['work_dir'])
    audit = json.loads((root/'finalrunner_paired_protocol_audit.json').read_text())
    assert audit['status'] == 'completed' and all(audit['final_hash_checks'].values())
    out = args.output_prefix.resolve()
    assert not out.with_suffix('.json').exists() and not out.with_suffix('.md').exists()
    result = dict(date=datetime.now().astimezone().isoformat(), command=' '.join(sys.argv),
                  split='Original TRAIN whole-image leave-van/truck/bus-out; no freight TEST',
                  plan=str(args.plan.resolve()), plan_sha256=sha256(args.plan), arms={})
    for fold in ('van', 'truck', 'bus'):
        allowed = manifest['folds'][fold]['outputs']['heldout_annotation']
        for arm in ('D', 'S'):
            result['arms'][f'{fold}_{arm}'] = diagnose_arm(root, fold, arm, allowed['path'], allowed['sha256'])
    result['caveat'] = ('GT ownership and IoU >= .5 are analysis-only; per-GT top-score IoU is '
        'conditional on positive boxes and omits competing backgrounds, other objects, NMS and AP '
        'ordering. Concordance uses only IoU-zero background. Ties are averaged. D/S candidate '
        'sets differ; changes are descriptive, not isolated causal effects. No score is modified.')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix('.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    lines = ['# Source-only LOO ranking diagnosis', '', result['date'], '', result['command'], '',
             result['split'], '', '| Fold/arm | Group | GT | Images | Eligible % | Best IoU | Top-score IoU | Regret | Top75 given available | Pos/bg concordance |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    fmt = lambda x: 'NA' if x is None else f'{x:.6f}'
    for key, data in result['arms'].items():
        for group, s in data['summaries'].items():
            values = [100*s['eligible_fraction'], s['best_iou'], s['top_score_iou'],
                      s['ranking_regret'], s['top_score_quality75_given_available'], s['positive_background_concordance']]
            lines.append(f'| {key} | {group} | {s["gt"]} | {s["images"]} | '+' | '.join(map(fmt, values))+' |')
    lines += ['', 'Eligible % denominator: all nonignored GT of that group. Means condition on eligible GT; image counts overlap.',
              '', result['caveat'], '', '## Annotation sources', '']
    lines += [f'- {key}: {data["annotation"]}' for key, data in result['arms'].items()]
    out.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print(str(out.with_suffix('.md')))


if __name__ == '__main__':
    main()

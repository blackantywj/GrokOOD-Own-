"""Test-only freight-car ranking-space diagnostic.

This is a GT-assisted replay of a frozen detector cache.  It does not fit a
model, choose a deployable method, or alter coordinates.  Freight labels are
used only to measure post-hoc diagnostic headroom.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import pickle
import sys

import numpy as np

from analyze_common_private_subtypes import isolated_fast
from diagnose_loo_nms_oracle import (
    ARMS as ALL_VEHICLE_ARMS, best_iou, capacity, nms, oracle_scores,
    predictions_xywh, replay_status, variants,
)
from diagnose_prototype_predictions import group_name, sha256
from diagnose_prototype_proposals import pairwise_iou


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'work_dirs/sliprs_l_vehicle_freight_protoevenreadout_polyak_e1_20260927'
STAGES_META = WORK / 'validation_stages_export.json'
PRED_META = WORK / 'validation_export.json'
ARMS = ALL_VEHICLE_ARMS + ('freight_target_rank_only',)


def target_records(annotation):
    data = json.loads(annotation.read_text())
    records = []
    by_image = defaultdict(list)
    target_by_image = defaultdict(list)
    for ann in data['annotations']:
        if ann.get('ignore', 0) or ann.get('iscrowd', 0):
            raise ValueError('Ignored/crowd GT unsupported')
        subtype = group_name(ann)
        row = dict(image_id=ann['image_id'], bbox=ann['bbox'], subtype=subtype)
        records.append(row)
        by_image[ann['image_id']].append(row)
        if subtype == 'freight_car':
            target_by_image[ann['image_id']].append(ann['bbox'])
    return data, records, by_image, target_by_image


def freight_target_rank_only(stage, target_gt):
    boxes = np.asarray(stage['boxes'])
    scores = np.asarray(stage['scores'])[:, 0]
    q = pairwise_iou(target_gt, boxes).max(0) if len(target_gt) else np.zeros(len(boxes))
    return nms(boxes, oracle_scores(q, scores, stage['score_thr'], 'prenms_rank_only'), stage)


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-prefix', type=Path, required=True)
    args = parser.parse_args()
    prefix = args.output_prefix.resolve()
    if prefix.with_suffix('.json').exists() or prefix.with_suffix('.md').exists():
        raise FileExistsError(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    meta = json.loads(STAGES_META.read_text())
    predmeta = json.loads(PRED_META.read_text())
    if not meta['observer_only'] or not meta['retained_boxes_exactly_match_original_predictions']:
        raise ValueError('Stage cache was not audited as observer-only')
    annotation = Path(meta['annotation'])
    if str(annotation) != predmeta['annotation']:
        raise ValueError('Stage and prediction annotations differ')
    if sha256(Path(meta['stages'])) != meta['sha256']:
        raise ValueError('Stage cache hash mismatch')
    if sha256(Path(predmeta['predictions'])) != predmeta['sha256']:
        raise ValueError('Prediction cache hash mismatch')
    data, records, by_image, target_by_image = target_records(annotation)
    ids = predmeta['image_ids']
    if ids != [im['id'] for im in data['images']]:
        raise ValueError('Image order mismatch')
    with Path(meta['stages']).open('rb') as stream:
        stages = pickle.load(stream)
    with Path(predmeta['predictions']).open('rb') as stream:
        original_predictions = pickle.load(stream)
    if len(stages) != len(ids) or len(original_predictions) != len(ids):
        raise ValueError('Cache length mismatch')

    predictions = {k: {} for k in ARMS}
    coverage = defaultdict(lambda: defaultdict(float))
    capacities = defaultdict(lambda: defaultdict(int))
    population = Counter()
    replay = Counter()
    score_regret = []
    for index, (image_id, stage, original) in enumerate(
            zip(ids, stages, original_predictions), 1):
        np.testing.assert_array_equal(stage['retained_boxes'], original[0])
        if any(len(v) for v in original[1:]):
            raise ValueError('Unexpected multiclass output')
        gt_all = np.asarray([r['bbox'] for r in by_image[image_id]], dtype=float).reshape(-1, 4)
        gt_all[:, 2:] += gt_all[:, :2]
        gt_target = np.asarray(target_by_image.get(image_id, []),
                               dtype=float).reshape(-1, 4)
        if len(gt_target):
            gt_target[:, 2:] += gt_target[:, :2]
        outputs = variants(stage, gt_all)
        outputs['freight_target_rank_only'] = freight_target_rank_only(stage, gt_target)
        replay[replay_status(outputs['cpu_original'], outputs['original'])] += 1
        decoded = np.asarray(stage['boxes'])
        eligible = decoded[stage['scores'][:, 0] > stage['score_thr']]
        candidates = dict(decoded_all=decoded, decoded_eligible=eligible)
        candidates.update({k: v[:, :4] for k, v in outputs.items()})
        for kind, boxes in candidates.items():
            population[kind] += len(boxes)
            if len(gt_target):
                hit = best_iou(gt_target, boxes)
                coverage['freight_car'][f'{kind}_best_iou_sum'] += float(hit.sum())
                for threshold in (.5, .75):
                    coverage['freight_car'][f'{kind}_coverage{threshold}'] += int(
                        (hit >= threshold).sum())
                if kind in ('decoded_all', 'decoded_eligible'):
                    for threshold, count in capacity(gt_target, boxes).items():
                        capacities['freight_car'][f'{kind}_capacity{threshold}'] += count
        for kind, boxes in outputs.items():
            predictions[kind][image_id] = predictions_xywh(boxes)
        # Per-GT regret: best eligible quality versus the highest-scoring
        # eligible candidate with nonzero target overlap. This is descriptive.
        if len(gt_target):
            ious = pairwise_iou(gt_target, decoded)
            eligible_mask = stage['scores'][:, 0] > stage['score_thr']
            for row in ious:
                positive = row > 0
                available = positive & eligible_mask
                if available.any():
                    ranked = np.flatnonzero(available)[
                        np.lexsort((np.flatnonzero(available), -stage['scores'][available, 0]))[0]]
                    score_regret.append(dict(
                        top_score_iou=float(row[ranked]),
                        best_eligible_iou=float(row[available].max()),
                        best_all_iou=float(row.max()),
                        eligible_count=int(available.sum()),
                    ))
        if index % 250 == 0:
            print(json.dumps(dict(images=index, total=len(ids))), flush=True)

    metrics = {}
    for kind in ARMS:
        metrics[kind] = isolated_fast(records, predictions[kind], 'freight_car')
        print(json.dumps(dict(arm=kind, metrics=metrics[kind])), flush=True)
    historical = json.loads((
        ROOT / 'dataset_stats/atr_umod_common_private_subtypes_20260927_163812.json'
    ).read_text())
    if historical['arms']['best28']['manifest'] != str(PRED_META):
        raise ValueError('Historical reference is not the exact best28 output')
    for key in ('map', 'ap50', 'ap75', 'recall50', 'recall75'):
        if abs(metrics['original'][key] -
               historical['arms']['best28']['metrics']['freight_car'][key]) > 1e-12:
            raise ValueError(f'Historical freight metric mismatch: {key}')

    target_count = sum(r['subtype'] == 'freight_car' for r in records)
    target_images = len({r['image_id'] for r in records
                         if r['subtype'] == 'freight_car'})
    geometry = {}
    for key, value in coverage['freight_car'].items():
        geometry[key] = value / target_count
    regret = {}
    if score_regret:
        for key in ('top_score_iou', 'best_eligible_iou', 'best_all_iou'):
            regret[key] = float(np.mean([r[key] for r in score_regret]))
        regret['mean_best_eligible_minus_top_score'] = (
            regret['best_eligible_iou'] - regret['top_score_iou'])
        regret['mean_best_all_minus_best_eligible'] = (
            regret['best_all_iou'] - regret['best_eligible_iou'])
        regret['gt_with_positive_eligible_candidate'] = len(score_regret)
        regret['gt_total'] = target_count

    payload = dict(
        status='completed',
        date=datetime.now().astimezone().isoformat(),
        command=' '.join(sys.argv),
        dataset_root=str(annotation.parent),
        annotation=str(annotation),
        annotation_sha256=sha256(annotation),
        images=len(ids),
        total_gt=len(records),
        freight_gt=target_count,
        freight_images=target_images,
        freight_gt_fraction=target_count/len(records),
        freight_image_fraction=target_images/len(ids),
        source_work_dir=str(WORK),
        stages=str(meta['stages']),
        stages_sha256=meta['sha256'],
        predictions=str(predmeta['predictions']),
        predictions_sha256=predmeta['sha256'],
        source_hashes={str(p): sha256(p) for p in (
            Path(__file__), ROOT / 'tools/diagnose_loo_nms_oracle.py',
            ROOT / 'tools/analyze_common_private_subtypes.py')},
        metrics=metrics,
        geometry=geometry,
        one_to_one_capacity_counts=dict(capacities['freight_car']),
        candidate_population=dict(population),
        replay_audit=dict(replay),
        ranking_regret=regret,
        protocol=(
            'Frozen best28 detector cache on original freight-known TEST. '
            'All-vehicle GT defines the primary oracle scores; the separately '
            'named freight_target_rank_only arm is an unrealistic target-aware '
            'optimistic reference. Freight GT is used only for post-hoc '
            'quality/IoU diagnostics; no '
            'fit, threshold selection, training, or model selection. '
            'Rank-only preserves the original per-image eligible score multiset. '
            'Quality arms map IoU to (score_thr,1] and keep the original NMS '
            'config. AP is isolated freight AP: other subtype overlaps are '
            'ignored, real background remains FP. Oracle arms are not deployable '
            'and are not global AP upper bounds.'
        ),
    )
    prefix.with_suffix('.json').write_text(json.dumps(payload, indent=2, allow_nan=False))
    lines = [
        '# Freight-car NMS/ranking-space diagnostic', '',
        payload['date'],
        f'Command: {payload["command"]}',
        f'Dataset: {payload["dataset_root"]}',
        f'Annotation: {payload["annotation"]}',
        f'Split: original freight-known TEST, single vehicle detection.',
        f'Images: {len(ids)}; total GT: {len(records)}; freight GT: {target_count} '
        f'({target_count/len(records):.2%}); freight images: {target_images} '
        f'({target_images/len(ids):.2%}).',
        '',
        payload['protocol'], '',
        '| Arm | Isolated freight AP | AP50 | AP75 | R50 | R75 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for kind in ARMS:
        m = metrics[kind]
        lines.append(f'| {kind} | {m["map"]:.6f} | {m["ap50"]:.6f} | '
                     f'{m["ap75"]:.6f} | {m["recall50"]:.6f} | {m["recall75"]:.6f} |')
    lines += [
        '', 'Primary score oracles rank by best IoU to ANY vehicle GT. '
        'freight_target_rank_only instead explicitly knows freight GT and '
        'must not be used for model selection.', '',
        '## Freight geometry', '',
        '| Candidate set | IoU=.50 coverage | IoU=.75 coverage | '
        'one-to-one capacity .50 | one-to-one capacity .75 |',
        '|---|---:|---:|---:|---:|',
    ]
    for kind in ('decoded_all', 'decoded_eligible', 'original', 'cpu_original',
                 'prenms_rank_only', 'prenms_quality_eligible',
                 'prenms_quality_all', 'freight_target_rank_only'):
        cap50 = (f'{capacities["freight_car"][kind+"_capacity0.5"]/target_count:.6f}'
                 if kind in ('decoded_all', 'decoded_eligible') else '—')
        cap75 = (f'{capacities["freight_car"][kind+"_capacity0.75"]/target_count:.6f}'
                 if kind in ('decoded_all', 'decoded_eligible') else '—')
        lines.append(f'| {kind} | {geometry.get(kind+"_coverage0.5", 0):.6f} | '
                     f'{geometry.get(kind+"_coverage0.75", 0):.6f} | {cap50} | {cap75} |')
    lines += [
        '', '## Ranking regret among positive eligible candidates', '',
        'Here positive means any overlap > 0, not a detection TP or assigned '
        'positive RoI. Weak overlap with a neighbouring object can dominate the '
        'top score; these conditional means are not localization-only error.', '',
        '| Metric | Value |',
        '|---|---:|',
        f'| Mean top-score IoU | {regret.get("top_score_iou", 0):.6f} |',
        f'| Mean best eligible IoU | {regret.get("best_eligible_iou", 0):.6f} |',
        f'| Mean best all IoU | {regret.get("best_all_iou", 0):.6f} |',
        f'| Best eligible minus top-score | {regret.get("mean_best_eligible_minus_top_score", 0):+.6f} |',
        f'| Best all minus best eligible | {regret.get("mean_best_all_minus_best_eligible", 0):+.6f} |',
        f'| GTs with positive eligible candidate | {regret.get("gt_with_positive_eligible_candidate", 0)} / {target_count} |',
        '', '## Interpretation', '',
        'The gap between CPU-original AP and rank-only AP is the largest '
        'direct indicator of score/NMS ordering headroom while preserving the '
        'existing eligible score multiset. The eligible-to-all gap measures '
        'additional score-threshold headroom. Both are GT-assisted counterfactuals; '
        'they do not show that a learned scorer will improve freight_car or known '
        'classes. Freight labels were not used to fit or select a model.',
        '',
        f'CPU/GPU replay audit: {dict(replay)}.',
    ]
    prefix.with_suffix('.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(report=str(prefix.with_suffix('.md')), status='completed')), flush=True)


if __name__ == '__main__':
    run()

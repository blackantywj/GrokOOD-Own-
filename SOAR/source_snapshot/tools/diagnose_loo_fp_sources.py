#!/usr/bin/env python3
"""Diagnose isolated-subtype false-positive sources for the OOD450 LOO arms.

This is a read-only CPU diagnostic.  The matching/AP path intentionally mirrors
``analyze_common_private_subtypes.isolated_fast``: ten IoU thresholds, 101
recall points, one best target per detection, and non-target overlap ignored at
the current threshold.  The additional labels describe only non-ignored FPs;
they are not a causal decomposition of AP.
"""

from collections import Counter, defaultdict
from datetime import datetime
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from analyze_common_private_subtypes import isolated_fast, overlaps_xywh
from diagnose_prototype_predictions import group_name, sha256
from evaluate_vehicle_subtypes import load_predictions


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_PREFIX = ROOT / 'dataset_stats' / 'ood450_loo_fp_sources_20261009'
THRESHOLDS = np.linspace(0.50, 0.95, 10)
FP_SOURCE_NAMES = (
    'target_duplicate',
    'other_localization',
    'target_localization',
    'pure_background',
    'ambiguous',
)
RUNS = {
    'van_D': ROOT / 'work_dirs/ood450_loo_20261009/van_D/validation_export.json',
    'van_S': ROOT / 'work_dirs/ood450_loo_20261009/van_S/validation_export.json',
    'truck_D': ROOT / 'work_dirs/ood450_loo_20261009/truck_D/validation_export.json',
    'truck_S': ROOT / 'work_dirs/ood450_loo_20261009/truck_S/validation_export.json',
    'bus_D': ROOT / 'work_dirs/ood450_loo_20261009/bus_D/validation_export.json',
    'bus_S': ROOT / 'work_dirs/ood450_loo_20261009/bus_S/validation_export.json',
}


def _threshold_key(value):
    return f'{float(value):.2f}'


def _empty_sources():
    return {name: 0 for name in FP_SOURCE_NAMES}


def _fp_source(target_iou, other_iou, threshold):
    """Assign a non-ignored, non-TP prediction to one FP source.

    ``ambiguous`` is deliberately retained for a positive target/other IoU
    tie below threshold.  It prevents silently forcing a tie into one class.
    """
    if target_iou == 0.0 and other_iou == 0.0:
        return 'pure_background'
    if (other_iou > 0.0 and other_iou < threshold
            and other_iou > target_iou):
        return 'other_localization'
    if (target_iou > 0.0 and target_iou < threshold
            and target_iou > other_iou):
        return 'target_localization'
    if (np.isclose(target_iou, other_iou, rtol=0.0, atol=1e-12)
            and target_iou > 0.0 and target_iou < threshold):
        return 'ambiguous'
    # This covers zero-target/positive-other overlap (already handled above),
    # numerical edge cases, and any future label combination not safely
    # attributable to one side.
    if target_iou == 0.0 and other_iou > 0.0 and other_iou < threshold:
        return 'other_localization'
    if target_iou > 0.0 and target_iou < threshold:
        return 'target_localization'
    return 'ambiguous'


def _events_for_threshold(records, predictions, subtype, threshold):
    """Return isolated_fast-compatible global ranked events for one threshold."""
    anns = defaultdict(list)
    for row in records:
        anns[row['image_id']].append(row)

    events = []
    for image_id, detections in predictions.items():
        if not detections:
            continue
        boxes = [d[0] for d in detections]
        scores = np.asarray([d[1] for d in detections], dtype=float)
        targets = [r['bbox'] for r in anns[image_id]
                   if r['subtype'] == subtype]
        others = [r['bbox'] for r in anns[image_id]
                  if r['subtype'] != subtype]
        target_iou = overlaps_xywh(boxes, targets)
        other_iou = overlaps_xywh(boxes, others)
        if targets:
            best_target = target_iou.argmax(axis=1)
            best_target_iou = target_iou.max(axis=1)
        else:
            best_target = np.zeros(len(boxes), dtype=int)
            best_target_iou = np.zeros(len(boxes), dtype=float)
        best_other_iou = (other_iou.max(axis=1)
                          if others else np.zeros(len(boxes), dtype=float))
        used = np.zeros(len(targets), dtype=bool)
        for index in np.argsort(-scores, kind='stable'):
            target_iou_value = float(best_target_iou[index])
            other_iou_value = float(best_other_iou[index])
            if (targets and target_iou_value >= threshold
                    and not used[best_target[index]]):
                used[best_target[index]] = True
                outcome = 'tp'
                source = None
            elif other_iou_value >= threshold:
                # This is deliberately before duplicate labeling.  It mirrors
                # isolated_fast's ``~hit & other_iou >= threshold`` assignment:
                # an already-used target is still ignored when the same box
                # overlaps another subtype at the current threshold.
                outcome = 'ignored'
                source = 'other_overlap'
            elif targets and target_iou_value >= threshold:
                outcome = 'fp'
                source = 'target_duplicate'
            else:
                outcome = 'fp'
                source = _fp_source(target_iou_value, other_iou_value, threshold)
            events.append(dict(score=float(scores[index]), outcome=outcome,
                                source=source))

    # Match isolated_fast's exact NumPy stable ordering.  Python's stable sort
    # is usually equivalent, but this export contains many tied float scores;
    # using the same argsort implementation avoids changing AP at the final
    # floating-point digits.
    order = np.argsort(-np.asarray([event['score'] for event in events]),
                       kind='stable')
    return [events[index] for index in order]


def _ap_from_events(events, total_gt):
    if not events:
        return dict(ap=0.0, recall=0.0)
    tp = np.cumsum([event['outcome'] == 'tp' for event in events])
    fp = np.cumsum([event['outcome'] == 'fp' for event in events])
    recall = tp / max(total_gt, 1)
    precision = tp / np.maximum(tp + fp, 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    lookup = np.searchsorted(recall, np.linspace(0.0, 1.0, 101), side='left')
    samples = np.zeros(101)
    valid = lookup < len(envelope)
    samples[valid] = envelope[lookup[valid]]
    return dict(ap=float(samples.mean()), recall=float(recall[-1]))


def _at_recall50(events, total_gt):
    if total_gt <= 0:
        return None
    tp_seen = 0
    cutoff_index = None
    for index, event in enumerate(events):
        if event['outcome'] == 'tp':
            tp_seen += 1
        if tp_seen / total_gt >= 0.50:
            cutoff_index = index
            break
    if cutoff_index is None:
        return None
    prefix = events[:cutoff_index + 1]
    fp_sources = _empty_sources()
    for event in prefix:
        if event['outcome'] == 'fp':
            fp_sources[event['source']] += 1
    tp_count = sum(event['outcome'] == 'tp' for event in prefix)
    ignored_count = sum(event['outcome'] == 'ignored' for event in prefix)
    fp_count = sum(event['outcome'] == 'fp' for event in prefix)
    return dict(
        gt=int(total_gt),
        target_recall=0.50,
        rank_1_based=int(cutoff_index + 1),
        score_cutoff=float(prefix[-1]['score']),
        tp=int(tp_count),
        recall=float(tp_count / total_gt),
        ignored=int(ignored_count),
        fp=int(fp_count),
        fp_sources=fp_sources,
    )


def classify_threshold(records, predictions, subtype, threshold):
    """Classify all predictions for one subtype and one IoU threshold."""
    threshold = float(threshold)
    events = _events_for_threshold(records, predictions, subtype, threshold)
    total_gt = sum(row['subtype'] == subtype for row in records)
    counts = Counter(event['outcome'] for event in events)
    fp_sources = _empty_sources()
    for event in events:
        if event['outcome'] == 'fp':
            fp_sources[event['source']] += 1
    ignored_sources = {'other_overlap': int(counts['ignored'])}
    assert sum(fp_sources.values()) == counts['fp']
    assert counts['tp'] + counts['ignored'] + counts['fp'] == len(events)
    tp_scores = [event['score'] for event in events if event['outcome'] == 'tp']
    ap = _ap_from_events(events, total_gt)
    return dict(
        threshold=threshold,
        gt=int(total_gt),
        predictions=int(len(events)),
        tp=int(counts['tp']),
        ignored=int(counts['ignored']),
        fp=int(counts['fp']),
        fp_sources=fp_sources,
        fp_source_ratios={name: (count / max(counts['fp'], 1))
                          for name, count in fp_sources.items()},
        ignored_sources=ignored_sources,
        ap=ap['ap'],
        recall=ap['recall'],
        tp_score_median=(float(np.median(tp_scores)) if tp_scores else None),
        at_recall50=_at_recall50(events, total_gt),
    )


def diagnose_subtype(records, predictions, subtype, thresholds=None):
    """Return source counts and isolated_fast-equivalent metrics for a group."""
    if thresholds is None:
        thresholds = THRESHOLDS
    thresholds = [float(value) for value in thresholds]
    rows = {
        _threshold_key(value): classify_threshold(records, predictions, subtype, value)
        for value in thresholds
    }
    isolated = isolated_fast(records, predictions, subtype)
    # The CLI uses all ten thresholds.  Keeping the fallback makes the public
    # seam useful for focused one-threshold tests without pretending that a
    # partial threshold set is an AP50:95 recomputation.
    reconstructed = dict(
        map=(float(np.mean([row['ap'] for row in rows.values()]))
             if len(rows) == len(THRESHOLDS) else float(isolated['map'])),
        ap50=(rows[_threshold_key(0.50)]['ap']
              if _threshold_key(0.50) in rows else float(isolated['ap50'])),
        ap75=(rows[_threshold_key(0.75)]['ap']
              if _threshold_key(0.75) in rows else float(isolated['ap75'])),
        recall50=(rows[_threshold_key(0.50)]['recall']
                  if _threshold_key(0.50) in rows else float(isolated['recall50'])),
        recall75=(rows[_threshold_key(0.75)]['recall']
                  if _threshold_key(0.75) in rows else float(isolated['recall75'])),
    )
    # The source-diagnosis path is the recomputed result used by the manifest
    # validation.  Keep the imported isolated_fast output separately as an
    # independent implementation/reference check rather than using it as the
    # validation answer itself.
    row50 = rows[_threshold_key(0.50)]
    recomputed_metrics = dict(reconstructed)
    recomputed_metrics.update(
        gt=int(row50['gt']),
        ignored_predictions50=int(row50['ignored']),
        predictions=int(row50['predictions']),
    )
    count_abs_diff = {
        'ignored_predictions50': abs(
            recomputed_metrics['ignored_predictions50']
            - int(isolated['ignored_predictions50'])),
        'predictions': abs(
            recomputed_metrics['predictions'] - int(isolated['predictions'])),
    }
    return dict(
        subtype=subtype,
        thresholds=rows,
        metrics=recomputed_metrics,
        isolated_fast_reference={key: (float(value) if isinstance(value, (float, np.floating))
                                       else value) for key, value in isolated.items()},
        reconstructed_metrics=reconstructed,
        metric_abs_diff={key: abs(reconstructed[key] - isolated[key])
                         for key in reconstructed},
        count_abs_diff=count_abs_diff,
    )


def _load_records(manifest_path, held_group):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text())
    annotation_path = Path(manifest['annotation']).resolve()
    annotation_text = str(annotation_path)
    if ('ood_freight_known_test' in annotation_text
            or 'original_test' in annotation_text):
        raise ValueError('original freight TEST annotation is out of scope')
    annotation = json.loads(annotation_path.read_text())
    images = annotation['images']
    if [image['id'] for image in images] != manifest['image_ids']:
        raise ValueError(f'{manifest_path}: image order differs from annotation')
    if len(annotation['categories']) != 1 or annotation['categories'][0]['name'] != 'vehicle':
        raise ValueError('LOO source evaluation requires one vehicle category')
    records = []
    for ann in annotation['annotations']:
        if ann.get('iscrowd', 0) or ann.get('ignore', 0):
            raise ValueError('LOO FP source diagnosis requires nonignored GT only')
        records.append(dict(image_id=ann['image_id'], bbox=ann['bbox'],
                            subtype=group_name(ann)))
    groups = sorted({row['subtype'] for row in records})
    if held_group not in groups or set(groups) - {'car', 'van', 'truck', 'bus'}:
        raise ValueError(f'invalid LOO groups: {groups}')
    prediction_path = Path(manifest['predictions']).resolve()
    if sha256(prediction_path) != manifest['sha256']:
        raise ValueError(f'{manifest_path}: prediction hash mismatch')
    predictions = load_predictions(prediction_path, images)
    return manifest_path, manifest, annotation_path, annotation, records, predictions, groups


def diagnose_manifest(manifest_path, held_group):
    """Diagnose one saved fold/arm export without invoking the evaluator."""
    (manifest_path, manifest, annotation_path, annotation, records,
     predictions, groups) = _load_records(manifest_path, held_group)
    by_group = {
        group: diagnose_subtype(records, predictions, group)
        for group in groups
    }
    heldout_path = manifest_path.parent / 'heldout_evaluation.json'
    saved = json.loads(heldout_path.read_text())
    validation = {}
    for group in groups:
        expected = saved['subtype_metrics'][group]
        actual = by_group[group]['metrics']
        keys = ('map', 'ap50', 'ap75', 'recall50', 'recall75')
        diffs = {key: abs(actual[key] - expected[key]) for key in keys}
        count_keys = ('ignored_predictions50', 'predictions')
        count_diffs = {key: abs(actual[key] - expected[key])
                       for key in count_keys}
        validation[group] = dict(
            expected={key: float(expected[key]) for key in keys},
            actual={key: float(actual[key]) for key in keys},
            abs_diff=diffs,
            expected_counts={key: int(expected[key]) for key in count_keys},
            actual_counts={key: int(actual[key]) for key in count_keys},
            count_abs_diff=count_diffs,
            max_abs_diff=max(diffs.values()),
            count_match=all(value == 0 for value in count_diffs.values()),
            match=(all(value < 1e-10 for value in diffs.values())
                   and all(value == 0 for value in count_diffs.values())),
        )
    script_path = Path(__file__).resolve()
    annotation_hash_match = sha256(annotation_path) == saved.get('annotation_sha256')
    return dict(
        manifest=str(manifest_path),
        manifest_sha256=sha256(manifest_path),
        heldout_evaluation=str(heldout_path),
        annotation=str(annotation_path),
        annotation_sha256=sha256(annotation_path),
        prediction_sha256=manifest['sha256'],
        images=len(annotation['images']),
        gt=len(records),
        held_group=held_group,
        groups=groups,
        dataset_root=str(annotation_path.parent.parent.resolve()),
        predictions=str(Path(manifest['predictions']).resolve()),
        source_hashes={
            str(script_path): sha256(script_path),
            str(manifest_path): sha256(manifest_path),
            str(annotation_path): sha256(annotation_path),
            str(Path(manifest['predictions']).resolve()): manifest['sha256'],
            str(heldout_path): sha256(heldout_path),
        },
        subtype_metrics=by_group,
        heldout_validation=validation,
        hash_checks={
            'prediction_manifest_sha256_match':
                sha256(Path(manifest['predictions']).resolve()) == manifest['sha256'],
            'annotation_heldout_sha256_match': bool(annotation_hash_match),
        },
    )


def _default_runs():
    return RUNS


def _fold_arm_label(name):
    fold, arm = name.split('_')
    return fold, arm


def _fmt(value, digits=6):
    if value is None:
        return 'NA'
    return f'{value:.{digits}f}'


def _fmt_sources(values):
    return ', '.join(f'{name}={values[name]}' for name in FP_SOURCE_NAMES)


def _md_report(payload):
    lines = [
        '# OOD450 LOO false-positive source diagnosis', '',
        f"Date: {payload['date']}",
        f"Dataset root: `{payload['dataset_root']}`",
        f"Command: `{payload['command']}`", '',
        'This is a CPU-only, read-only diagnosis of the six saved TRAIN-only '
        'leave-group-out prediction exports. Existing isolated-AP semantics are '
        'recomputed from those exports only for consistency checking; there is '
        'no new inference or training. The original freight TEST annotation '
        'and predictions were not read.', '',
        payload['protocol'], '',
        'The denominator `GT` is the target subtype GT count for that fold. '
        '`predictions = TP + ignored + FP`; ignored predictions overlap a '
        'non-target GT at or above the current IoU threshold. The five FP '
        'source counts partition all non-ignored FPs; source ratios use '
        'non-ignored FP as denominator.', '',
        '## AP reproduction against saved heldout evaluation', '',
        '| Arm | Group | GT | Saved AP | Recomputed AP | Saved AP50 | Recomputed AP50 | Saved AP75 | Recomputed AP75 | Saved ignored@.50 | Recomputed ignored@.50 | Saved predictions | Recomputed predictions | Max AP abs diff | Match |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|',
    ]
    for name, run in payload['runs'].items():
        fold, arm = _fold_arm_label(name)
        for group in run['groups']:
            check = run['heldout_validation'][group]
            actual = check['actual']
            expected = check['expected']
            lines.append(
                f"| {fold}_{arm} | {group} | {run['subtype_metrics'][group]['thresholds']['0.50']['gt']} | "
                f"{expected['map']:.12f} | {actual['map']:.12f} | "
                f"{expected['ap50']:.12f} | {actual['ap50']:.12f} | "
                f"{expected['ap75']:.12f} | {actual['ap75']:.12f} | "
                f"{check['expected_counts']['ignored_predictions50']} | "
                f"{check['actual_counts']['ignored_predictions50']} | "
                f"{check['expected_counts']['predictions']} | "
                f"{check['actual_counts']['predictions']} | "
                f"{check['max_abs_diff']:.3e} | {check['match']} |")
    lines += ['', '## All thresholds and FP-source counts', '',
               '| Arm | Group | IoU | GT | TP | Ignored | FP | Target duplicate | Other localization | Target localization | Pure background | Ambiguous | TP-score median | Recall at cutoff | Cutoff score | Cutoff rank | Cutoff FP sources |',
               '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
    for name, run in payload['runs'].items():
        fold, arm = _fold_arm_label(name)
        for group in run['groups']:
            rows = run['subtype_metrics'][group]['thresholds']
            for threshold in sorted(rows, key=float):
                row = rows[threshold]
                cutoff = row['at_recall50']
                cutoff_sources = ('; '.join(
                    f'{source}={cutoff["fp_sources"][source]}'
                    for source in FP_SOURCE_NAMES) if cutoff else 'NA')
                lines.append(
                    f"| {fold}_{arm} | {group} | {float(threshold):.2f} | {row['gt']} | "
                    f"{row['tp']} | {row['ignored']} | {row['fp']} | "
                    f"{row['fp_sources']['target_duplicate']} | "
                    f"{row['fp_sources']['other_localization']} | "
                    f"{row['fp_sources']['target_localization']} | "
                    f"{row['fp_sources']['pure_background']} | "
                    f"{row['fp_sources']['ambiguous']} | "
                    f"{_fmt(row['tp_score_median'], 9)} | "
                    f"{_fmt(cutoff['recall'] if cutoff else None, 6)} | "
                    f"{_fmt(cutoff['score_cutoff'] if cutoff else None, 9)} | "
                    f"{cutoff['rank_1_based'] if cutoff else 'NA'} | {cutoff_sources} |")
    lines += ['', '## Focus: van-held bus/truck AP decreases', '',
              'The following deltas describe what accompanied the van-fold '
              'known-group AP changes. They are rank/source-count associations, '
              'not causal attributions. Full per-threshold counts are above and '
              'in the JSON.', '',
              '| Group | IoU | AP delta S-D | Δ target duplicate | Δ other localization | Δ target localization | Δ pure background | Δ ambiguous | Δ cutoff duplicate | Δ cutoff other localization | Δ cutoff target localization | Δ cutoff pure background | Δ cutoff ambiguous |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    van_d = payload['runs']['van_D']
    van_s = payload['runs']['van_S']
    for group in ('bus', 'truck'):
        ap_delta = (van_s['heldout_validation'][group]['actual']['map']
                    - van_d['heldout_validation'][group]['actual']['map'])
        for threshold in ('0.50', '0.75'):
            d = van_d['subtype_metrics'][group]['thresholds'][threshold]
            s = van_s['subtype_metrics'][group]['thresholds'][threshold]
            d_cut = d['at_recall50']
            s_cut = s['at_recall50']
            source_delta = [s['fp_sources'][source] - d['fp_sources'][source]
                            for source in FP_SOURCE_NAMES]
            cutoff_delta = [
                ((s_cut['fp_sources'][source] - d_cut['fp_sources'][source])
                 if d_cut and s_cut else None)
                for source in FP_SOURCE_NAMES]
            lines.append(
                f"| {group} | {float(threshold):.2f} | {ap_delta:+.12f} | "
                + ' | '.join(f'{value:+d}' for value in source_delta)
                + ' | ' + ' | '.join('NA' if value is None else f'{value:+d}'
                                     for value in cutoff_delta) + ' |')
    lines += ['',
              'Full-pool FP-mix check (shares use all nonignored FPs):', '',
              '| Group | IoU | Δ pure-background count | Δ other-localization count | Δ target-duplicate count | Pure-background share D → S | Other-localization share D → S |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for group in ('bus', 'truck'):
        for threshold in ('0.50', '0.75'):
            d = van_d['subtype_metrics'][group]['thresholds'][threshold]
            s = van_s['subtype_metrics'][group]['thresholds'][threshold]
            lines.append(
                f"| {group} | {float(threshold):.2f} | "
                f"{s['fp_sources']['pure_background'] - d['fp_sources']['pure_background']:+d} | "
                f"{s['fp_sources']['other_localization'] - d['fp_sources']['other_localization']:+d} | "
                f"{s['fp_sources']['target_duplicate'] - d['fp_sources']['target_duplicate']:+d} | "
                f"{d['fp_source_ratios']['pure_background']:.3%} → {s['fp_source_ratios']['pure_background']:.3%} | "
                f"{d['fp_source_ratios']['other_localization']:.3%} → {s['fp_source_ratios']['other_localization']:.3%} |")
    lines += ['',
              'Across both van-fold groups, the full ranked FP pool is '
              'count-wise dominated by increased pure-background FPs (+9,229 at '
              'both .50 and .75); full-pool other-localization counts decrease '
              'and target-duplicate counts are flat or lower. At the first '
              'score-ranked prefix reaching 50% target recall, both '
              'pure-background and other-localization counts increase, while '
              'target-duplicate counts do not increase. Thus the saved evidence '
              'chiefly accompanies the AP drops with more pure-background FP '
              'mass, with a mixed prefix-level cross-class-localization signal; '
              'it does not show a target-duplicate increase. These are '
              'descriptive associations, not causal claims.']
    lines += ['', '## Validation and limitations', '',
              f"- AP validation pairs: `{payload['validation']['pairs']}`; "
              f"all AP pairs below `1e-10` and count pairs exact: `{payload['validation']['all_match']}` "
              f"(count pairs `{payload['validation']['count_pairs']}`).",
              f"- Hash validation checks: `{payload['hash_validation']['checks']}`; "
              f"all match: `{payload['hash_validation']['all_match']}` "
              f"(prediction/manifest `{payload['hash_validation']['prediction_manifest_matches']}/6`, "
              f"annotation/heldout `{payload['hash_validation']['annotation_heldout_matches']}/6`).",
              '- A used-target duplicate is labeled target_duplicate only when '
              'the box is not also ignored for other-GT overlap; other-GT '
              'overlap at or above threshold retains isolated_fast precedence.',
              '- Other-GT overlap below threshold remains an FP and is labeled '
              'other_localization only when its maximum IoU is strictly higher '
              'than the target maximum; positive ties are explicit ambiguous.',
              '- Stage/source counts are descriptive and do not establish a '
              'cause for AP changes. Predictions and GT can overlap in ways '
              'that make source labels non-unique without the stated precedence.',
              '- No new inference, training, GPU job, or dataset recount was run; '
              'the existing AP semantics were reproduced for diagnosis without '
              'changing the official evaluation definition.']
    lines += ['', '## Source hashes', '',
              '| Arm | Annotation | Prediction export | Manifest | Heldout evaluation |',
              '|---|---|---|---|---|']
    for name, run in payload['runs'].items():
        hashes = run['source_hashes']
        lines.append(
            f"| {name} | `{run['annotation_sha256']}` | `{run['prediction_sha256']}` | "
            f"`{hashes[run['manifest']]}` | `{hashes[run['heldout_evaluation']]}` |")
    lines += ['', 'Conclusion: inspect the van-fold bus/truck source-count and '
              '50%-recall-prefix deltas when assessing their AP drops; the '
              'report records whether the drop is accompanied by cross-class '
              'localization FP, pure-background FP, or target-duplicate ranking '
              'counts, but it does not claim that any source caused the drop.', '']
    return '\n'.join(lines)


def run_all(manifest_paths=None):
    paths = _default_runs() if manifest_paths is None else manifest_paths
    runs = {}
    for name, manifest_path in paths.items():
        fold, _arm = _fold_arm_label(name)
        runs[name] = diagnose_manifest(manifest_path, fold)
    validation_rows = [check for run in runs.values()
                       for check in run['heldout_validation'].values()]
    return runs, dict(pairs=len(validation_rows),
                      all_match=all(check['match'] for check in validation_rows),
                      max_abs_diff=max(check['max_abs_diff'] for check in validation_rows),
                      count_pairs=len(validation_rows) * 2,
                      all_count_match=all(check['count_match']
                                          for check in validation_rows),
                      max_count_abs_diff=max(
                          max(check['count_abs_diff'].values())
                          for check in validation_rows))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-prefix', type=Path, default=DEFAULT_OUTPUT_PREFIX)
    args = parser.parse_args(argv)
    runs, validation = run_all()
    data_roots = sorted({run['dataset_root'] for run in runs.values()})
    now = datetime.now().astimezone().isoformat(timespec='seconds')
    payload = dict(
        date=now,
        command=' '.join(sys.argv if argv is None else [sys.argv[0], *argv]),
        dataset_root=(data_roots[0] if len(data_roots) == 1 else data_roots),
        annotation_roots=data_roots,
        split='TRAIN whole-image leave-group-out held sets; source-audited OOD450 data',
        thresholds=[float(value) for value in THRESHOLDS],
        denominator='Per fold/group: subtype GT count; FP source ratios denominator is nonignored FP. '
        'At-recall50 counts use globally score-ranked predictions and first prefix reaching '
        'TP/GT >= 0.50; null means the target recall was not reached.',
        protocol='For each target subtype and each IoU in .50:.05:.95, reproduce '
        'analyze_common_private_subtypes.isolated_fast: stable score order, one best '
        'target index per prediction, other GT overlap at or above threshold ignored '
        'before labeling a nonignored used-target duplicate, AP sampled at 101 recall '
        'points. Nonignored FPs '
        'are partitioned into target_duplicate, other_localization, target_localization, '
        'pure_background, or explicit ambiguous ties.',
        runs=runs,
        validation=validation,
        hash_validation=dict(
            checks=sum(len(run['hash_checks']) for run in runs.values()),
            all_match=all(all(run['hash_checks'].values()) for run in runs.values()),
            prediction_manifest_matches=sum(
                run['hash_checks']['prediction_manifest_sha256_match']
                for run in runs.values()),
            annotation_heldout_matches=sum(
                run['hash_checks']['annotation_heldout_sha256_match']
                for run in runs.values()),
        ),
        no_original_freight_test=True,
        script_sha256=sha256(Path(__file__).resolve()),
    )
    prefix = args.output_prefix.resolve()
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix('.json').write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    prefix.with_suffix('.md').write_text(_md_report(payload) + '\n')
    print(json.dumps(dict(report=str(prefix.with_suffix('.md')),
                          json=str(prefix.with_suffix('.json')),
                          validation=validation), indent=2))
    return payload


if __name__ == '__main__':
    main()

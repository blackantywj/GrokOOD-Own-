"""Describe original COCO false positives; never alter detection ranking."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
import diagnose_prototype_predictions as core


def error_budget(scores, matched, ignored, best_iou, threshold, budget):
    scores, matched, ignored, best_iou = map(np.asarray, (scores, matched, ignored, best_iou))
    if not (scores.shape == matched.shape == ignored.shape == best_iou.shape):
        raise ValueError('Aligned prediction vectors required')
    if not np.isfinite(scores).all() or not np.isfinite(best_iou).all():
        raise ValueError('Finite predictions required')
    if threshold not in (.5, .75) or budget < 0:
        raise ValueError('Original evaluation thresholds and nonnegative budget required')
    eligible = np.flatnonzero(~ignored.astype(bool))
    order = eligible[np.argsort(-scores[eligible], kind='stable')[:budget]]
    positive = matched[order].astype(bool)
    overlap = best_iou[order]
    result = dict(predictions=len(order), tp=int(positive.sum()),
        fp_adequate_overlap=int((~positive & (overlap >= threshold)).sum()),
        fp_localization_50_to_threshold=int((~positive & (overlap >= .5) & (overlap < threshold)).sum()),
        fp_overlap_below_50=int((~positive & (overlap < .5)).sum()))
    assert sum(result[k] for k in result if k != 'predictions') == len(order)
    return result


def capture(evaluator):
    p = evaluator.params
    rows = [r for r in evaluator.evalImgs
            if r is not None and list(r['aRng']) == list(p.areaRng[0])]
    scores, best, matches, ignores = [], [], [], []
    count = 0
    for row in rows:
        key = row['image_id'], row['category_id']
        dt = sorted(evaluator._dts[key], key=lambda a: -a['score'])[:p.maxDets[-1]]
        assert [a['id'] for a in dt] == row['dtIds']
        gt = evaluator._gts[key]
        keep = [i for i,a in enumerate(gt) if not (a.get('ignore', 0) or a.get('iscrowd', 0))]
        matrix = np.asarray(evaluator.ious[key])
        values = matrix[:,keep].max(1) if keep and matrix.size else np.zeros(len(dt))
        assert len(values) == len(row['dtScores'])
        scores.extend(row['dtScores'])
        best.extend(values)
        matches.append(row['dtMatches'] > 0)
        ignores.append(row['dtIgnore'])
        count += int(np.count_nonzero(~np.asarray(row['gtIgnore']).astype(bool)))
    matched, ignored = np.concatenate(matches, 1), np.concatenate(ignores, 1)
    result = {}
    for threshold in (.5, .75):
        index = int(np.flatnonzero(np.isclose(p.iouThrs, threshold))[0])
        result[str(threshold)] = {
            name:error_budget(scores, matched[index], ignored[index], best, threshold, budget)
            for name,budget in [('top_10pct_gt_count', max(1, count//10)), ('top_gt_count', count)]}
    return dict(gt=count, image_count=len(rows), budgets=result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--control-manifest', required=True)
    parser.add_argument('--method-manifest', required=True)
    parser.add_argument('--method-label', required=True)
    args = parser.parse_args()
    if args.method_label == 'control':
        raise ValueError('Distinct comparison labels required')
    captured = []
    original = core.COCOeval
    class ObservedEvaluator(original):
        def accumulate(self, *a, **kw):
            value = super().accumulate(*a, **kw)
            captured.append(capture(self))
            return value
    core.COCOeval = ObservedEvaluator
    try:
        control = core.evaluate_export(args.control_manifest)
        method = core.evaluate_export(args.method_manifest)
    finally:
        core.COCOeval = original
    assert len(captured) == 2 and control['annotation'] == method['annotation']
    now = datetime.now().astimezone()
    base = Path(__file__).resolve().parents[1]/('dataset_stats/atr_umod_ranked_error_types_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat = ('FP with adequate overlap suggests duplication/greedy assignment, not necessarily background. '
        'IoU .5 to .75 isolates localization shortfall at .75. IoU below .5 does NOT distinguish background '
        'from severe mislocalization. Diagnostic budgets do not change original predictions or evaluation.')
    payload = dict(date=now.isoformat(),command=' '.join(sys.argv),
        dataset=str(Path(control['annotation']).parent),annotation=control['annotation'],
        annotation_sha256=core.sha256(control['annotation']),
        split='Original freight-known test, one vehicle class, car/SUV merged only for subgroup analysis',
        control_manifest=control['manifest'],method_manifest=method['manifest'],
        summaries=dict(zip(('control',args.method_label),captured)),caveat=caveat)
    with base.with_suffix('.json').open('x') as stream:
        json.dump(payload,stream,indent=2)
    lines = ['# Ranked error types','', 'Date: '+payload['date'], 'Dataset: '+payload['dataset'],
        'Annotation: '+payload['annotation'], 'Split: '+payload['split'], 'Command: '+payload['command'],'',
        '| Method | IoU | Budget | Predictions | TP | FP adequate overlap | FP IoU .5 to threshold | FP IoU below .5 |',
        '|---|---:|---|---:|---:|---:|---:|---:|']
    for name,arm in payload['summaries'].items():
        for threshold,budgets in arm['budgets'].items():
            for budget,r in budgets.items():
                lines.append(f'| {name} | {threshold} | {budget} | {r["predictions"]} | {r["tp"]} | {r["fp_adequate_overlap"]} | {r["fp_localization_50_to_threshold"]} | {r["fp_overlap_below_50"]} |')
    lines += ['',caveat,'Counts refer to detections under each budget; categories are mutually exclusive.']
    with base.with_suffix('.md').open('x') as stream:
        stream.write(chr(10).join(lines)+chr(10))
    print(json.dumps(dict(report=str(base.with_suffix('.md')), summaries=payload['summaries']),indent=2))


if __name__ == '__main__':
    main()

"""Measure global precision and ranked TP/FP without changing predictions."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
import diagnose_prototype_predictions as core


def ranked_budget(scores, matched, ignored, budget):
    scores, matched, ignored = np.asarray(scores), np.asarray(matched), np.asarray(ignored)
    if not (scores.shape == matched.shape == ignored.shape) or not np.isfinite(scores).all():
        raise ValueError('Finite aligned score and match vectors required')
    eligible = np.flatnonzero(~ignored.astype(bool))
    selected = eligible[np.argsort(-scores[eligible], kind='stable')[:budget]]
    tp = int(np.count_nonzero(matched[selected]))
    fp = int(len(selected)-tp)
    return dict(predictions=len(selected), tp=tp, fp=fp,
                precision=tp/len(selected) if len(selected) else None)


def capture(evaluator):
    params = evaluator.params
    records = [row for row in evaluator.evalImgs
               if row is not None and list(row['aRng']) == list(params.areaRng[0])]
    n_gt = sum(int(np.count_nonzero(~np.asarray(row['gtIgnore']).astype(bool))) for row in records)
    scores = np.concatenate([row['dtScores'] for row in records])
    precision = evaluator.eval['precision'][:, :, 0, 0, -1]
    result = {}
    for iou in (.5, .75):
        t = int(np.flatnonzero(np.isclose(params.iouThrs, iou))[0])
        matched = np.concatenate([row['dtMatches'][t] > 0 for row in records])
        ignored = np.concatenate([row['dtIgnore'][t] for row in records])
        curve = precision[t]
        p = {str(r): float(curve[int(np.flatnonzero(np.isclose(params.recThrs, r))[0])])
             for r in (.1, .3, .5)}
        result[str(iou)] = dict(gt=n_gt, total_predictions=len(scores),
            ap=float(curve[curve > -1].mean()),
            max_recall=float(evaluator.eval['recall'][t, 0, 0, -1]),
            interpolated_precision=p, top_gt_count_budget=ranked_budget(scores, matched, ignored, n_gt))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--control-manifest', required=True)
    parser.add_argument('--method-manifest', required=True)
    parser.add_argument('--method-label', required=True)
    args = parser.parse_args()
    captured = []
    original = core.COCOeval
    class ObservedEvaluator(original):
        def accumulate(self, *a, **kw):
            result = super().accumulate(*a, **kw)
            captured.append(capture(self))
            return result
    core.COCOeval = ObservedEvaluator
    try:
        control = core.evaluate_export(args.control_manifest)
        method = core.evaluate_export(args.method_manifest)
    finally:
        core.COCOeval = original
    assert len(captured) == 2 and control['annotation'] == method['annotation']
    result = dict(zip(('control', args.method_label), captured))
    now = datetime.now().astimezone()
    base = Path(__file__).resolve().parents[1]/('dataset_stats/atr_umod_global_score_order_'+now.strftime('%Y%m%d_%H%M%S'))
    payload = dict(date=now.isoformat(), command=' '.join(sys.argv),
        dataset=str(Path(control['annotation']).parent), annotation=control['annotation'],
        annotation_sha256=core.sha256(control['annotation']), split='original freight-known test, single vehicle class',
        images=control['images'], control_manifest=control['manifest'], method_manifest=method['manifest'],
        summaries=result, caveat='Original COCO matching and stable score ranking; diagnostic budgets never change predictions. Not causal attribution.')
    with base.with_suffix('.json').open('x') as stream:
        json.dump(payload, stream, indent=2)
    lines = ['# Global score ranking diagnostic', '', 'Date: '+payload['date'], 'Dataset: '+payload['dataset'],
        'Annotation: '+payload['annotation'], 'Split: '+payload['split'], 'Command: '+payload['command'], '',
        '| Method | IoU | AP | Max recall | P at R=.1 | P at R=.3 | P at R=.5 | TP in top GT-count | FP in top GT-count |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, thresholds in result.items():
        for threshold, s in thresholds.items():
            p, b = s['interpolated_precision'], s['top_gt_count_budget']
            lines.append(f'| {name} | {threshold} | {s["ap"]:.6f} | {s["max_recall"]:.6f} | {p["0.1"]:.6f} | {p["0.3"]:.6f} | {p["0.5"]:.6f} | {b["tp"]} | {b["fp"]} |')
    lines += ['', 'Top-GT-count budget equals the unchanged 14,552 GT, not a tuned score threshold.', payload['caveat']]
    with base.with_suffix('.md').open('x') as stream:
        stream.write(chr(10).join(lines)+chr(10))
    print(json.dumps(dict(report=str(base.with_suffix('.md')), summaries=result), indent=2))


if __name__ == '__main__':
    main()

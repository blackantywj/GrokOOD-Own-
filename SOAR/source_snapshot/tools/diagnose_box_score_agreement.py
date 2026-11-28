"""Read-only score/localization agreement within each GT object's candidates.

This is an observational diagnostic, not a test-time oracle, rescorer, or
metric replacement. Do not sort raw proposal rows before matching decoded
rows. Each candidate belongs to its nearest decoded GT, preventing another
subtype's overlapping box from contributing to two groups.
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


def mean_ranks(values):
    values = np.asarray(values)
    order = np.argsort(values, kind='stable')
    sorted_values = values[order]
    ranks = np.empty(len(values), dtype=float)
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_values) != 0)+1]
    stops = np.r_[starts[1:], len(values)]
    for a, b in zip(starts, stops):
        ranks[order[a:b]] = (a+b-1)/2.
    return ranks


def rank_correlation(a, b):
    if len(a) != len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Corresponding finite values required')
    if len(a) < 2:
        return None
    x, y = mean_ranks(a), mean_ranks(b)
    x, y = x-x.mean(), y-y.mean()
    denominator = np.linalg.norm(x)*np.linalg.norm(y)
    return float(x@y/denominator) if denominator > 0 else None


def proposal_rows(record):
    if record.get('flip', False):
        raise ValueError('Unexpected flipped image')
    values = np.asarray(record['proposals'], dtype=float)
    scale = np.asarray(record['scale_factor'], dtype=float)
    if scale.size == 1:
        scale = np.repeat(scale, 4)
    if values.ndim != 2 or values.shape[1] != 5 or scale.shape != (4,):
        raise ValueError('Unexpected proposal metadata')
    if not np.isfinite(values).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Invalid proposal or scale')
    return values[:, :4]/scale[None, :]


def object_agreement(gt, raw, decoded, scores, threshold):
    scores = np.asarray(scores)
    if len(raw) != len(decoded) or len(decoded) != len(scores):
        raise ValueError('Proposal/decoded/score rows must correspond')
    if not np.isfinite(scores).all():
        raise ValueError('Finite scores required')
    if len(gt) == 0 or len(decoded) == 0:
        return []
    original_iou, refined_iou = pairwise_iou(gt, raw), pairwise_iou(gt, decoded)
    assignment = refined_iou.argmax(0)
    output = []
    for j in range(len(gt)):
        selected = np.flatnonzero((assignment == j) & (refined_iou[j] >= .5) & (scores > threshold))
        if not len(selected):
            continue
        quality = refined_iou[j, selected]
        probabilities = scores[selected]
        top_score_iou = float(quality[probabilities.argmax()])
        output.append(dict(gt_index=j, count=len(selected),
            input_score_rho=rank_correlation(original_iou[j, selected], probabilities),
            decoded_score_rho=rank_correlation(quality, probabilities),
            top_score_iou=top_score_iou, best_iou=float(quality.max()),
            localization_gap=float(quality.max())-top_score_iou))
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    args = parser.parse_args()
    path = Path(args.manifest).resolve()
    meta = json.loads(path.read_text())
    assert meta['observer_only'] and meta['retained_boxes_exactly_match_original_predictions']
    proposals = json.loads(Path(meta['proposal_manifest']).read_text())
    predictions = json.loads(Path(meta['prediction_manifest']).read_text())
    assert proposals['annotation'] == predictions['annotation'] == meta['annotation']
    assert sha256(meta['stages']) == meta['sha256']
    assert sha256(proposals['proposals']) == proposals['sha256']
    with Path(meta['stages']).open('rb') as stream:
        stages = pickle.load(stream)
    with Path(proposals['proposals']).open('rb') as stream:
        raw = pickle.load(stream)
    annotation = json.loads(Path(meta['annotation']).read_text())
    by_image = defaultdict(list)
    for ann in annotation['annotations']:
        if not (ann.get('ignore', 0) or ann.get('iscrowd', 0)):
            by_image[ann['image_id']].append(ann)
    assert len(stages) == len(raw) == len(predictions['image_ids']) == meta['images']
    records = []
    for image_id, original, stage in zip(predictions['image_ids'], raw, stages):
        anns = by_image[image_id]
        gt = np.asarray([a['bbox'] for a in anns], dtype=float).reshape(-1, 4)
        gt[:, 2:] += gt[:, :2]
        for row in object_agreement(gt, proposal_rows(original), stage['boxes'],
                                    stage['scores'][:, 0], stage['score_thr']):
            ann = anns[row.pop('gt_index')]
            records.append(dict(row, gt_id=ann['id'], image_id=image_id, group=group_name(ann)))
    summary = {}
    for group in ('car', 'van', 'truck', 'bus', 'freight_car', 'all_vehicle'):
        rows = [r for r in records if group == 'all_vehicle' or r['group'] == group]
        paired = [r for r in rows if r['input_score_rho'] is not None and r['decoded_score_rho'] is not None]
        mean = lambda vals: float(np.mean(vals)) if vals else None
        summary[group] = dict(covered_gt=len(rows), images=len({r['image_id'] for r in rows}),
            correlation_eligible_gt=len(paired),
            mean_input_score_rho=mean([r['input_score_rho'] for r in paired]),
            mean_decoded_score_rho=mean([r['decoded_score_rho'] for r in paired]),
            decoded_negative_rho_fraction=mean([r['decoded_score_rho'] < 0 for r in paired]),
            mean_localization_gap=mean([r['localization_gap'] for r in rows]),
            high_iou_available_but_top_score_below075=sum(r['best_iou'] >= .75 and r['top_score_iou'] < .75 for r in rows))
    now = datetime.now().astimezone()
    base = Path(__file__).resolve().parents[1]/('dataset_stats/atr_umod_box_score_agreement_'+now.strftime('%Y%m%d_%H%M%S'))
    payload = dict(date=now.isoformat(), command=' '.join(sys.argv), manifest=str(path),
        dataset=str(Path(meta['annotation']).parent), annotation=meta['annotation'],
        annotation_sha256=sha256(meta['annotation']), split='original freight-known test; car includes SUV',
        images=meta['images'], gt=sum(map(len, by_image.values())), summaries=summary, records=records,
        caveat='Conditional on decoded IoU >= .5 and original score threshold; observational, not causal or AP. No GT changes model predictions.')
    with base.with_suffix('.json').open('x') as stream:
        json.dump(payload, stream, indent=2)
    lines = ['# Within-object score/localization agreement', '', 'Date: '+payload['date'],
        'Dataset: '+payload['dataset'], 'Annotation: '+payload['annotation'], 'Split: '+payload['split'],
        'Command: '+payload['command'], '',
        '| Group | Covered GT | Images | Correlation eligible GT | Input rho | Decoded rho | Negative decoded rho fraction | Mean localization gap | Best >= .75 but top-score < .75 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for group, s in summary.items():
        lines.append('| '+group+' | '+' | '.join(str(v) for v in s.values())+' |')
    lines += ['', payload['caveat'], 'All means weight GT equally, not number of proposals. Image counts overlap.']
    with base.with_suffix('.md').open('x') as stream:
        stream.write(chr(10).join(lines)+chr(10))
    print(json.dumps(dict(report=str(base.with_suffix('.md')), summaries=summary), indent=2))


if __name__ == '__main__':
    main()

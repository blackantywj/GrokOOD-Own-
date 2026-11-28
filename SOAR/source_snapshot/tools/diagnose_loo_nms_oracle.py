"""Source-only true-detector LOO oracle replay, not a deployable detector.

GT from the held TRAIN images defines diagnostic scores. No freight TEST is
opened, no fit or training runs, no candidate coordinates change. IoU scores
are oracle references, NOT proven globally optimal AP/NMS upper bounds.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from analyze_common_private_subtypes import isolated_fast
from diagnose_prototype_predictions import group_name, sha256
from diagnose_prototype_proposals import pairwise_iou

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('original', 'cpu_original', 'postnms_quality', 'prenms_rank_only',
        'prenms_quality_eligible', 'prenms_quality_all')
PRENMS_ARMS = ('prenms_rank_only', 'prenms_quality_eligible', 'prenms_quality_all')
FOLDS = ('van', 'truck', 'bus')


def nms(boxes, scores, stage):
    import torch
    from mmdet.core import multiclass_nms
    b = torch.from_numpy(np.asarray(boxes, dtype=np.float32).copy())
    p = np.zeros((len(b), 2), dtype=np.float32); p[:, 0] = scores
    out, labels = multiclass_nms(b, torch.from_numpy(p), float(stage['score_thr']),
                                stage['nms_config'], int(stage['max_num']))
    if (labels != 0).any():
        raise ValueError('Non-vehicle NMS output')
    return out.numpy()


def oracle_scores(quality, scores, threshold, kind):
    q = np.asarray(quality, dtype=np.float32)
    p = np.asarray(scores, dtype=np.float32)
    if q.shape != p.shape or not np.isfinite(q).all() or not np.isfinite(p).all():
        raise ValueError('Finite aligned quality/scores required')
    if ((q < 0) | (q > 1)).any():
        raise ValueError('IoU outside [0,1]')
    eligible = p > threshold
    if kind == 'prenms_rank_only':
        # Preserve EXACT per-image score multiset and eligibility, reassign
        # scores to boxes in descending IoU order. Does not calibrate images.
        result = p.copy(); ix = np.flatnonzero(eligible)
        order = np.lexsort((ix, -p[ix], -q[ix]))
        result[ix[order]] = np.sort(p[ix])[::-1]
        return result
    if kind not in ('prenms_quality_eligible', 'prenms_quality_all', 'postnms_quality'):
        raise ValueError(kind)
    # Lift into (score_thr, 1] so oracle quality ZERO is still eligible.
    # Retains background population; no secret perfect-background filtering.
    lo = np.nextafter(np.float32(threshold), np.float32(1.))
    quality_score = lo + (np.float32(1.) - lo) * q
    if kind == 'prenms_quality_eligible':
        return np.where(eligible, quality_score, p).astype(np.float32)
    return quality_score


def best_iou(gt, boxes):
    mat = pairwise_iou(gt, boxes)
    return mat.max(1) if mat.shape[1] else np.zeros(len(gt))


def capacity(gt, boxes, thresholds=(.5, .75)):
    """Maximum cardinality one-to-one matching ignoring scores and NMS."""
    mat = pairwise_iou(gt, boxes)
    result = {}
    for t in thresholds:
        if not len(gt) or not len(boxes):
            result[str(t)] = 0
        else:
            matching = maximum_bipartite_matching(csr_matrix(mat >= t), perm_type='column')
            result[str(t)] = int((matching >= 0).sum())
    return result


def replay_status(cpu, saved):
    """Separate device replay drift from intervention effects."""
    if np.array_equal(cpu, saved):
        return 'exact'
    if cpu.shape == saved.shape:
        cpu_rows = Counter(row.tobytes() for row in cpu)
        saved_rows = Counter(row.tobytes() for row in saved)
        if cpu_rows == saved_rows:
            return 'same_rows_reordered'
        if np.array_equal(cpu[:, 4], saved[:, 4]):
            return 'same_scores_different_rows'
    return 'score_or_count_diverged'


def validate_saved_candidates(boxes, scores, saved):
    """GPU output must still be made entirely from the frozen decoded cache."""
    if saved.ndim != 2 or saved.shape[1] != 5 or not np.isfinite(saved).all():
        raise ValueError('Malformed saved GPU NMS output')
    candidates = np.concatenate((np.asarray(boxes, dtype=np.float32),
                                 np.asarray(scores, dtype=np.float32)[:, None]), axis=1)
    pool = Counter(row.tobytes() for row in candidates)
    retained = Counter(row.tobytes() for row in np.asarray(saved, dtype=np.float32))
    if retained - pool:
        raise ValueError('Saved GPU NMS row not present in cached candidates')
    if len(saved) > 1 and (saved[:-1, 4] < saved[1:, 4]).any():
        raise ValueError('Saved GPU NMS scores are not descending')


def variants(stage, gt):
    boxes = np.asarray(stage['boxes']); p = np.asarray(stage['scores'])[:, 0]
    raw = np.asarray(stage['retained_boxes'])
    if boxes.shape != (len(p), 4) or not np.isfinite(boxes).all():
        raise ValueError('Malformed pre-NMS cache')
    replay = nms(boxes, p, stage)
    validate_saved_candidates(boxes, p, raw)
    # Preserve GPU historical AP; score/NMS interventions use CPU original
    # as the same-device control, so replay drift cannot be credited as gain.
    q = pairwise_iou(gt, boxes).max(0) if len(gt) else np.zeros(len(boxes))
    post_q = pairwise_iou(gt, raw[:, :4]).max(0) if len(gt) else np.zeros(len(raw))
    post = raw.copy()
    post[:, 4] = oracle_scores(post_q, raw[:, 4], stage['score_thr'], 'postnms_quality')
    out = dict(original=raw, cpu_original=replay, postnms_quality=post)
    for kind in PRENMS_ARMS:
        out[kind] = nms(boxes, oracle_scores(q, p, stage['score_thr'], kind), stage)
    return out


def predictions_xywh(rows):
    out = []
    # Original evaluator maxDets=1500; stable tie order, no new score cutoff.
    for b in rows[np.argsort(-rows[:, 4], kind='stable')[:1500]]:
        x1, y1, x2, y2, s = map(float, b)
        out.append(([x1, y1, x2-x1, y2-y1], s))
    return out


def run_one(root, fold, arm, allowed):
    wd = root / f'{fold}_{arm}'
    meta_path = wd / 'validation_stages_export.json'
    meta = json.loads(meta_path.read_text())
    ann_path = Path(meta['annotation'])
    if str(ann_path) != allowed['path'] or sha256(ann_path) != allowed['sha256']:
        raise ValueError('Annotation differs from TRAIN-only fold manifest')
    if not meta['observer_only'] or not meta['retained_boxes_exactly_match_original_predictions']:
        raise ValueError('Unaudited stage cache')
    if sha256(meta['stages']) != meta['sha256']:
        raise ValueError('Changed stage cache')
    predmeta = json.loads(Path(meta['prediction_manifest']).read_text())
    if predmeta['annotation'] != str(ann_path) or sha256(predmeta['predictions']) != predmeta['sha256']:
        raise ValueError('Changed original predictions')
    dataset = json.loads(ann_path.read_text()); ids = predmeta['image_ids']
    if ids != [im['id'] for im in dataset['images']]:
        raise ValueError('Different image order')
    annotations = dataset['annotations']; by_id = defaultdict(list); records = []
    for a in annotations:
        if a.get('ignore', 0) or a.get('iscrowd', 0):
            raise ValueError('Ignored/crowd GT unsupported by this isolated protocol')
        g = group_name(a)
        if g not in ('car', 'van', 'truck', 'bus'):
            raise ValueError('Non-source group forbidden')
        by_id[a['image_id']].append(a)
        records.append(dict(image_id=a['image_id'], bbox=a['bbox'], subtype=g))
    with Path(meta['stages']).open('rb') as stream:
        stages = pickle.load(stream)
    with Path(predmeta['predictions']).open('rb') as stream:
        original_predictions = pickle.load(stream)
    if len(stages) != len(ids) or len(original_predictions) != len(ids):
        raise ValueError('Misaligned stage/prediction counts')
    predictions = {k: {} for k in ARMS}; coverage = defaultdict(lambda: defaultdict(float))
    one_to_one = defaultdict(lambda: defaultdict(int)); gt_total = []; population = {}
    replay_audit = Counter()
    for index, (iid, stage, orig) in enumerate(zip(ids, stages, original_predictions), 1):
        np.testing.assert_array_equal(stage['retained_boxes'], orig[0])
        if any(len(v) for v in orig[1:]):
            raise ValueError('Unexpected non-vehicle output')
        if (stage['retained_labels'] != 0).any():
            raise ValueError('Non-vehicle label')
        anns = by_id[iid]
        gt = np.asarray([a['bbox'] for a in anns], dtype=float).reshape(-1, 4)
        gt[:, 2:] += gt[:, :2]
        groups = np.asarray([group_name(a) for a in anns])
        outputs = variants(stage, gt)
        replay_audit[replay_status(outputs['cpu_original'], outputs['original'])] += 1
        decoded = np.asarray(stage['boxes']); eligible = decoded[stage['scores'][:, 0] > stage['score_thr']]
        cand = dict(decoded_all=decoded, decoded_eligible=eligible)
        cand.update({k: v[:, :4] for k, v in outputs.items()})
        best = {k: best_iou(gt, b) for k, b in cand.items()}
        for k, b in outputs.items():
            predictions[k][iid] = predictions_xywh(b)
        # True capacity within each group; separate maxima not jointly additive.
        for g in sorted(set(groups)):
            mask = groups == g; n = int(mask.sum())
            gt_total.append(dict(image_id=iid, group=g, gt=n))
            for k, b in cand.items():
                dst = coverage[g]; dst[f'{k}_best_iou_sum'] += float(best[k][mask].sum())
                for t in (.5, .75):
                    dst[f'{k}_coverage{t}'] += int((best[k][mask] >= t).sum())
            for k in ('decoded_all', 'decoded_eligible'):
                for t, count in capacity(gt[mask], cand[k]).items():
                    one_to_one[g][f'{k}_capacity{t}'] += count
        for k, b in cand.items():
            population[k] = population.get(k, 0) + len(b)
        if index % 250 == 0:
            print(json.dumps(dict(run=f'{fold}_{arm}', images=index, total=len(ids))), flush=True)
    metrics = {}
    for kind in ARMS:
        metrics[kind] = {g: isolated_fast(records, predictions[kind], g)
                         for g in sorted(set(r['subtype'] for r in records))}
        print(json.dumps(dict(run=f'{fold}_{arm}', oracle=kind, held_AP=metrics[kind][fold]['map'])), flush=True)
    historical = json.loads((wd / 'heldout_evaluation.json').read_text())
    for g in metrics['original']:
        for k in ('map', 'ap50', 'ap75', 'recall50', 'recall75'):
            if abs(metrics['original'][g][k] - historical['subtype_metrics'][g][k]) > 1e-12:
                raise ValueError(f'Original AP mismatch: {fold}/{arm}/{g}/{k}')
    counts = {g: dict(gt=sum(r['gt'] for r in gt_total if r['group'] == g),
                     images=sum(1 for r in gt_total if r['group'] == g)) for g in metrics['original']}
    geometry = {g: {k: v / counts[g]['gt'] for k, v in values.items()} for g, values in coverage.items()}
    return dict(fold=fold, arm=arm, images=len(ids), gt=len(records), counts=counts,
                annotation=str(ann_path), annotation_sha256=allowed['sha256'], stage_manifest=str(meta_path),
                stages_sha256=meta['sha256'], predictions_sha256=predmeta['sha256'],
                cpu_replay_exact_images=replay_audit['exact'],
                replay_audit=dict(replay_audit), original_metrics_match=True,
                metrics=metrics, geometry=geometry, one_to_one_capacity_counts=dict(one_to_one),
                candidate_population=population,
                observed_score_thresholds=sorted(set(float(s['score_thr']) for s in stages)),
                observed_nms=[dict(t) for t in {tuple(sorted(s['nms_config'].items())) for s in stages}])


def write_report(prefix, payload):
    prefix.with_suffix('.json').write_text(json.dumps(payload, indent=2, allow_nan=False))
    lines = ['# TRAIN-only true-detector LOO NMS oracle', '', payload['date'],
             'Command: '+payload['command'], 'Dataset: '+payload['dataset_root'], '', payload['caveat'], '',
             'D = matched architecture CON/IntraOrth off. S = matched CON=.08 IntraOrth=.10. Both Polyak.', '',
             'Saved GPU original reproduces historical AP. Compare CPU oracle arms against CPU original, '
             'not against saved GPU original. Post-NMS quality uses saved GPU boxes; interpret against '
             'saved GPU original only.', '',
             '| Fold/arm | Saved GPU original | CPU original | Post-NMS IoU score (GPU boxes) | Pre-NMS rank only (CPU) | Pre-NMS IoU eligible (CPU) | Pre-NMS IoU all (CPU) |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, r in payload['runs'].items():
        lines.append('| '+name+' | '+' | '.join(f'{r["metrics"][k][r["fold"]]["map"]:.6f}' for k in ARMS)+' |')
    lines += ['', '## Held-group geometry (coverage can reuse a candidate)', '',
              '| Fold/arm | IoU | All candidates | Original eligible | Saved GPU NMS | CPU original NMS | Rank-only NMS | IoU eligible NMS | IoU all NMS | All one-to-one capacity |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for name, r in payload['runs'].items():
        g = r['fold']; d = r['geometry'][g]
        for t in (.5, .75):
            vals = [d[f'{k}_coverage{t}'] for k in ('decoded_all','decoded_eligible','original','cpu_original',
                    'prenms_rank_only','prenms_quality_eligible','prenms_quality_all')]
            vals.append(r['one_to_one_capacity_counts'][g][f'decoded_all_capacity{t}']/r['counts'][g]['gt'])
            lines.append(f'| {name} | {t} | '+' | '.join(f'{v:.6f}' for v in vals)+' |')
    lines += ['', '## All group APs (known groups retained)', '',
              '| Fold/arm | Group | Held | Saved original | CPU original | Post quality | Pre rank | Pre eligible quality | Pre all quality |',
              '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for name, r in payload['runs'].items():
        for g in r['counts']:
            lines.append(f'| {name} | {g} | {g == r["fold"]} | '+
                         ' | '.join(f'{r["metrics"][k][g]["map"]:.6f}' for k in ARMS)+' |')
    lines += ['', '## Population and provenance', '',
              '| Fold/arm | Group | GT (% split) | Images (% split) |', '|---|---|---:|---:|']
    for name,r in payload['runs'].items():
        for g,c in r['counts'].items():
            lines.append(f'| {name} | {g} | {c["gt"]} ({c["gt"]/r["gt"]:.2%}) | '
                         f'{c["images"]} ({c["images"]/r["images"]:.2%}) |')
        lines += ['', f'{name} annotation: {r["annotation"]}; CPU/GPU replay: {r["replay_audit"]}.', '']
    lines += ['## Interpretation', '',
              'Pre-NMS oracle effects below are measured against CPU original on the same decoded '
              'boxes. The GPU/CPU drift is reported separately; these differences must not be '
              'credited to an intervention.', '',
              '| Fold/arm | GPU−CPU AP | Rank-only−CPU AP | Eligible-IoU−CPU AP | All-IoU−Eligible-IoU AP |',
              '|---|---:|---:|---:|---:|']
    for name, r in payload['runs'].items():
        m = r['metrics']; g = r['fold']
        values = (m['original'][g]['map']-m['cpu_original'][g]['map'],
                  m['prenms_rank_only'][g]['map']-m['cpu_original'][g]['map'],
                  m['prenms_quality_eligible'][g]['map']-m['cpu_original'][g]['map'],
                  m['prenms_quality_all'][g]['map']-m['prenms_quality_eligible'][g]['map'])
        lines.append(f'| {name} | '+' | '.join(f'{v:+.6f}' for v in values)+' |')
    lines += ['', 'Conclusion: all three held groups have sizable GT-assisted ordering headroom '
              'among already eligible decoded candidates, while admitting below-threshold boxes '
              'adds further headroom, especially for truck. This does not establish a learnable '
              'or deployable improvement. The earlier same-GT quality-rank training failed; it '
              'does not implement the cross-GT/background ordering supplied by this oracle. '
              'Any new method must preserve known-group AP (the existing S arm loses known bus '
              'and truck AP in the van-held fold). Freight_car was never included in this '
              'diagnosis or used to choose an intervention.', '']
    prefix.with_suffix('.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--output-prefix', type=Path, required=True)
    args = parser.parse_args(); prefix = args.output_prefix.resolve()
    if prefix.with_suffix('.json').exists() or prefix.with_suffix('.md').exists():
        raise FileExistsError(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    plan_path = ROOT / 'sliprs_configs/ood450_loo_paired_plan_20261009.json'
    plan = json.loads(plan_path.read_text()); root = Path(plan['work_dir'])
    manifest = json.loads(Path(plan['data_manifest']).read_text())
    audit = json.loads((root / 'finalrunner_paired_protocol_audit.json').read_text())
    if audit['status'] != 'completed' or not all(audit['final_hash_checks'].values()):
        raise ValueError('Original LOO protocol audit incomplete')
    payload = dict(date=datetime.now().astimezone().isoformat(), command=' '.join(sys.argv),
        dataset_root='/home/cumt/workspace/SLIP-RS/ATR-UMOD/extracted/train/images/',
        plan=str(plan_path), plan_sha256=sha256(plan_path), status='running', runs={},
        source_hashes={str(p):sha256(p) for p in (Path(__file__),
            ROOT/'tools/analyze_common_private_subtypes.py', ROOT/'mmdet/core/post_processing/bbox_nms.py')},
        caveat=('GT oracle on original TRAIN held images; NOT freight TEST, not deployable, not new '
        'training or demonstrated generalization gain. Four oracle interventions and two '
        'device-specific original controls, fixed before replay. '
        'Original saved GPU NMS must exactly reproduce historical AP; GPU rows must all exist in '
        'cached decoded candidates. CPU replay drift is recorded by exact/reordered/different-row/'
        'score-or-count categories. CPU pre-NMS oracle arms are compared ONLY to CPU original; '
        'post-NMS quality uses saved GPU boxes and is compared ONLY to saved GPU original. '
        'IoU is maximum over ALL vehicle '
        'GT, no held-class preference. Rank-only permutes the original eligible score multiset; '
        'post-quality scores original retained boxes; pre-quality-eligible preserves original eligibility; '
        'pre-quality-all admits all saved decoded boxes. Quality is mapped into (original score_thr,1] '
        'so even IoU-zero background is retained for NMS/AP. Same NMS config/cap, stable original '
        'candidate order. Quality changes ties/scores and can hurt crowded GT; not a globally optimal '
        'AP bound. Isolated AP re-matches .50:.05:.95 with background FP retained, other-vehicle matches '
        'ignored, maxDets1500. Coverage can reuse boxes; max bipartite matching per group gives a genuine '
        'one-to-one geometric capacity at each IoU ignoring NMS/scores, not an AP bound. Group maxima '
        'are separate and not additive. D/S candidates differ: compare paired oracle effects within '
        'each run; do not credit inter-run differences to scoring alone. No threshold fitting or sweep.'))
    for fold in FOLDS:
        allowed = manifest['folds'][fold]['outputs']['heldout_annotation']
        for arm in ('D', 'S'):
            payload['runs'][f'{fold}_{arm}'] = run_one(root, fold, arm, allowed)
            write_report(prefix, payload)
    payload['status'] = 'completed'; write_report(prefix, payload)
    print(json.dumps(dict(report=str(prefix.with_suffix('.md')), status='completed')), flush=True)


if __name__ == '__main__':
    main()

"""One fixed CPU-only bounded-calibration screen; no freight test access.

The detector saw all source groups. Only the calibrator holds out groups or
images, so this is NOT the previous genuinely held-out detector experiment.
Post-NMS rows cannot test pre-NMS proposal recovery. Reject, don't tune, when
held-group improvement or independent known-group preservation fails.
"""
import argparse
from contextlib import redirect_stdout
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from analyze_common_private_subtypes import isolated_fast
from diagnose_prototype_predictions import sha256
from probe_loso_prototype_evidence import balanced_weights
from probe_matched_mixture_objective import fit_offset
from probe_multimodal_private_prototypes import image_group_bank, mixture_evidence, unit

GROUP_NAMES = ('car', 'van', 'truck', 'bus')
DELTA_LIMIT = 0.25
LOW_SCORE_LOGIT = 0.0
MIN_RPN_OBJECTNESS = 0.5


def image_fold(ids):
    return np.array([hashlib.sha256(f'3407:{int(i)}'.encode()).digest()[0] % 2
                     for i in ids], dtype=int)


def group_split(cache, group):
    """Exclude all rows of every image containing the held GT group."""
    ids = np.unique(cache['gt_image_id'])
    query = np.unique(cache['gt_image_id'][cache['gt_group'] == group])
    support = np.setdiff1d(ids, query)
    if not len(query) or not len(support):
        raise ValueError('Nonempty whole-image support and query required')
    return support, query


def validate_cache(cache):
    ids = cache['image_id']; n = len(ids)
    for key in ('private_raw', 'common_raw', 'logits', 'score', 'rpn_objectness',
                'boxes', 'status', 'matched_group'):
        if len(cache[key]) != n or not np.isfinite(cache[key]).all():
            raise ValueError('Invalid detection array: ' + key)
    if not set(np.unique(cache['gt_group'])) <= set(range(4)):
        raise ValueError('Only merged source groups car/van/truck/bus allowed')
    if not np.isin(ids, cache['gt_image_id']).all():
        raise ValueError('Detection image absent from GT cache')
    if not (len(cache['gt_image_id']) == len(cache['gt_group']) == len(cache['gt_boxes'])):
        raise ValueError('Misaligned GT arrays')
    for key in ('score', 'rpn_objectness'):
        if ((cache[key] < 0) | (cache[key] > 1)).any():
            raise ValueError('Probability out of range: ' + key)
    for key in ('boxes', 'gt_boxes'):
        b = cache[key]
        if b.shape[1:] != (4,) or not np.isfinite(b).all() or (b[:, 2:] <= b[:, :2]).any():
            raise ValueError('Invalid XYXY boxes: ' + key)


def bounded_scores(original_scores, logits, fitted_logits, evidence, objectness):
    """Inference uses no GT. Protected rows retain original scores bit-exactly.

    The mean private foreground/error prototype margin is not called an IntraOrth
    score. The main vehicle logit already uses the common encoder, so a second
    common-text gate would be redundant and disabled all low-score rows in the
    fixed cache. The cap at zero logit prevents low-score rows overtaking
    protected scores >= .5.
    """
    arrays = [np.asarray(a, dtype=float) for a in
              (original_scores, logits, fitted_logits, objectness)]
    p, z, fit, rpn = arrays
    if any(a.shape != z.shape for a in arrays) or evidence.shape != (len(z), 2):
        raise ValueError('Aligned one-dimensional inputs and Nx2 evidence required')
    if not all(np.isfinite(a).all() for a in arrays + [evidence]):
        raise ValueError('Nonfinite calibration input')
    gate = ((z < LOW_SCORE_LOGIT) & (p < .5) &
            (evidence[:, 0] > 0) & (rpn > MIN_RPN_OBJECTNESS))
    dz = np.zeros(len(z))
    dz[gate] = np.minimum(z[gate] + np.clip(fit[gate] - z[gate],
                                          -DELTA_LIMIT, DELTA_LIMIT), 0) - z[gate]
    result = np.array(original_scores, copy=True)
    # Do NOT replace ungated values with sigmoid(logit): AMP rounding is part
    # of the original prediction and would otherwise be a hidden intervention.
    changed = gate & (dz != 0)
    result[changed] = expit(z[changed] + dz[changed])
    return result, dict(gated=int(gate.sum()), changed=int(changed.sum()),
                       promoted=int((dz > 0).sum()), demoted=int((dz < 0).sum()),
                       low_score=int(((z < 0) & (p < .5)).sum()),
                       positive_prototype_margin=int((evidence[:, 0] > 0).sum()),
                       high_rpn=int((rpn > MIN_RPN_OBJECTNESS).sum()),
                       bounded_delta_mean_abs=float(np.abs(dz).mean()) if len(dz) else 0.,
                       bounded_delta_max_abs=float(np.abs(dz).max()) if len(dz) else 0.)


def fit_and_score(cache, support_ids, query_ids):
    support_ids = np.asarray(support_ids); query_ids = np.asarray(query_ids)
    if np.intersect1d(support_ids, query_ids).size:
        raise ValueError('Support and query images must be disjoint')
    ids = cache['image_id']; status = cache['status'][:, 0]
    support = np.isin(ids, support_ids); query = np.isin(ids, query_ids)
    pos = support & (status == 0); neg = support & np.isin(status, (1, 2))
    if not pos.any() or not neg.any() or not query.any():
        raise ValueError('Missing positive, negative, or query rows')
    raw = np.asarray(cache['private_raw'], dtype=float)
    task = np.asarray(cache['task_basis'], dtype=float)
    x = unit(raw - (raw @ task) @ task.T)
    groups = cache['matched_group'][:, 0]
    fg = image_group_bank(x[pos], ids[pos], groups[pos])
    bg = image_group_bank(x[neg], ids[neg])
    if (np.intersect1d(query_ids, fg['images']).size or
            np.intersect1d(query_ids, bg['images']).size):
        raise AssertionError('Query image entered bank')
    evidence, _ = mixture_evidence(x, ids, fg, bg, float(cache['logit_scale']))
    wp, wn = balanced_weights(groups[pos], ids[pos], ids[neg])
    ix = np.r_[np.flatnonzero(pos), np.flatnonzero(neg)]
    fitted, fit = fit_offset(evidence[ix], cache['logits'][ix, 0],
                            (status[ix] == 0).astype(float), np.r_[wp, wn],
                            evidence[query], cache['logits'][query, 0])
    scores, diag = bounded_scores(cache['score'][query], cache['logits'][query, 0],
                                 fitted, evidence[query],
                                 cache['rpn_objectness'][query])
    # Diagnostic only, AFTER inference scores: GT never enters scoring.
    old = cache['score'][query]; st = status[query]
    diag['changed_status50'] = {str(k): int(((scores != old) & (st == k)).sum()) for k in range(4)}
    report = dict(fit=fit, diagnostic=diag, support_images=len(support_ids),
                  query_images=len(query_ids), support_positive=int(pos.sum()),
                  support_negative=int(neg.sum()), query_detections=int(query.sum()),
                  support_groups=np.unique(groups[pos]).tolist(),
                  support_image_ids=support_ids.tolist(), query_image_ids=query_ids.tolist(),
                  own_image_excluded_from_prototypes=True)
    return scores, report


def evaluate(cache, image_ids, scores):
    """Re-match all IoUs. Other vehicles ignored in isolated subtype AP."""
    det = np.isin(cache['image_id'], image_ids)
    gt = np.isin(cache['gt_image_id'], image_ids)
    if len(scores) != int(det.sum()) or not np.isfinite(scores).all():
        raise ValueError('Invalid query scores')
    records = []; annotations = []; results = []
    predictions = {int(i): [] for i in image_ids}
    for aid, (iid, g, box) in enumerate(zip(cache['gt_image_id'][gt], cache['gt_group'][gt],
                                           cache['gt_boxes'][gt]), 1):
        x1, y1, x2, y2 = map(float, box); b = [x1, y1, x2-x1, y2-y1]
        records.append(dict(image_id=int(iid), bbox=b, subtype=GROUP_NAMES[int(g)]))
        annotations.append(dict(id=aid, image_id=int(iid), category_id=1, bbox=b,
                                area=b[2]*b[3], iscrowd=0))
    for iid, box, score in zip(cache['image_id'][det], cache['boxes'][det], scores):
        x1, y1, x2, y2 = map(float, box); b = [x1, y1, x2-x1, y2-y1]
        predictions[int(iid)].append((b, float(score)))
        results.append(dict(image_id=int(iid), category_id=1, bbox=b, score=float(score)))
    # Keep the established per-image evaluation cap and stable tie ordering.
    for iid in predictions:
        predictions[iid] = sorted(predictions[iid], key=lambda d: -d[1])[:1500]
    present = sorted({r['subtype'] for r in records})
    isolated = {g: isolated_fast(records, predictions, g) for g in present}
    with redirect_stdout(io.StringIO()):
        coco = COCO(); coco.dataset = dict(images=[dict(id=int(i)) for i in image_ids],
                         annotations=annotations, categories=[dict(id=1, name='vehicle')])
        coco.createIndex()
        if results:
            ev = COCOeval(coco, coco.loadRes(results), 'bbox')
            ev.params.maxDets = [100, 300, 1500]; ev.params.imgIds = list(map(int, image_ids))
            ev.evaluate(); ev.accumulate()
            p = ev.eval['precision'][:, :, 0, 0, -1]
            mean = lambda a: float(a[a > -1].mean()) if (a > -1).any() else 0.
            vehicle = dict(map=mean(p), ap50=mean(p[0]), ap75=mean(p[5]))
        else:
            vehicle = dict(map=0., ap50=0., ap75=0.)
    return dict(vehicle=vehicle, groups=isolated)


def compare(cache, query_ids, corrected):
    original = cache['score'][np.isin(cache['image_id'], query_ids)]
    before = evaluate(cache, query_ids, original); after = evaluate(cache, query_ids, corrected)
    return dict(before=before, after=after,
                delta={g: after['groups'][g]['map'] - b['map'] for g, b in before['groups'].items()},
                vehicle_delta=after['vehicle']['map'] - before['vehicle']['map'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-prefix', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    work = root / 'work_dirs/sliprs_l_vehicle_freight_boundaryprobe_polyak_e1_20261009'
    source_path = Path(json.loads((work / 'detector_error_report.json').read_text())['json'])
    source = json.loads(source_path.read_text())
    if source['split'] != 'train only':
        raise ValueError('Refuse non-TRAIN source')
    path = Path(source['feature_cache'])
    if sha256(path) != source['feature_cache_sha256']:
        raise ValueError('Changed source cache')
    cache = dict(np.load(path, allow_pickle=False)); validate_cache(cache)
    prefix = args.output_prefix.resolve(); prefix.parent.mkdir(parents=True, exist_ok=True)
    if any(prefix.with_suffix(s).exists() for s in ('.json', '.md')):
        raise FileExistsError('Do not overwrite completed experiment')
    rows = []
    for group, name in enumerate(GROUP_NAMES):
        support, query = group_split(cache, group)
        corrected, fit = fit_and_score(cache, support, query)
        comparison = compare(cache, query, corrected)
        rows.append(dict(group=name, **comparison, fit=fit))
        print(json.dumps(dict(held=name, deltas=comparison['delta'], diagnostic=fit['diagnostic'])), flush=True)
    # Two fixed complementary image folds provide a separate all-known test.
    all_ids = np.unique(cache['gt_image_id']); folds = image_fold(all_ids)
    known = []; crossfit = cache['score'].copy()
    for k in (0, 1):
        support, query = all_ids[folds != k], all_ids[folds == k]
        corrected, fit = fit_and_score(cache, support, query)
        comparison = compare(cache, query, corrected)
        known.append(dict(fold=k, **comparison, fit=fit))
        crossfit[np.isin(cache['image_id'], query)] = corrected
        print(json.dumps(dict(known_fold=k, deltas=comparison['delta'])), flush=True)
    pooled = compare(cache, all_ids, crossfit)
    held_delta = [r['delta'][r['group']] for r in rows]
    known_deltas = [d for r in known for d in r['delta'].values()]
    cooccurring = [d for r in rows for g, d in r['delta'].items() if g != r['group']]
    passes = (float(np.mean(held_delta)) > 0 and min(held_delta) >= 0 and
              min(known_deltas) >= 0 and min(cooccurring) >= 0 and
              min(pooled['delta'].values()) >= 0)
    counts = {name: dict(gt=int((cache['gt_group'] == g).sum()),
              images=len(np.unique(cache['gt_image_id'][cache['gt_group'] == g])))
              for g, name in enumerate(GROUP_NAMES)}
    # Explain why v1's gate was empty, without refitting or changing v2 scores.
    text = unit(cache['texts'])[0]
    u = np.asarray(cache['task_basis'], dtype=float)
    common = unit(cache['common_raw']) @ text
    low = cache['logits'][:, 0] < 0
    gate_audit = dict(vehicle_text_outside_task_span=float(np.linalg.norm(text - u @ (u.T @ text))),
        low_score_rows=int(low.sum()), low_score_positive_common=int((low & (common > 0)).sum()),
        common_factual_sign_agreement=float(np.mean((common > 0) == (cache['logits'][:, 0] > 0))),
        max_common_cosine_among_low=float(common[low].max()) if low.any() else None)
    now = datetime.now().astimezone()
    payload = dict(date=now.isoformat(), command=' '.join(sys.argv), dataset_root=source['dataset_root'],
        annotation=source['annotation'], split='512 selected TRAIN images; post-NMS detections',
        images=len(all_ids), gt=len(cache['gt_group']), detections=len(cache['image_id']), counts=counts,
        cache=str(path), cache_sha256=sha256(path), source_report=str(source_path),
        constants=dict(delta_limit=DELTA_LIMIT, low_score_logit=LOW_SCORE_LOGIT,
                       min_rpn_objectness=MIN_RPN_OBJECTNESS, seed=3407),
        method_version='v2_remove_redundant_common_gate', v1_gate_audit=gate_audit,
        leave_group_out=rows, known_image_folds=known, known_pooled=pooled,
        held_macro_delta=float(np.mean(held_delta)), passes_screen=bool(passes),
        disposition='eligible_for_independent_preNMS_validation' if passes else 'reject_without_tuning',
        freight_opened=False, detector_updated=False, checkpoint_saved=False,
        implementation_hashes={str(p):sha256(p) for p in (Path(__file__),
            root/'tools/probe_matched_mixture_objective.py', root/'tools/probe_multimodal_private_prototypes.py',
            root/'tools/analyze_common_private_subtypes.py', root/'tools/probe_loso_prototype_evidence.py')},
        caveat=('Detector, common/task features saw all TRAIN groups/images: only the calibrator is '
        'group/image-held-out, not detector OOD. No freight or TEST fitting/evaluation. All original '
        'post-NMS candidates retained, no new score cutoff/NMS. Cannot rescue discarded candidates. '
        'One fixed heuristic clipping/gating recipe, not a mathematical guarantee. Gate thresholds '
        'are method hyperparameters fixed before results, not original detector thresholds. '
        'Raw private foreground/error margin is NOT a calibrated OOD probability. The redundant '
        'common-text gate was removed because the main vehicle logit already uses the common encoder '
        'and it had zero eligible low-score rows in the fixed cache. AP re-matched at .50:.05:.95, maxDets1500. Other vehicles '
        'ignored in isolated AP, genuine background retained. Scores protected >=.5 exactly, but '
        'known AP can still fall: reject entire method if any held or known-group AP regresses. '
        'Pooled crossfit uses two fitted calibrators, not a deployable ensemble. Car has little support; '
        'do not compare these TRAIN APs with original TEST .440. No tolerance/weight scan.'))
    prefix.with_suffix('.json').write_text(json.dumps(payload, indent=2, allow_nan=False))
    lines = ['# Bounded score calibration: fixed source-only screen', '',
        'Date: '+payload['date'], 'Command: '+payload['command'], 'Dataset: '+source['dataset_root'],
        'Annotation: '+source['annotation'], 'Cache: '+str(path), 'Split: '+payload['split'], '',
        payload['caveat'], '', f'Pass: {passes}; disposition: {payload["disposition"]}.',
        f'Held macro AP delta: {payload["held_macro_delta"]:+.8f}.', '',
        '| Calibrator-held group | Support/query images | Raw AP | Bounded AP | Delta | Changed/promoted/demoted |',
        '|---|---:|---:|---:|---:|---:|']
    for r in rows:
        name = r['group']; f = r['fit']; d = f['diagnostic']
        lines.append(f'| {name} | {f["support_images"]}/{f["query_images"]} | '
            f'{r["before"]["groups"][name]["map"]:.8f} | {r["after"]["groups"][name]["map"]:.8f} | '
            f'{r["delta"][name]:+.8f} | {d["changed"]}/{d["promoted"]}/{d["demoted"]} |')
    lines += ['', '## Known-group preservation', '',
        '| View | Group | Raw AP | Bounded AP | Delta |', '|---|---|---:|---:|---:|']
    for label, r in [(f'held-{r["group"]}', r) for r in rows] + [
            (f'image-fold-{r["fold"]}', r) for r in known] + [('image-crossfit-pooled', pooled)]:
        for name, d in r['delta'].items():
            lines.append(f'| {label} | {name} | {r["before"]["groups"][name]["map"]:.8f} | '
                f'{r["after"]["groups"][name]["map"]:.8f} | {d:+.8f} |')
    lines += ['', '## TRAIN cache population (car includes SUV)', '',
        '| Group | GT (% all GT) | Images (% all images) |', '|---|---:|---:|']
    for name, c in counts.items():
        lines.append(f'| {name} | {c["gt"]} ({c["gt"]/payload["gt"]:.2%}) | '
                     f'{c["images"]} ({c["images"]/payload["images"]:.2%}) |')
    lines += ['', 'Image-group counts overlap. No freight result is claimed.', '',
              '## Why the v1 common-text gate was redundant', '',
              json.dumps(gate_audit, indent=2), '']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(prefix.with_suffix('.md')), passes_screen=passes,
                          held_macro_delta=payload['held_macro_delta'])), flush=True)


if __name__ == '__main__':
    main()

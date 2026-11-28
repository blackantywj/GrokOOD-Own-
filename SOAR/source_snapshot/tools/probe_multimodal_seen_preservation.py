"""Separate seen-group preservation from LOSO transfer, with fixed image folds.

No hyperparameter/model selection: same previously specified mixture and its
controls, now testing the distinct claim that seen vehicles are preserved.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from diagnose_prototype_predictions import sha256
from probe_loso_prototype_evidence import balanced_weights
from probe_spatial_boundary_evidence import fit_boundary_probe, query_views
from probe_multimodal_private_prototypes import unit, image_group_bank, mixture_evidence
from probe_private_proposal_ranking import summarize, pooled_interval


def image_fold(image_ids):
    """Two fixed complementary image folds; no class labels enter assignment."""
    return np.array([hashlib.sha256(f'3407:{int(i)}'.encode()).digest()[0] % 2
                     for i in image_ids], dtype=int)


def analyze(cache):
    ids = cache['image_id']; fold = image_fold(ids); status = cache['status'][:, 0]
    raw = np.asarray(cache['private_raw'], dtype=float); u = np.asarray(cache['task_basis'], dtype=float)
    x = unit(raw - (raw @ u) @ u.T); logits = np.asarray(cache['logits'], dtype=float)
    scores = dict(actual_logit=logits[:, 0].copy())
    for name in ('refit_logits', 'mean', 'multimodal'):
        scores[name] = np.full(len(x), np.nan)
    fits = []
    for query_fold in (0, 1):
        support = fold != query_fold; query = ~support
        sp = support & (status == 0); sn = support & np.isin(status, [1, 2])
        fg = image_group_bank(x[sp], ids[sp], cache['matched_group'][sp, 0])
        bg = image_group_bank(x[sn], ids[sn])
        assert not (set(ids[query]) & (set(fg['images']) | set(bg['images'])))
        e, _ = mixture_evidence(x, ids, fg, bg, float(cache['logit_scale']))
        wp, wn = balanced_weights(cache['matched_group'][sp, 0], ids[sp], ids[sn])
        ix = np.r_[np.flatnonzero(sp), np.flatnonzero(sn)]
        y = np.r_[np.ones(sp.sum()), np.zeros(sn.sum())]
        fitted = {}
        for name, design in dict(refit_logits=logits, mean=np.c_[logits, e[:, 0]],
                                 multimodal=np.c_[logits, e]).items():
            _, values, fitted[name] = fit_boundary_probe(design[ix], y, np.r_[wp, wn], design[query])
            scores[name][query] = values
        fits.append(dict(query_fold=query_fold, support_images=len(np.unique(ids[support])),
            query_images=len(np.unique(ids[query])), support_positive_detections=int(sp.sum()),
            support_negative_detections=int(sn.sum()), foreground_prototypes=len(fg['images']),
            background_prototypes=len(bg['images']), fits=fitted))
    assert all(np.isfinite(s).all() for s in scores.values())
    rows = []
    for group in range(4):
        _, _, views = query_views(cache, group)
        for name, (p, n) in views.items():
            metrics = {key: summarize(value, p, n, ids) for key, value in scores.items()}
            comparisons = {ref: pooled_interval(scores[ref], scores['multimodal'], p, n, ids)
                           for ref in ('refit_logits', 'actual_logit')}
            per_fold = {}
            for k in (0, 1):
                a, b = p & (fold == k), n & (fold == k)
                per_fold[k] = {key: summarize(value, a, b, ids) for key, value in scores.items()}
            rows.append(dict(group=group, view=name, metrics=metrics, comparisons=comparisons, per_fold=per_fold))
        print(json.dumps(dict(group=group, deltas={r['view']:r['comparisons'] for r in rows if r['group']==group})), flush=True)
    return fits, rows


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('work_dir', type=Path); args = parser.parse_args()
    work = args.work_dir.resolve()
    assert json.loads((work / 'protocol_audit.json').read_text())['status'] == 'completed'
    source_path = Path(json.loads((work / 'detector_error_report.json').read_text())['json'])
    source = json.loads(source_path.read_text()); assert source['split'] == 'train only'
    path = Path(source['feature_cache']); assert sha256(path) == source['feature_cache_sha256']
    cache = dict(np.load(path, allow_pickle=False)); fits, rows = analyze(cache)
    now = datetime.now().astimezone()
    prefix = Path(__file__).resolve().parents[1] / 'dataset_stats' / ('atr_umod_multimodal_seen_' + now.strftime('%Y%m%d_%H%M%S'))
    caveat = ('Additional seen-preservation screen, NOT replacement of negative LOSO findings. '
        'Exactly two image folds from sha256(3407:image_id), no chosen split. Each query row scored '
        'by bank/readout excluding its entire image fold; support bank scores exclude own image too. '
        'Base detector itself saw all TRAIN images/groups: conditional readout generalization only. '
        'Same mixture, temperature, prototypes, logistic objectives and controls as the LOSO screen. '
        'Fold scores are pooled without calibration adjustment; per-fold metrics also recorded. '
        'Bootstrap conditions on fitted banks/readouts, does not estimate support-fitting uncertainty; '
        'cross-fitted rows share fitted models, so intervals are descriptive conditional intervals. '
        'Post-NMS original matches fixed, no test labels, tuning, model update or detector AP claim.')
    payload = dict(date=now.isoformat(), command=' '.join(sys.argv), dataset_root=source['dataset_root'],
        annotation=source['annotation'], split='train only', images=source['images'], gt=source['gt'],
        detections=source['detections'], counts50=source['counts50'], caveat=caveat, fits=fits, results=rows,
        hashes={str(p.resolve()): sha256(p) for p in [path, source_path, Path(__file__),
            Path(__file__).with_name('probe_multimodal_private_prototypes.py'),
            Path(__file__).with_name('probe_spatial_boundary_evidence.py'),
            Path(__file__).with_name('probe_loso_prototype_evidence.py'),
            Path(__file__).with_name('probe_private_proposal_ranking.py')]})
    prefix.with_suffix('.json').write_text(json.dumps(payload, indent=2))
    lines = ['# Multimodal prototype seen-preservation screen', '', 'Date: ' + payload['date'],
        'Dataset: ' + payload['dataset_root'], 'Annotation: ' + payload['annotation'],
        'Command: ' + payload['command'],
        f'Train only: {source["images"]} images, {source["gt"]} GT, {source["detections"]} detections; car includes SUV.',
        caveat, '', '| Group | Stratum | Pos/neg detections | Pos/neg images | Actual AUC | Refit | +Mean | +Multimodal | Delta vs refit [95%CI] |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        m = row['metrics']; a = m['refit_logits']; d = row['comparisons']['refit_logits']
        if d is None: continue
        vals = ' | '.join(f'{m[k]["pooled_auc"]:.6f}' for k in ('actual_logit', 'refit_logits', 'mean', 'multimodal'))
        lines.append(f'| {["car", "van", "truck", "bus"][row["group"]]} | {row["view"]} | '
            f'{a["positives"]}/{a["negatives"]} | {a["positive_images"]}/{a["negative_images"]} | {vals} | '
            f'{d["delta"]:+.6f} [{d["ci95"][0]:+.6f}, {d["ci95"][1]:+.6f}] |')
    lines += ['', '| Original error status | Detections | % detections | Images | % images |', '|---|---:|---:|---:|---:|']
    for name, count in source['counts50'].items():
        lines.append(f'| {name} | {count["detections"]} | {count["detections"]/source["detections"]:.2%} | '
                     f'{count["images"]} | {count["images"]/source["images"]:.2%} |')
    lines += ['', 'Both fixed fold assignments are reported; groups/images overlap. Not a new detector result.', '']
    prefix.with_suffix('.md').write_text('\n'.join(lines)); print(prefix.with_suffix('.md'), flush=True)


if __name__ == '__main__':
    main()

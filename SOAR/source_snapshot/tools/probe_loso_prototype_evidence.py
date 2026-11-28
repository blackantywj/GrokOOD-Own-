"""Train-only, image-disjoint LOSO probes of cached initialization RoI features.

Diagnostic fits only: never loads test annotations, updates a detector, or
exports a basis for training. Every visual basis/standardizer is fitted on
support images, excluding ALL images containing the query group.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from probe_private_background_evidence import image_weights, weighted_auc


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def split_images(groups, positive_ids, negative_ids, query):
    query_ids = np.unique(positive_ids[groups == query])
    support_ids = np.setdiff1d(np.unique(positive_ids), query_ids)
    if not len(query_ids) or not len(support_ids):
        raise ValueError('Both support and query images are required')
    return (np.isin(positive_ids, support_ids), np.isin(negative_ids, support_ids),
            (groups == query) & np.isin(positive_ids, query_ids),
            np.isin(negative_ids, query_ids))


def balanced_weights(groups, positive_ids, negative_ids):
    """FG/BG each half; FG groups then images then instances each get one vote."""
    wp = np.zeros(len(groups), dtype=np.float64)
    unique = np.unique(groups)
    for group in unique:
        mask = groups == group
        w = image_weights(positive_ids[mask])
        wp[mask] = .5 * w / w.sum() / len(unique)
    wn = image_weights(negative_ids)
    wn = .5 * wn / wn.sum()
    return wp, wn


def fit_basis(p, n, groups, pi, ni):
    wp, wn = balanced_weights(groups, pi, ni)
    fg = np.average(p, axis=0, weights=wp)
    bg = np.average(n, axis=0, weights=wn)
    directions = np.stack([fg-bg, fg+bg], axis=1)
    left, singular, _ = np.linalg.svd(directions, full_matrices=False)
    rank = np.linalg.matrix_rank(directions)
    if rank != 2:
        raise ValueError('Degenerate foreground/background prototype span')
    u = left[:, :rank]
    means = np.stack([np.average(p[groups == g], axis=0,
                      weights=image_weights(pi[groups == g])) for g in np.unique(groups)])
    contrast = (means-means.mean(0)).T
    residual = contrast-u@(u.T@contrast)
    left, singular, _ = np.linalg.svd(residual, full_matrices=False)
    # Centered means impose an exact rank <= G-1; tolerate round-off there.
    rank = min(len(means)-1, np.linalg.matrix_rank(residual))
    if rank < 1:
        raise ValueError('At least two distinct support groups required')
    return u, left[:, :rank]


def features(x, u, b):
    common, private = x@u, x-(x@u)@u.T
    group = private@b
    even = np.abs(group)
    interaction = (common[:, :, None]*group[:, None, :]).reshape(len(x), -1)
    energy = np.sum(private*private, axis=1, keepdims=True)
    return dict(common=common, common_even=np.c_[common, even],
                common_even_bilinear=np.c_[common, even, interaction],
                common_private_energy=np.c_[common, energy])


def logistic_objective(theta, x, y, weights):
    logits = x@theta
    loss = np.dot(weights, np.logaddexp(0., logits)-y*logits)
    grad = x.T@(weights*(expit(logits)-y))
    return loss, grad


def interaction_conditioning(p, n, groups, pi, ni, bank):
    """Descriptive candidate32 coordinates, NOT part of held-out fitting."""
    u, b = np.array(bank['task_basis']), np.array(bank['basis'])
    x = np.r_[p, n]
    x = x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
    phi = ((x@u)[:, :, None]*(x@b)[:, None, :]).reshape(len(x), -1)
    wp, wn = balanced_weights(groups, pi, ni)
    w = np.r_[wp, wn]
    gram = phi.T@(w[:, None]*phi)
    eigen, vectors = np.linalg.eigh(gram)
    assert eigen[0] > np.finfo(float).eps*eigen[-1]*len(eigen)
    whiten = (vectors/np.sqrt(eigen))@vectors.T
    identity_error = np.linalg.norm(whiten@gram@whiten-np.eye(len(eigen)))
    return dict(scope='Full-cache descriptive geometry using existing full-training basis; '
                'excluded from every LOSO fit. FP32/AMP runtime prompt differences not modelled.',
                coordinates=phi.shape[1], eigenvalues=eigen.tolist(),
                second_moment_condition=float(eigen[-1]/eigen[0]),
                coordinate_rms=np.sqrt(np.diag(gram)).tolist(),
                inverse_sqrt_max_gain=float(1/np.sqrt(eigen[0])),
                whitened_identity_error=float(identity_error),
                interpretation='Whitening conditions this empirical unweighted-logit Gram matrix, '
                'not necessarily the current BCE Hessian X^T diag(p(1-p)) X. '
                'It changes AdamW optimization and cannot promise better test AP.')


def fit_probe(train, target, weights, query):
    mean = np.average(train, axis=0, weights=weights)
    std = np.sqrt(np.average((train-mean)**2, axis=0, weights=weights))
    std = np.where(std > 1e-12, std, 1.)
    x = np.c_[(train-mean)/std, np.ones(len(train))]
    q = np.c_[(query-mean)/std, np.ones(len(query))]
    # Numerical solver tolerances only; no tuned penalty or regularizer.
    result = minimize(logistic_objective, np.zeros(x.shape[1]),
                      args=(x, target, weights), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=2000, gtol=1e-8, ftol=1e-12))
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError('Diagnostic fit failed: '+str(result.message))
    return x@result.x, q@result.x, dict(converged=True, iterations=int(result.nit),
        weighted_train_bce=float(result.fun), grad_norm=float(np.linalg.norm(result.jac)),
        parameter_norm=float(np.linalg.norm(result.x)), parameters=int(len(result.x)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache-report', default='dataset_stats/atr_umod_private_background_20260927_133631.json')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source_path = (root/args.cache_report).resolve()
    source = json.loads(source_path.read_text())
    cache_path = Path(source['feature_cache'])
    assert sha256(cache_path) == source['feature_cache_sha256']
    assert source['split'] == 'train only' and source['group_map'] == [0, 0, 1, 2, 3]
    ann = Path(source['annotation'])
    assert sha256(ann) == source['hashes'][str(ann)]
    with np.load(cache_path, allow_pickle=False) as cache:
        p, n = cache['positives'].astype(float), cache['negatives'].astype(float)
        groups, pi, ni = cache['groups'], cache['positive_image_ids'], cache['negative_image_ids']
    assert np.isfinite(p).all() and np.isfinite(n).all()
    bank_path = Path(source['bank'])
    assert sha256(bank_path) == source['hashes'][str(bank_path)]
    conditioning = interaction_conditioning(p, n, groups, pi, ni, json.loads(bank_path.read_text()))
    rows = []
    names = {0:'car', 1:'van', 2:'truck', 3:'bus'}
    for group in sorted(names):
        sp, sn, qp, qn = split_images(groups, pi, ni, group)
        assert not set(pi[sp]) & set(pi[qp])
        assert not set(ni[sn]) & set(ni[qn])
        u, b = fit_basis(p[sp], n[sn], groups[sp], pi[sp], ni[sn])
        assert np.linalg.norm(u.T@b) < 1e-7
        wp, wn = balanced_weights(groups[sp], pi[sp], ni[sn])
        pw, nw = image_weights(pi[qp]), image_weights(ni[qn])
        train = features(np.r_[p[sp], n[sn]], u, b)
        query = features(np.r_[p[qp], n[qn]], u, b)
        y = np.r_[np.ones(sp.sum()), np.zeros(sn.sum())]
        row = dict(group=names[group], support_images=len(np.unique(pi[sp])),
            query_images=len(np.unique(pi[qp])), support_gt=int(sp.sum()), query_gt=int(qp.sum()),
            support_backgrounds=int(sn.sum()), query_backgrounds=int(qn.sum()),
            support_group_counts={names[int(g)]:int((groups[sp] == g).sum()) for g in np.unique(groups[sp])},
            common_rank=u.shape[1], private_rank=b.shape[1], probes={})
        for name in train:
            ts, qs, fit = fit_probe(train[name], y, np.r_[wp, wn], query[name])
            ps, ns = qs[:qp.sum()], qs[qp.sum():]
            common_images = np.intersect1d(pi[qp], ni[qn])
            fit.update(support_auc=weighted_auc(ts[:sp.sum()], ts[sp.sum():], wp, wn),
                       query_auc=weighted_auc(ps, ns, pw, nw),
                       query_within_image_auc=float(np.mean([
                           weighted_auc(ps[pi[qp] == i], ns[ni[qn] == i]) for i in common_images])))
            row['probes'][name] = fit
        rows.append(row)
        print(json.dumps(row), flush=True)
    now = datetime.now().astimezone()
    base = root/'dataset_stats'/('atr_umod_loso_prototype_evidence_'+now.strftime('%Y%m%d_%H%M%S'))
    caveats = ('Diagnostic unregularized convex logistic fits on frozen initialization features, '
        'not detector training or AP. Every query-containing image is excluded from fitting, '
        'including backgrounds. Prototype/group bases and standardization are refitted from support only; '
        'the old full-training basis is NOT used. Feature extractor was pretrained before this fine-tune, '
        'not trained in these folds. GT crops are easier than noisy proposals. Only 512 sampled train '
        'images; the car fold has few support images. No text, test data, penalty, or parameter sweep. '
        'Two visual prototype directions differ from the actual four-direction text-inclusive head. '
        'Numerical optimizer tolerances do not change the official detector protocol. '
        'Probe gains do not establish gains after end-to-end training or true freight OOD.')
    payload = dict(date=now.isoformat(), command=' '.join(sys.argv),
        dataset_root=source['dataset_root'], annotation=str(ann), split='train only',
        source_report=str(source_path), feature_cache=str(cache_path),
        images=len(np.unique(pi)), gt=len(p), backgrounds=len(n), folds=rows,
        weighting='Fit: FG/BG each 1/2, FG groups equal then images equal then RoIs equal; '
                  'query AUC: foreground images equal and background images equal.',
        interaction_conditioning=conditioning,
        hashes={str(f):sha256(f) for f in (source_path, cache_path, ann, bank_path, Path(__file__))}, caveats=caveats)
    base.with_suffix('.json').write_text(json.dumps(payload, indent=2))
    lines = ['# Train-only image-disjoint LOSO prototype evidence', '',
        'Date: '+payload['date'], 'Dataset: '+payload['dataset_root'], 'Annotation: '+str(ann),
        'Split: train only; car includes SUV.', 'Command: '+payload['command'],
        'Cache: '+str(cache_path), f'Images: {payload["images"]}; GT: {len(p)}; background RoIs: {len(n)}.',
        'Weighting: '+payload['weighting'], '',
        '| Held-out group | Support images / GT | Query images / GT (% of cached GT) | Probe | Support AUC | Query AUC | Query within-image AUC |',
        '|---|---:|---:|---|---:|---:|---:|']
    for row in rows:
        for name, fit in row['probes'].items():
            lines.append(f'| {row["group"]} | {row["support_images"]}/{row["support_gt"]} | '
                f'{row["query_images"]}/{row["query_gt"]} ({100*row["query_gt"]/len(p):.2f}%) | {name} | '
                f'{fit["support_auc"]:.6f} | {fit["query_auc"]:.6f} | {fit["query_within_image_auc"]:.6f} |')
    lines += ['', 'Interpretation: compare query changes against support changes; gains restricted '
              'to support are not evidence for group generalization.', '', caveats, '',
              '## Separate descriptive conditioning check (not held-out)', '',
              conditioning['scope'],
              f'12D product-coordinate Gram condition: {conditioning["second_moment_condition"]:.4f}.',
              f'Coordinate RMS: {conditioning["coordinate_rms"]}.',
              f'Inverse square-root maximum gain: {conditioning["inverse_sqrt_max_gain"]:.4f}.',
              f'Whitened identity error: {conditioning["whitened_identity_error"]:.3e}.',
              conditioning['interpretation'], '']
    base.with_suffix('.md').write_text('\n'.join(lines))
    print('REPORT '+str(base.with_suffix('.md')))
    print('CONDITIONING '+json.dumps(conditioning))


if __name__ == '__main__':
    main()

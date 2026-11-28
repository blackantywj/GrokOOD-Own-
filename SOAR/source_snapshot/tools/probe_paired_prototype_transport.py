"""Train-only paired coordinate transport; no detector or test fitting.

min_R sum_i w_i ||x_i R-y_i||², RᵀR=I. In a rank-deficient fit,
choose the closest-to-identity orthogonal completion of the unobserved space.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from analyze_prototype_drift_uncertainty import axis, paired_interval
from probe_loso_prototype_evidence import balanced_weights, split_images, sha256
from probe_private_background_evidence import weighted_auc, image_weights


def fit_transport(before, after, weights):
    x, y, w = [np.asarray(a, dtype=np.float64) for a in (before, after, weights)]
    if (x.ndim != 2 or x.shape != y.shape or not len(x) or
            w.shape != (len(x),) or not all(np.isfinite(a).all() for a in (x,y,w))
            or (w < 0).any() or w.sum() <= 0):
        raise ValueError('Finite paired features and nonnegative positive-mass weights required')
    w = w / w.sum()
    u, s, vt = np.linalg.svd(x.T @ (w[:, None]*y), full_matrices=True)
    rank = int((s > np.finfo(float).eps * x.shape[1] * s[0]).sum())
    r = u[:, :rank] @ vt[:rank]
    if rank < x.shape[1]:
        u0, v0 = u[:, rank:], vt[rank:].T
        a, _, bt = np.linalg.svd(u0.T @ v0)
        r += u0 @ (a @ bt) @ v0.T
    error = lambda z: float(np.dot(w, np.sum((z-y)**2, axis=1)))
    return r, dict(rank=rank, dimension=x.shape[1], paired_before_mse=error(x),
                  paired_after_mse=error(x@r),
                  orthogonality_error=float(np.linalg.norm(r.T@r-np.eye(x.shape[1]))))


def analyze(initial, final):
    for key in ('groups', 'positive_image_ids', 'negative_image_ids'):
        np.testing.assert_array_equal(initial[key], final[key])
    g, pi, ni = [initial[k] for k in ('groups','positive_image_ids','negative_image_ids')]
    p0,n0,p1,n1 = [np.asarray(a,dtype=float) for a in (
        initial['positives'],initial['negatives'],final['positives'],final['negatives'])]
    rows = []
    for group in np.unique(g):
        sp,sn,qp,qn = split_images(g,pi,ni,int(group))
        assert not set(pi[sp]) & set(pi[qp])
        assert not set(ni[sn]) & set(pi[qp])
        wp,wn = balanced_weights(g[sp],pi[sp],ni[sn])
        r,fit = fit_transport(np.r_[p0[sp],n0[sn]], np.r_[p1[sp],n1[sn]], np.r_[wp,wn])
        old = axis(p0[sp],n0[sn],g[sp],pi[sp],ni[sn])
        updated = axis(p1[sp],n1[sn],g[sp],pi[sp],ni[sn])
        moved = old@r
        query0,query1 = np.r_[p0[qp],n0[qn]],np.r_[p1[qp],n1[qn]]
        qweight = np.r_[image_weights(pi[qp]),image_weights(ni[qn])]
        fit['query_before_mse'] = float(np.average(((query0-query1)**2).sum(1),weights=qweight))
        fit['query_after_mse'] = float(np.average(((query0@r-query1)**2).sum(1),weights=qweight))
        axes = np.stack((old,moved,updated),axis=1)
        ps,ns = p1@axes,n1@axes
        ids = np.intersect1d(pi[qp],ni[qn])
        auc = np.array([[weighted_auc(ps[qp&(pi==i),j],ns[qn&(ni==i),j])
                        for j in range(3)] for i in ids])
        pooled = [weighted_auc(ps[qp,j],ns[qn,j],image_weights(pi[qp]),image_weights(ni[qn]))
                  for j in range(3)]
        row = dict(query_group=int(group), support_images=len(np.unique(pi[sp])),
            support_gt=int(sp.sum()), query_images=len(ids), query_gt=int(qp.sum()),
            query_backgrounds=int(qn.sum()), fit=fit,
            old_moved_axis_cos=float(old@moved), moved_updated_axis_cos=float(moved@updated),
            pooled_auc=dict(zip(('fixed','transported','reestimated'),pooled)),
            within_image_auc=dict(zip(('fixed','transported','reestimated'),auc.mean(0).tolist())),
            transport_vs_fixed=paired_interval(auc[:,0],auc[:,1]),
            transport_vs_reestimated=paired_interval(auc[:,2],auc[:,1]))
        rows.append(row)
        print(json.dumps(row),flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('work_dir',type=Path);args=parser.parse_args()
    work=args.work_dir.resolve()
    assert json.loads((work/'protocol_audit.json').read_text())['status']=='completed'
    source_path=Path(json.loads((work/'prototype_drift_report.json').read_text())['json'])
    source=json.loads(source_path.read_text());assert source['split']=='train only'
    paths=[work/(stem+'_prototype_features.npz') for stem in ('initial','polyak_final')]
    cache=[dict(np.load(p,allow_pickle=False)) for p in paths]
    rows=analyze(*cache)
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_paired_transport_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('All query-containing images excluded from BOTH transport and prototype fits. '
        'Paired initial/final features of identical GT boxes and fixed initial IoU-zero RPN backgrounds. '
        'Underlying detector trained on all seen groups; this is only held-group AXIS fitting, not '
        'true detector OOD or detection AP. GT crops do not cover localization/duplicate errors. '
        'Query-image bootstrap conditional on support fit, no support/training uncertainty. '
        'No test labels, hyperparameter scan, trained detector update or exported training axis.')
    result=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        results=rows,caveat=caveat,hashes={str(p):sha256(p) for p in paths+[source_path,Path(__file__),
        Path(__file__).with_name('analyze_prototype_drift_uncertainty.py'),
        Path(__file__).with_name('probe_loso_prototype_evidence.py'),
        Path(__file__).with_name('probe_private_background_evidence.py')]})
    prefix.with_suffix('.json').write_text(json.dumps(result,indent=2))
    lines=['# Paired visual prototype transport (train only)','',
        'Date: '+result['date'],'Dataset: '+result['dataset_root'],'Annotation: '+result['annotation'],
        'Command: '+result['command'],f'Images: {source["images"]}; GT: {source["gt"]}.',caveat,'',
        '| Query | Support images/GT | Query images/GT (% cached GT) | Fixed pooled AUC | Transport pooled AUC | Reestimated pooled AUC | Within-image transport delta (95% CI) |',
        '|---|---:|---:|---:|---:|---:|---:|']
    names={0:'car',1:'van',2:'truck',3:'bus'}
    for r in rows:
        a=r['pooled_auc'];d=r['transport_vs_fixed']
        lines.append(f'| {names[r["query_group"]]} | {r["support_images"]}/{r["support_gt"]} | '
            f'{r["query_images"]}/{r["query_gt"]} ({r["query_gt"]/source["gt"]:.2%}) | '
            f'{a["fixed"]:.6f} | {a["transported"]:.6f} | {a["reestimated"]:.6f} | '
            f'{d["delta_mean"]:+.6f} [{d["ci95"][0]:+.6f}, {d["ci95"][1]:+.6f}] |')
    lines+=['','car includes SUV. Query image counts overlap across groups; GT counts partition cached GT.',
        'A transport reducing feature reconstruction error need not improve discriminative ranking. '
        'AUC gains alone cannot establish a .450 AP result.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines));print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':
    main()

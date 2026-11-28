"""Train-only held-group evidence beyond prototype means and private norm.

Q = E_fg[v v^T] - E_bg[v v^T], where v is the unit residual outside the
support-only foreground/background prototype span. Its scalar readout is
the difference of expected squared cosine similarities to FG and BG.
This is an uncentered directional second moment, NOT a Gaussian likelihood
or a covariance inverse. No rank, shrinkage, bandwidth or loss-weight scan.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from probe_loso_prototype_evidence import split_images, balanced_weights, fit_basis, fit_probe
from probe_private_background_evidence import image_weights, weighted_auc
from analyze_prototype_drift_uncertainty import paired_interval
from diagnose_prototype_predictions import sha256


def unit_rows(x):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError('Finite feature rows required')
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def residual_coordinates(x,u):
    x=unit_rows(x)
    common=x@u
    residual=x-common@u.T
    energy=np.sum(residual**2,axis=1,keepdims=True)
    return common,energy,unit_rows(residual)


def directional_moment(x,weights):
    x=unit_rows(x)
    w=np.asarray(weights,dtype=float)
    if w.shape!=(len(x),) or not np.isfinite(w).all() or (w<0).any() or w.sum()<=0:
        raise ValueError('Nonnegative aligned weights with positive sum required')
    return x.T@((w/w.sum())[:,None]*x)


def quadratic_scores(x,q):
    x=unit_rows(x)
    q=np.asarray(q,dtype=float)
    if q.shape!=(x.shape[1],x.shape[1]) or not np.isfinite(q).all():
        raise ValueError('Finite square moment matrix required')
    return np.einsum('ij,ij->i',x@q,x)


def analyze(cache):
    p,n=[unit_rows(cache[k]) for k in ('positives','negatives')]
    g,pi,ni=[cache[k] for k in ('groups','positive_image_ids','negative_image_ids')]
    rows=[]
    for group in np.unique(g):
        sp,sn,qp,qn=split_images(g,pi,ni,int(group))
        assert not set(pi[sp])&set(pi[qp]) and not set(ni[sn])&set(ni[qn])
        u,_=fit_basis(p[sp],n[sn],g[sp],pi[sp],ni[sn])
        wp,wn=balanced_weights(g[sp],pi[sp],ni[sn])
        train=np.r_[p[sp],n[sn]]
        query=np.r_[p[qp],n[qn]]
        tc,te,tr=residual_coordinates(train,u)
        qc,qe,qr=residual_coordinates(query,u)
        fg=directional_moment(tr[:sp.sum()],wp)
        bg=directional_moment(tr[sp.sum():],wn)
        q=fg-bg
        ts,qs=quadratic_scores(tr,q),quadratic_scores(qr,q)
        # The energy comparator separates direction-specific evidence from
        # the scalar cosine-denominator effect. All families are predeclared.
        trains=dict(common=tc,common_energy=np.c_[tc,te],
                    common_energy_second_moment=np.c_[tc,te,ts])
        queries=dict(common=qc,common_energy=np.c_[qc,qe],
                     common_energy_second_moment=np.c_[qc,qe,qs])
        y=np.r_[np.ones(sp.sum()),np.zeros(sn.sum())]
        ids=np.intersect1d(pi[qp],ni[qn])
        metrics,values={},{}
        for name in trains:
            try:
                support_score,query_score,fit=fit_probe(trains[name],y,np.r_[wp,wn],queries[name])
            except RuntimeError as exc:
                metrics[name]=dict(converged=False,error=str(exc))
                continue
            ps,ns=query_score[:qp.sum()],query_score[qp.sum():]
            fit.update(support_auc=weighted_auc(support_score[:sp.sum()],support_score[sp.sum():],wp,wn),
                pooled_query_auc=weighted_auc(ps,ns,image_weights(pi[qp]),image_weights(ni[qn])))
            values[name]=np.array([weighted_auc(ps[pi[qp]==i],ns[ni[qn]==i]) for i in ids])
            fit['within_image_auc']=float(values[name].mean())
            metrics[name]=fit
        comparisons={}
        for reference,method in (('common','common_energy'),('common_energy','common_energy_second_moment')):
            if reference in values and method in values:
                comparisons[method+'_vs_'+reference]=paired_interval(values[reference],values[method])
        eigen=np.linalg.eigvalsh(q)
        rows.append(dict(query_group=int(group),support_images=len(np.unique(pi[sp])),
            support_gt=int(sp.sum()),support_backgrounds=int(sn.sum()),query_images=len(ids),
            query_gt=int(qp.sum()),query_backgrounds=int(qn.sum()),methods=metrics,
            paired_comparisons=comparisons,
            moment=dict(trace=float(np.trace(q)),frobenius=float(np.linalg.norm(q)),
                min_eigenvalue=float(eigen[0]),max_eigenvalue=float(eigen[-1]),
                query_score_min=float(qs.min()),query_score_max=float(qs.max())),
            per_image_ids=ids.tolist(),per_image_auc={k:v.tolist() for k,v in values.items()}))
        print(json.dumps(dict(query_group=int(group),methods=metrics,comparisons=comparisons)),flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('work_dir',type=Path)
    args=parser.parse_args()
    work=args.work_dir.resolve()
    audit_path=work/'protocol_audit.json'
    assert json.loads(audit_path.read_text())['status']=='completed'
    source_path=Path(json.loads((work/'prototype_drift_report.json').read_text())['json'])
    source=json.loads(source_path.read_text())
    assert source['split']=='train only'
    paths=[work/(phase+'_prototype_features.npz') for phase in ('initial','polyak_final')]
    caches=[dict(np.load(p,allow_pickle=False)) for p in paths]
    for k in ('groups','positive_image_ids','negative_image_ids'):
        np.testing.assert_array_equal(caches[0][k],caches[1][k])
    results={}
    for phase,cache in zip(('initial','polyak_final'),caches):
        print('PHASE '+phase,flush=True)
        results[phase]=analyze(cache)
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_residual_second_moment_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Training-only512image cache, GT RoIs and fixed initial-model IoU-zero backgrounds. '
        'All query-group-containing images are excluded from support prototype, moment and logistic fits. '
        'Detector itself was trained on all seen groups in the final cache: this is held-group probe '
        'transfer, NOT detector OOD. Support FG groups/images/GT are balanced, background images balanced. '
        'Q uses all residual dimensions, not a tuned top-k; q(v) is bounded in [-1,1] for unit v. '
        'No test labels, rank scan, shrinkage, bandwidth or detector changes. Two visual prototype '
        'coordinates are not the exact four-dimensional text-inclusive common head. '
        'Common-energy comparator controls scalar residual-energy information but does not prove '
        'conditional independence. Query-image bootstrap intervals condition on the fitted model '
        'and do not include support or detector-training uncertainty. AUC is not AP.')
    result=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        backgrounds=source['backgrounds'],counts=source['counts'],results=results,caveat=caveat,
        hashes={str(p):sha256(p) for p in paths+[source_path,audit_path,Path(__file__),
            Path(__file__).with_name('probe_loso_prototype_evidence.py')]})
    prefix.with_suffix('.json').write_text(json.dumps(result,indent=2))
    lines=['# Held-group residual second-moment evidence','',
        'Date: '+result['date'],'Dataset: '+result['dataset_root'],'Annotation: '+result['annotation'],
        'Split: train only; car includes SUV.','Command: '+result['command'],
        f'Images: {source["images"]}; GT: {source["gt"]}; backgrounds: {source["backgrounds"]}.',
        caveat,'','| Phase | Query group | Support images/GT | Query images/GT (% all GT) | Method | Support AUC | Query pooled AUC | Within-image AUC |',
        '|---|---|---:|---:|---|---:|---:|---:|']
    names={0:'car',1:'van',2:'truck',3:'bus'}
    for phase,rows in results.items():
        for r in rows:
            for method,m in r['methods'].items():
                lead=f'| {phase} | {names[r["query_group"]]} | {r["support_images"]}/{r["support_gt"]} | {r["query_images"]}/{r["query_gt"]} ({r["query_gt"]/source["gt"]:.2%}) | {method} |'
                lines.append(lead+(f' {m["support_auc"]:.6f} | {m["pooled_query_auc"]:.6f} | {m["within_image_auc"]:.6f} |'
                    if m['converged'] else ' — | — | Fit failed: '+m['error']+' |'))
    lines += ['','## Directional evidence beyond residual norm','',
        '| Phase | Query | Within-image AUC delta | Conditional 95% CI |','|---|---|---:|---:|']
    for phase,rows in results.items():
        for r in rows:
            s=r['paired_comparisons'].get('common_energy_second_moment_vs_common_energy')
            if s:
                lines.append(f'| {phase} | {names[r["query_group"]]} | {s["delta_mean"]:+.6f} | [{s["ci95"][0]:+.6f}, {s["ci95"][1]:+.6f}] |')
    lines += ['','Conclusion: a benefit on support alone does not justify a new detection module. '
        'Check held-group evidence and sign consistency before implementation; no AP claim follows.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':
    main()

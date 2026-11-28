"""Image-disjoint, held-group linear versus quadratic prototype diagnostics.

The quadratic expansion is the sufficient feature family of a Gaussian
log-density contrast with class-dependent covariance. Logistic fitting avoids
assuming Gaussianity or tuning covariance shrinkage. This is an offline
diagnostic, never installed in a detector and never evaluated on test labels.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from probe_loso_prototype_evidence import split_images,balanced_weights,fit_basis,fit_probe
from probe_private_background_evidence import image_weights,weighted_auc
from analyze_prototype_drift_uncertainty import paired_interval


def design(x,u,b):
    a=x@u
    h=np.c_[a,x@b]
    i,j=np.triu_indices(h.shape[1])
    return dict(common=a,linear=h,quadratic=np.c_[h,h[:,i]*h[:,j]])


def analyze(cache):
    p,n=[cache[k].astype(float) for k in ('positives','negatives')]
    p=p/np.maximum(np.linalg.norm(p,axis=1,keepdims=True),1e-12)
    n=n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
    g,pi,ni=[cache[k] for k in ('groups','positive_image_ids','negative_image_ids')]
    rows=[]
    for group in np.unique(g):
        sp,sn,qp,qn=split_images(g,pi,ni,int(group))
        u,b=fit_basis(p[sp],n[sn],g[sp],pi[sp],ni[sn])
        train=design(np.r_[p[sp],n[sn]],u,b)
        query=design(np.r_[p[qp],n[qn]],u,b)
        wp,wn=balanced_weights(g[sp],pi[sp],ni[sn])
        labels=np.r_[np.ones(sp.sum()),np.zeros(sn.sum())]
        ids=np.unique(pi[qp])
        metrics={}
        values={}
        for name in train:
            try:
                ts,qs,fit=fit_probe(train[name],labels,np.r_[wp,wn],query[name])
            except RuntimeError as exc:
                metrics[name]=dict(converged=False,error=str(exc))
                continue
            ps,ns=qs[:qp.sum()],qs[qp.sum():]
            auc=weighted_auc(ps,ns,image_weights(pi[qp]),image_weights(ni[qn]))
            fit.update(pooled_query_auc=auc,support_auc=weighted_auc(ts[:sp.sum()],ts[sp.sum():],wp,wn))
            metrics[name]=fit
            values[name]=np.array([weighted_auc(ps[pi[qp]==i],ns[ni[qn]==i]) for i in ids])
        for name in values:
            metrics[name]['within_image_vs_linear']=(paired_interval(values['linear'],values[name])
                if 'linear' in values else None)
        rows.append(dict(group=int(group),support_images=len(np.unique(pi[sp])),support_gt=int(sp.sum()),
            query_images=len(ids),query_gt=int(qp.sum()),support_coordinates=u.shape[1]+b.shape[1],methods=metrics))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('work_dir',type=Path)
    args=parser.parse_args()
    work=args.work_dir.resolve()
    assert json.loads((work/'protocol_audit.json').read_text())['status']=='completed'
    report=json.loads((work/'prototype_drift_report.json').read_text())
    source=json.loads(Path(report['json']).read_text())
    paths=[work/(phase+'_prototype_features.npz') for phase in ('initial','polyak_final')]
    results={}
    for phase,path in zip(('initial','polyak_final'),paths):
        results[phase]=analyze(dict(np.load(path,allow_pickle=False)))
        print(phase,flush=True)
    now=datetime.now().astimezone()
    base=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_quadratic_prototype_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('TRAINING cache only; each held-group-containing image is completely excluded '
        'from support prototype/group basis fitting, feature standardization and logistic fitting. '
        'Four coordinates arise from two visual prototype directions and two support-group '
        'contrasts (three support groups), not a tuned rank. Fits have equal FG/BG weight; '
        'foreground groups, then images, then RoIs each equal. No regularization coefficient '
        'or parameter scan. Logistic numerical convergence is checked. Detector itself was '
        'trained on all seen groups for final cache; this is held-group PROBE transfer, not '
        'detector OOD. GT boxes and true hard-backgrounds are easier than noisy proposals. '
        'No test fitting or detector change. Within-image paired intervals condition on fit '
        'and trained features; do not include training/support uncertainty. AUC is not AP.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        backgrounds=source['backgrounds'],counts=source['counts'],results=results,caveat=caveat,
        hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[Path(__file__)]})
    base.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    names={0:'car',1:'van',2:'truck',3:'bus'}
    lines=['# Held-group prototype discriminant expressiveness','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Split: train only','Command: '+payload['command'],
        f'Images: {source["images"]}; GT: {source["gt"]}; backgrounds: {source["backgrounds"]}.',caveat,'',
        '| Phase | Query | Support images/GT | Query images/GT (% GT) | Probe | Params | Support AUC | Query pooled AUC | Within-image AUC | Delta vs linear [95% CI] |',
        '|---|---|---:|---:|---|---:|---:|---:|---:|---:|']
    for phase,rows in results.items():
        for r in rows:
            for name,m in r['methods'].items():
                if not m['converged']:
                    lines.append(f'| {phase} | {names[r["group"]]} | {r["support_images"]}/{r["support_gt"]} | '
                        f'{r["query_images"]}/{r["query_gt"]} | {name} | — | — | — | — | FIT FAILED: {m["error"]} |')
                    continue
                s=m['within_image_vs_linear']
                if s is None:
                    lines.append(f'| {phase} | {names[r["group"]]} | {r["support_images"]}/{r["support_gt"]} | '
                        f'{r["query_images"]}/{r["query_gt"]} | {name} | {m["parameters"]} | '
                        f'{m["support_auc"]:.6f} | {m["pooled_query_auc"]:.6f} | — | Linear comparator failed |')
                    continue
                lines.append(f'| {phase} | {names[r["group"]]} | {r["support_images"]}/{r["support_gt"]} | '
                    f'{r["query_images"]}/{r["query_gt"]} ({r["query_gt"]/source["gt"]:.2%}) | {name} | '
                    f'{m["parameters"]} | {m["support_auc"]:.6f} | {m["pooled_query_auc"]:.6f} | '
                    f'{s["new_mean"]:.6f} | {s["delta_mean"]:+.6f} [{s["ci95"][0]:+.6f},{s["ci95"][1]:+.6f}] |')
    lines += ['', 'Interpretation: quadratic gains restricted to support show overfitting, '
        'not evidence for an adaptive prototype module. Transfer gains motivate only a '
        'controlled structural test, never a guaranteed detection improvement.','']
    base.with_suffix('.md').write_text('\n'.join(lines))
    print(base.with_suffix('.md'),flush=True)


if __name__=='__main__':
    main()

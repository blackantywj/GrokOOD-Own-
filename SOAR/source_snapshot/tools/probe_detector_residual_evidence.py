"""Does a support-only residual second moment add to actual detector logits?

No detector training. Compared readouts are declared before fitting. Use
both a visual prototype comparator and actual saved two-prompt logits;
neither comparator adds residual energy, whose transfer was inconsistent.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from probe_residual_second_moment import unit_rows,residual_coordinates,directional_moment,quadratic_scores
from probe_loso_prototype_evidence import split_images,balanced_weights,fit_basis,fit_probe
from probe_private_background_evidence import image_weights,weighted_auc
from analyze_prototype_drift_uncertainty import paired_interval
from diagnose_prototype_predictions import sha256


def analyze(cache):
    p,n=[unit_rows(cache[k]) for k in ('positives','negatives')]
    lp,ln=[np.asarray(cache[k],dtype=float) for k in ('positive_logits','negative_logits')]
    assert lp.shape==(len(p),2) and ln.shape==(len(n),2)
    g,pi,ni=[cache[k] for k in ('groups','positive_image_ids','negative_image_ids')]
    rows=[]
    for group in np.unique(g):
        sp,sn,qp,qn=split_images(g,pi,ni,int(group))
        u,_=fit_basis(p[sp],n[sn],g[sp],pi[sp],ni[sn])
        wp,wn=balanced_weights(g[sp],pi[sp],ni[sn])
        tc,_,tr=residual_coordinates(np.r_[p[sp],n[sn]],u)
        qc,_,qr=residual_coordinates(np.r_[p[qp],n[qn]],u)
        moment=directional_moment(tr[:sp.sum()],wp)-directional_moment(tr[sp.sum():],wn)
        ts,qs=quadratic_scores(tr,moment),quadratic_scores(qr,moment)
        tl,ql=np.r_[lp[sp],ln[sn]],np.r_[lp[qp],ln[qn]]
        train=dict(visual=tc,visual_moment=np.c_[tc,ts],logits=tl,logits_moment=np.c_[tl,ts])
        query=dict(visual=qc,visual_moment=np.c_[qc,qs],logits=ql,logits_moment=np.c_[ql,qs])
        target=np.r_[np.ones(sp.sum()),np.zeros(sn.sum())]
        ids=np.intersect1d(pi[qp],ni[qn])
        metrics,per_image={},{}
        def measure(name,scores,fit):
            a,b=scores[:qp.sum()],scores[qp.sum():]
            per_image[name]=np.array([weighted_auc(a[pi[qp]==i],b[ni[qn]==i]) for i in ids])
            metrics[name]=dict(fit,pooled_query_auc=weighted_auc(a,b,image_weights(pi[qp]),image_weights(ni[qn])),
                within_image_auc=float(per_image[name].mean()))
        measure('actual_vehicle_logit',ql[:,0],dict(converged=True,parameters=0))
        for name in train:
            try:
                support_score,query_score,fit=fit_probe(train[name],target,np.r_[wp,wn],query[name])
                fit['support_auc']=weighted_auc(support_score[:sp.sum()],support_score[sp.sum():],wp,wn)
                measure(name,query_score,fit)
            except RuntimeError as exc:
                metrics[name]=dict(converged=False,error=str(exc))
        pairs={}
        for a,b in (('visual','visual_moment'),('logits','logits_moment'),('actual_vehicle_logit','logits_moment')):
            if a in per_image and b in per_image:
                pairs[b+'_vs_'+a]=paired_interval(per_image[a],per_image[b])
        row=dict(group=int(group),support_images=len(np.unique(pi[sp])),support_gt=int(sp.sum()),
            query_images=len(ids),query_gt=int(qp.sum()),methods=metrics,paired=pairs,
            query_image_ids=ids.tolist(),per_image_auc={k:v.tolist() for k,v in per_image.items()})
        rows.append(row)
        print(json.dumps({k:v for k,v in row.items() if k not in ('query_image_ids','per_image_auc')}),flush=True)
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
    paths=[work/(p+'_prototype_features.npz') for p in ('initial','polyak_final')]
    caches=[dict(np.load(p,allow_pickle=False)) for p in paths]
    for k in ('groups','positive_image_ids','negative_image_ids'):
        np.testing.assert_array_equal(caches[0][k],caches[1][k])
    results={}
    for phase,cache in zip(('initial','polyak_final'),caches):
        print('PHASE '+phase,flush=True)
        results[phase]=analyze(cache)
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_detector_residual_evidence_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Train-only fixed GT/background RoI cache, NOT detection AP. Query-group-containing '
        'images excluded from all prototype, moment, standardizer and readout fits, including backgrounds. '
        'Final detector features/logits were trained on all seen groups, so this is probe transfer '
        'rather than OOD detector training. Car fold has only24support images. Final background '
        'boxes are held fixed from initialization and need not be the final model hardest negatives. '
        'Logits readout is an offline fitted comparator, not a deployed classifier. Query-image '
        'bootstrap intervals condition on fitted state. No test data, model changes or coefficient scans.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        backgrounds=source['backgrounds'],counts=source['counts'],results=results,caveat=caveat,
        hashes={str(p):sha256(p) for p in paths+[source_path,audit_path,Path(__file__),
            Path(__file__).with_name('probe_residual_second_moment.py'),Path(__file__).with_name('probe_loso_prototype_evidence.py')]})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Residual evidence beyond actual detector logits','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Split: train only; car includes SUV.','Command: '+payload['command'],
        f'Images: {source["images"]}; GT: {source["gt"]}; backgrounds: {source["backgrounds"]}.',caveat,'',
        '| Phase | Query | Support images/GT | Query images/GT (% all GT) | Vehicle-logit AUC | Refit logits AUC | Logits + moment AUC | Delta versus refit [conditional 95% CI] |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    names={0:'car',1:'van',2:'truck',3:'bus'}
    for phase,rows in results.items():
        for r in rows:
            m=r['methods']; s=r['paired'].get('logits_moment_vs_logits')
            lead=f'| {phase} | {names[r["group"]]} | {r["support_images"]}/{r["support_gt"]} | {r["query_images"]}/{r["query_gt"]} ({r["query_gt"]/source["gt"]:.2%}) |'
            if s:
                lines.append(lead+f' {m["actual_vehicle_logit"]["within_image_auc"]:.6f} | {s["old_mean"]:.6f} | {s["new_mean"]:.6f} | {s["delta_mean"]:+.6f} [{s["ci95"][0]:+.6f}, {s["ci95"][1]:+.6f}] |')
            else:
                lines.append(lead+' — | — | — | Fit failed; see JSON |')
    lines += ['','All AUCs in the table are within-image means; pooled and visual-only comparators '
        'are in JSON. Improvements over a weak visual comparator alone are not sufficient evidence '
        'for complementarity to the actual detector. No detector was trained for this diagnostic.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':
    main()

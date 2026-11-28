"""Actual private residual: support GT fits transferred to held-group proposals.

The frozen model/task basis was built using all training groups. Only moment,
mean and diagnostic readout fitting are image-disjoint; this is NOT strict
held-group detector training. No test annotations or detector modification.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from probe_residual_second_moment import unit_rows,directional_moment,quadratic_scores
from probe_loso_prototype_evidence import balanced_weights,fit_probe
from probe_private_background_evidence import image_weights,weighted_auc
from analyze_prototype_drift_uncertainty import paired_interval
from diagnose_prototype_predictions import sha256


def masks_for_group(cache,group):
    kind,groups,ids=[cache[k] for k in ('kind','group','image_id')]
    # Use ALL GT to exclude images, not only GT with surviving proposals.
    query_ids=np.unique(ids[(kind==0)&(groups==group)])
    query_image=np.isin(ids,query_ids)
    support_pos=(kind==0)&~query_image
    support_neg=(kind==3)&~query_image
    queries={name:(kind==k)&(groups==group)&query_image&
             ((cache['iou']>=.5) if k else True)
             for name,k in (('gt',0),('best_positive',1),('boundary_positive',2))}
    query_neg=(kind==3)&query_image
    if not support_pos.any() or not support_neg.any() or not query_neg.any():
        raise ValueError('Nonempty image-disjoint support and query required')
    return support_pos,support_neg,queries,query_neg


def actual_residual(cache):
    private=np.asarray(cache['private_raw'],dtype=float)
    u=np.asarray(cache['task_basis'],dtype=float)
    if not np.allclose(u.T@u,np.eye(u.shape[1]),atol=1e-5,rtol=1e-5):
        raise ValueError('Actual task basis is not orthonormal')
    residual=private-(private@u)@u.T
    return unit_rows(residual)


def analyze(cache):
    residual=actual_residual(cache)
    logits=np.asarray(cache['logits'],dtype=float)
    ids,groups=cache['image_id'],cache['group']
    rows=[]
    for group in np.unique(groups[cache['kind']==0]):
        sp,sn,queries,qn=masks_for_group(cache,group)
        wp,wn=balanced_weights(groups[sp],ids[sp],ids[sn])
        q=directional_moment(residual[sp],wp)-directional_moment(residual[sn],wn)
        mean=np.average(residual[sp],axis=0,weights=wp)-np.average(residual[sn],axis=0,weights=wn)
        mean_score=residual@mean
        moment_score=quadratic_scores(residual,q)
        designs=dict(logits=logits,logits_mean=np.c_[logits,mean_score],
                     logits_moment=np.c_[logits,moment_score])
        train_indices=np.r_[np.where(sp)[0],np.where(sn)[0]]
        target=np.r_[np.ones(sp.sum()),np.zeros(sn.sum())]
        predictions={'actual_vehicle_logit':logits[:,0]}
        fits={'actual_vehicle_logit':dict(parameters=0,converged=True)}
        for name,x in designs.items():
            try:
                ts,qs,fit=fit_probe(x[train_indices],target,np.r_[wp,wn],x)
                fit['support_auc']=weighted_auc(ts[:sp.sum()],ts[sp.sum():],wp,wn)
                predictions[name]=qs;fits[name]=fit
            except RuntimeError as exc:
                fits[name]=dict(converged=False,error=str(exc))
        views={}
        for name,qp in queries.items():
            common_ids=np.intersect1d(ids[qp],ids[qn])
            if not len(common_ids):
                views[name]=dict(pairs=0,images=0)
                continue
            nk=qn&np.isin(ids,common_ids)
            pk=qp&np.isin(ids,common_ids)
            metrics,values={},{}
            for method,score in predictions.items():
                values[method]=np.array([weighted_auc(score[pk&(ids==i)],score[nk&(ids==i)]) for i in common_ids])
                metrics[method]=dict(within_image_auc=float(values[method].mean()),
                    pooled_image_balanced_auc=weighted_auc(score[pk],score[nk],image_weights(ids[pk]),image_weights(ids[nk])))
            comparisons={}
            for method in ('logits_mean','logits_moment'):
                if method in values:
                    for reference in ('logits','actual_vehicle_logit'):
                        if reference in values:
                            comparisons[method+'_vs_'+reference]=paired_interval(values[reference],values[method])
            views[name]=dict(pairs=int(pk.sum()),images=len(common_ids),backgrounds=int(nk.sum()),
                metrics=metrics,comparisons=comparisons,query_image_ids=common_ids.tolist(),
                per_image_auc={k:v.tolist() for k,v in values.items()})
        row=dict(group=int(group),support_gt=int(sp.sum()),support_images=len(np.unique(ids[sp])),
                 support_backgrounds=int(sn.sum()),fits=fits,views=views)
        rows.append(row)
        print(json.dumps(dict(group=int(group),views={k:{'metrics':v.get('metrics'),'comparisons':v.get('comparisons')} for k,v in views.items()})),flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('work_dir',type=Path)
    args=parser.parse_args()
    work=args.work_dir.resolve()
    audit_path=work/'protocol_audit.json'
    assert json.loads(audit_path.read_text())['status']=='completed'
    report_path=Path(json.loads((work/'roi_geometry_report.json').read_text())['json'])
    source=json.loads(report_path.read_text())
    cache_path=work/'polyak_final_roi_geometry.npz'
    assert source['split']=='train only' and source['hashes'][str(cache_path)]==sha256(cache_path)
    cache=dict(np.load(cache_path,allow_pickle=False))
    results=analyze(cache)
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_actual_private_transfer_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Actual raw private encoder, projected outside actual4Dtask basis, unit residual. '
        'Support GT positives and current IoU-zero RPN top16 backgrounds only fit means, moments '
        'and readouts. ALL query-group-containing images excluded, determined using all GT, '
        'including those without positive proposals. The SAME support-fitted readout is applied '
        'to GT, best positives and boundary positives; no refitting to query proposals. '
        'Actual task basis/offline axes and trained detector saw all training groups, so '
        'this is conditional probe transfer, not strict detector OOD. Query-image bootstrap '
        'intervals omit support/representation-training uncertainty. No test labels, no detector '
        'updates, no parameter/weight/rank scans. AUC is not AP; sampled512trainimages and GT '
        'fitting remain limitations. Mean and moment are predeclared complexity controls.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        counts=source['counts'],results=results,caveat=caveat,
        hashes={str(p):sha256(p) for p in (Path(__file__),cache_path,report_path,audit_path,
            Path(__file__).with_name('probe_loso_prototype_evidence.py'),Path(__file__).with_name('probe_residual_second_moment.py'))})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    names={0:'car',1:'van',2:'truck',3:'bus'}
    lines=['# Actual private-branch foreground/background transfer','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Split: train only; car includes SUV.','Command: '+payload['command'],
        f'Images: {source["images"]}; GT: {source["gt"]}.',caveat,'',
        '| Query | RoI stratum | Images / pairs (% all GT) | Actual-logit AUC | Refit-logit AUC | +Mean AUC | +Moment AUC | Moment delta vs refit [95% CI] |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in results:
        for view,v in r['views'].items():
            m=v.get('metrics',{});s=v.get('comparisons',{}).get('logits_moment_vs_logits')
            if not s:
                continue
            lines.append(f'| {names[r["group"]]} | {view} | {v["images"]}/{v["pairs"]} ({v["pairs"]/source["gt"]:.2%}) | '
                f'{m["actual_vehicle_logit"]["within_image_auc"]:.6f} | {m["logits"]["within_image_auc"]:.6f} | '
                f'{m.get("logits_mean",{}).get("within_image_auc",float("nan")):.6f} | {m["logits_moment"]["within_image_auc"]:.6f} | '
                f'{s["delta_mean"]:+.6f} [{s["ci95"][0]:+.6f},{s["ci95"][1]:+.6f}] |')
    lines+=['','GT and proposal strata have different availability; compare methods WITHIN '
        'a stratum. Both signs of evidence are allowed. A positive conditional AUC result '
        'is motivation for a controlled structural experiment, not a promised AP gain.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':
    main()

"""Prototype evidence on REAL post-NMS errors, held-group training images.

Predeclared mean and directional-moment controls. Every family uses identical
support TP/localization/pure-background samples. Duplicates are reported,
not treated as independent appearance-negative training targets.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from probe_private_proposal_ranking import summarize,pooled_interval
from probe_loso_prototype_evidence import balanced_weights,fit_probe
from probe_residual_second_moment import unit_rows,directional_moment,quadratic_scores
from diagnose_prototype_predictions import sha256


def masks(cache,group):
    held_ids=np.unique(cache['gt_image_id'][cache['gt_group']==group])
    held=np.isin(cache['image_id'],held_ids)
    status=cache['status'][:,0]
    support_pos=(status==0)&~held
    support_neg=np.isin(status,[1,2])&~held
    # Use ACTUAL matched GT group for TPs, not nearest GT if two overlap.
    query_pos=(status==0)&held&(cache['matched_group'][:,0]==group)
    views={name:(query_pos,(status==k)&held) for name,k in
           [('pure_background',1),('localization',2),('duplicate',3)]}
    views['all_errors']=(query_pos,(status!=0)&held)
    # All query GT images excluded even if the detector misses that group.
    assert not set(cache['image_id'][support_pos|support_neg])&set(held_ids)
    return support_pos,support_neg,views


def representations(cache):
    u=np.asarray(cache['task_basis'],dtype=float)
    if not np.allclose(u.T@u,np.eye(4),atol=1e-5,rtol=1e-5):
        raise ValueError('Actual task-plane orthonormality required')
    private=np.asarray(cache['private_raw'],dtype=float)
    return unit_rows(private-(private@u)@u.T),unit_rows(cache['factual'])@u


def analyze(cache):
    residual,plane=representations(cache);logits=np.asarray(cache['logits'],dtype=float)
    ids=cache['image_id'];rows=[]
    for group in range(4):
        sp,sn,views=masks(cache,group)
        if not sp.any() or not sn.any():
            rows.append(dict(group=group,available=False,reason='Empty support stratum'))
            continue
        wp,wn=balanced_weights(cache['matched_group'][sp,0],ids[sp],ids[sn])
        fg=np.average(residual[sp],axis=0,weights=wp)
        bg=np.average(residual[sn],axis=0,weights=wn)
        mean=residual@(fg-bg)
        moment=quadratic_scores(residual,directional_moment(residual[sp],wp)-directional_moment(residual[sn],wn))
        ix=np.r_[np.where(sp)[0],np.where(sn)[0]]
        target=np.r_[np.ones(sp.sum()),np.zeros(sn.sum())]
        scores={'actual_logit':logits[:,0]};fits={}
        designs=dict(refit_logits=logits,taskplane=plane,
            private_mean=np.c_[logits,mean],private_moment=np.c_[logits,moment])
        for name,x in designs.items():
            _,scores[name],fits[name]=fit_probe(x[ix],target,np.r_[wp,wn],x)
        evaluated={}
        for view,(p,n) in views.items():
            metrics={name:summarize(s,p,n,ids) for name,s in scores.items()}
            comparisons={name:{ref:pooled_interval(scores[ref],scores[name],p,n,ids)
                for ref in ('actual_logit','refit_logits')}
                for name in ('taskplane','private_mean','private_moment')}
            evaluated[view]=dict(metrics=metrics,comparisons=comparisons)
        row=dict(group=group,available=True,support_positives=int(sp.sum()),support_negatives=int(sn.sum()),
            support_images=len(np.unique(ids[sp|sn])),fits=fits,views=evaluated)
        rows.append(row)
        print(json.dumps(dict(group=group,moment_deltas={v:d['comparisons']['private_moment']['refit_logits'] for v,d in evaluated.items()})),flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('work_dir',type=Path);args=parser.parse_args()
    work=args.work_dir.resolve()
    assert json.loads((work/'protocol_audit.json').read_text())['status']=='completed'
    report_path=Path(json.loads((work/'detector_error_report.json').read_text())['json'])
    source=json.loads(report_path.read_text());assert source['split']=='train only'
    path=Path(source['feature_cache']);assert sha256(path)==source['feature_cache_sha256']
    cache=dict(np.load(path,allow_pickle=False));rows=analyze(cache)
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_actual_errors_probe_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('All original-score/NMS surviving train detections. Query-group-containing images wholly held '
        'out of all fits; base detector and U trained on all seen groups. Support TP against pure-background '
        'and localization errors, equal group/image positive weights and equal-image negative weights. '
        'Original IoU.5 greedy statuses kept fixed for AUC; alternate scores are NOT rematched or re-NMSed. '
        'Duplicate errors remain in diagnostic queries but are not appearance-negative fitting targets. '
        'Postselection conditional AUC, not detection AP nor strict detector OOD; shared-error backgrounds '
        'include every subtype error in query images. Conditional query-image bootstrap, no support refit. '
        'No test labels, parameter/rank/weight scan or end-to-end model update.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        counts50=source['counts50'],results=rows,caveat=caveat,
        hashes={str(p.resolve()):sha256(p) for p in [Path(__file__),path,report_path,
            Path(__file__).with_name('probe_private_proposal_ranking.py'),Path(__file__).with_name('probe_loso_prototype_evidence.py')]})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Actual detector-error prototype transfer','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Split: train only; car includes SUV.','Command: '+payload['command'],
        f'Images: {source["images"]}; GT: {source["gt"]}.',caveat,'',
        '| Query group | Negative kind | Pos/neg detections | Pos/neg images | Actual AUC | Refit AUC | Task-plane | +Private mean | +Private moment |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    names={0:'car',1:'van',2:'truck',3:'bus'}
    for row in rows:
        if not row['available']:
            continue
        for view,r in row['views'].items():
            m=r['metrics'];a=m['actual_logit']
            if not a['available']:
                continue
            vals=' | '.join(f'{m[k]["pooled_auc"]:.6f}' for k in ('actual_logit','refit_logits','taskplane','private_mean','private_moment'))
            lines.append(f'| {names[row["group"]]} | {view} | {a["positives"]}/{a["negatives"]} | '
                f'{a["positive_images"]}/{a["negative_images"]} | {vals} |')
    lines+=['','Counts overlap between diagnostic views; pure-background/localization/duplicate are disjoint '
        'within an image. Read query-image uncertainty and support counts before proposing a detector modification.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':
    main()

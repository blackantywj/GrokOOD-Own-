"""Check unused visual-prototype coordinates in the actual common task plane.

Only two predeclared linear families: existing two logits versus all four
normalized factual task-plane coordinates. Not an end-to-end detector result.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from probe_geometry_private_evidence import decoded_views
from probe_private_proposal_ranking import split_masks,summarize,pooled_interval
from probe_localization_negative_prototype import localization_mask
from probe_loso_prototype_evidence import balanced_weights,fit_probe
from probe_residual_second_moment import unit_rows
from diagnose_prototype_predictions import sha256


def task_coordinates(cache):
    u=np.asarray(cache['task_basis'],dtype=float)
    if u.shape[1]!=4 or not np.allclose(u.T@u,np.eye(4),atol=1e-5,rtol=1e-5):
        raise ValueError('Actual orthonormal four-dimensional task plane required')
    return unit_rows(cache['factual'])@u


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('decoded_report',type=Path)
    args=parser.parse_args()
    source=json.loads(args.decoded_report.read_text())
    assert source['split']=='train only'
    cache_path=Path(source['source_cache']);derived_path=Path(source['derived_cache'])
    assert sha256(cache_path)==source['source_cache_sha256']
    assert sha256(derived_path)==source['derived_cache_sha256']
    cache=dict(np.load(cache_path,allow_pickle=False));decoded=dict(np.load(derived_path,allow_pickle=False))
    plane=task_coordinates(cache);logits=np.asarray(cache['logits'],dtype=float)
    ids=cache['image_id'];groups=cache['group'];rows=[]
    for group in range(4):
        sp,sb,_=split_masks(cache,group,'proposal');sl=localization_mask(cache,group);sn=sb|sl
        wp,wn=balanced_weights(groups[sp],ids[sp],ids[sn])
        ix=np.r_[np.where(sp)[0],np.where(sn)[0]]
        target=np.r_[np.ones(sp.sum()),np.zeros(sn.sum())]
        scores={'actual_logit':logits[:,0]};fits={}
        for name,x in [('refit_logits',logits),('taskplane',plane)]:
            _,scores[name],fits[name]=fit_probe(x[ix],target,np.r_[wp,wn],x)
        views={}
        for view,(p,n) in decoded_views(cache,decoded,group).items():
            metrics={name:summarize(s,p,n,ids) for name,s in scores.items()}
            comparisons={ref:pooled_interval(scores[ref],scores['taskplane'],p,n,ids)
                         for ref in ('actual_logit','refit_logits')}
            views[view]=dict(metrics=metrics,taskplane_vs=comparisons)
        row=dict(group=group,support_images=len(np.unique(ids[sp|sn])),support_positives=int(sp.sum()),
            support_negatives=int(sn.sum()),fits=fits,views=views)
        rows.append(row)
        print(json.dumps(dict(group=group,deltas={v:r['taskplane_vs']['refit_logits'] for v,r in views.items()})),flush=True)
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_taskplane_classifier_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Actual factual512D vector divided by its FULL vector norm, then projected into the actual '
        'four-dimensional U; do not renormalize the projected vector. Existing detector logits are a '
        'two-direction linear readout of this plane up to floating-point arithmetic. Both probes '
        'include an intercept, are fitted on identical support proposals/negative weights and '
        'exclude every query-containing image. Same raw assignment fitting targets, decoded-quality '
        'query strata. Base model/U saw all training groups, so not strict detector OOD. '
        'Bootstrap holds support/base fixed. No test fitting or model updates; AUC is not AP.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        results=rows,caveat=caveat,hashes={str(p.resolve()):sha256(p) for p in [Path(__file__),args.decoded_report,
            cache_path,derived_path,Path(__file__).with_name('probe_geometry_private_evidence.py')]})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Actual common task-plane classifier diagnostic','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Split: train only; car includes SUV.','Command: '+payload['command'],
        f'Images: {source["images"]}; GT: {source["gt"]}.',caveat,'',
        '| Group | Decoded query stratum | Pos/neg RoIs | Pos/neg images | Actual AUC | Refit logits AUC | Task-plane AUC | Plane−refit [95% CI] |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    names={0:'car',1:'van',2:'truck',3:'bus'}
    for row in rows:
        for view,r in row['views'].items():
            m=r['metrics'];d=r['taskplane_vs']['refit_logits'];a=m['taskplane']
            if d is None:
                continue
            vals=' | '.join(f'{m[k]["pooled_auc"]:.6f}' for k in ('actual_logit','refit_logits','taskplane'))
            lines.append(f'| {names[row["group"]]} | {view} | {a["positives"]}/{a["negatives"]} | '
                f'{a["positive_images"]}/{a["negative_images"]} | {vals} | '
                f'{d["delta"]:+.6f} [{d["ci95"][0]:+.6f},{d["ci95"][1]:+.6f}] |')
    lines+=['','Counts repeat across views. More linear capacity guarantees no worse optimized training '
        'cross-entropy only in exact nested coordinates; it does NOT guarantee held-group ranking or AP.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':
    main()

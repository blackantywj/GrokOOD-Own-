"""Can existing private bbox outputs complement common vehicle decisions?

Fits unchanged raw assignment labels on support proposals; evaluates actual
decoded quality on held-group images. Existing deltas are not GT inputs.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from probe_actual_private_transfer import actual_residual
from probe_private_proposal_ranking import split_masks,summarize,pooled_interval
from probe_localization_negative_prototype import localization_mask,contrasts
from probe_loso_prototype_evidence import balanced_weights,fit_probe
from diagnose_prototype_predictions import sha256


def decoded_views(cache,decoded,group):
    ids,k,g=[cache[key] for key in ('image_id','kind','group')]
    held=np.isin(ids,np.unique(ids[(k==0)&(g==group)]))
    # Attribute qualifying detections by the decoded best matching GT.
    candidate=(k==1)&held
    quality=decoded['decoded_iou'];final_group=decoded['decoded_group']
    positive=candidate&(final_group==group)&(quality>=.5)
    # Failed candidates retain original group attribution; no other valid
    # vehicles are labeled background merely because they are another group.
    bad=candidate&(g==group)&(quality<.5)
    background=(k==3)&held&(quality<.5)
    precise=positive&(quality>=.75);loose=positive&(quality<.75)
    return dict(vehicle_vs_background=(positive,background),
        vehicle_vs_mislocalized=(positive,bad),precise_vs_loose=(precise,loose),
        vehicle_vs_both_negatives=(positive,background|bad))


def analyze(cache,decoded):
    r=actual_residual(cache);logits=np.asarray(cache['logits'],dtype=float)
    # Existing normalized bbox coder deltas; signs of movement have no
    # preferred vehicle semantic meaning. No use of GT geometry as input.
    geometry=np.abs(np.asarray(cache['bbox_delta'],dtype=float))
    ids=cache['image_id'];groups=cache['group'];rows=[]
    for group in range(4):
        sp,sb,_=split_masks(cache,group,'proposal')
        sl=localization_mask(cache,group);sn=sb|sl
        evidence=contrasts(r,groups,ids,sp,sb,sl)
        wp,wn=balanced_weights(groups[sp],ids[sp],ids[sn])
        ix=np.r_[np.where(sp)[0],np.where(sn)[0]]
        target=np.r_[np.ones(sp.sum()),np.zeros(sn.sum())]
        scores={'actual_logit':logits[:,0]};fits={}
        designs=dict(refit_logits=logits,background_moment=np.c_[logits,evidence[:,0]],
            geometry=np.c_[logits,geometry],moment_geometry=np.c_[logits,evidence[:,0],geometry])
        for name,x in designs.items():
            _,scores[name],fits[name]=fit_probe(x[ix],target,np.r_[wp,wn],x)
        evaluated={}
        for view,(p,n) in decoded_views(cache,decoded,group).items():
            metrics={name:summarize(s,p,n,ids) for name,s in scores.items()}
            comparisons={method:{ref:pooled_interval(scores[ref],scores[method],p,n,ids)
                for ref in ('actual_logit','refit_logits')}
                for method in ('background_moment','geometry','moment_geometry')}
            evaluated[view]=dict(metrics=metrics,comparisons=comparisons)
        row=dict(group=group,support_positives=int(sp.sum()),support_backgrounds=int(sb.sum()),
            support_mislocalized=int(sl.sum()),support_images=len(np.unique(ids[sp|sn])),fits=fits,views=evaluated)
        rows.append(row)
        print(json.dumps(dict(group=group,geometry_deltas={v:d['comparisons']['geometry']['refit_logits'] for v,d in evaluated.items()})),flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('decoded_report',type=Path)
    args=parser.parse_args()
    decoded_report=args.decoded_report.resolve()
    source=json.loads(decoded_report.read_text())
    assert source['split']=='train only'
    cache_path=Path(source['source_cache']);derived_path=Path(source['derived_cache'])
    assert sha256(cache_path)==source['source_cache_sha256']
    assert sha256(derived_path)==source['derived_cache_sha256']
    rows=analyze(dict(np.load(cache_path,allow_pickle=False)),dict(np.load(derived_path,allow_pickle=False)))
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_geometry_evidence_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Trained best28 cache, image-disjoint held-group probe fits, not strict detector OOD. '
        'All fits use identical original raw-assignment targets and support samples; query quality uses '
        'actual original bbox decoding/clipping and max IoU to all GT. Geometry inputs are ABS actual '
        'predicted bbox deltas, not query GT or IoU. Only observed best-assigned proposals/current pure '
        'backgrounds; not full proposal pool, not NMS or detection AP. Group/image balanced positive '
        'weights and image-balanced negative weights. Conditional query-image bootstrap. '
        'Predeclared geometry-only and moment+geometry controls, no test labels or parameter scan.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        results=rows,caveat=caveat,hashes={str(p.resolve()):sha256(p) for p in [Path(__file__),decoded_report,cache_path,derived_path,
            Path(__file__).with_name('probe_localization_negative_prototype.py'),Path(__file__).with_name('probe_private_proposal_ranking.py')]})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Existing private bbox evidence and decoded quality','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Split: train only; car includes SUV.','Command: '+payload['command'],
        f'Images: {source["images"]}; GT: {source["gt"]}.',caveat,'',
        '| Group | Decoded query stratum | Pos/neg RoIs | Pos/neg images | Actual AUC | Refit AUC | +BG moment | +Geometry | +Moment+geometry |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    names={0:'car',1:'van',2:'truck',3:'bus'}
    for row in rows:
        for view,r in row['views'].items():
            m=r['metrics'];a=m['geometry']
            if not a['available']:
                continue
            vals=' | '.join(f'{m[k]["pooled_auc"]:.6f}' for k in ('actual_logit','refit_logits','background_moment','geometry','moment_geometry'))
            lines.append(f'| {names[row["group"]]} | {view} | {a["positives"]}/{a["negatives"]} | '
                f'{a["positive_images"]}/{a["negative_images"]} | {vals} |')
    lines+=['','Counts repeat across views. Read conditional confidence intervals in the JSON. '
        'Require gains against unchanged logits as well as refits; geometry correction can itself '
        'penalize large but useful box adjustments. No candidate is approved solely on pooled AUC.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':
    main()

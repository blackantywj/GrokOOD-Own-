"""Does a separate mislocalized-vehicle prototype rescue private evidence?

Predeclared train-only control: actual logits, refit logits, +background
moment, +background AND localization-negative moments. Identical support
RoIs and fit weights, no predictor update or test labels.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from probe_actual_private_transfer import actual_residual
from probe_private_proposal_ranking import split_masks,summarize,pooled_interval
from probe_loso_prototype_evidence import balanced_weights,fit_probe
from probe_residual_second_moment import directional_moment,quadratic_scores
from diagnose_prototype_predictions import sha256


def localization_mask(cache, group):
    ids,k,g,iou=[cache[key] for key in ('image_id','kind','group','iou')]
    held=np.isin(ids,np.unique(ids[(k==0)&(g==group)]))
    return (k==1)&(iou<.5)&~held


def contrasts(residual, groups, ids, positive, background, mislocalized):
    if not all(m.any() for m in (positive,background,mislocalized)):
        raise ValueError('Each support stratum must be nonempty')
    wp,wb=balanced_weights(groups[positive],ids[positive],ids[background])
    wl,_=balanced_weights(groups[mislocalized],ids[mislocalized],ids[background])
    fg=directional_moment(residual[positive],wp)
    bg=directional_moment(residual[background],wb)
    loc=directional_moment(residual[mislocalized],wl)
    return np.stack([quadratic_scores(residual,fg-bg),quadratic_scores(residual,fg-loc)],axis=1)


def analyze(cache):
    r=actual_residual(cache);logits=np.asarray(cache['logits'],dtype=float)
    ids=cache['image_id'];groups=cache['group'];rows=[]
    for group in range(4):
        sp,sb,views=split_masks(cache,group,'proposal')
        sl=localization_mask(cache,group)
        assert not (sp&sl).any() and not (sb&sl).any()
        sn=sb|sl
        evidence=contrasts(r,groups,ids,sp,sb,sl)
        wp,wn=balanced_weights(groups[sp],ids[sp],ids[sn])
        ix=np.r_[np.where(sp)[0],np.where(sn)[0]]
        target=np.r_[np.ones(sp.sum()),np.zeros(sn.sum())]
        scores={'actual_logit':logits[:,0]};fits={}
        designs=dict(refit_logits=logits,background_moment=np.c_[logits,evidence[:,0]],
                     both_moments=np.c_[logits,evidence])
        for name,x in designs.items():
            _,scores[name],fits[name]=fit_probe(x[ix],target,np.r_[wp,wn],x)
        # Include all observed negative types in the diagnostic query mixture.
        p,bg=views['vehicle_vs_background'];_,loc=views['vehicle_vs_mislocalized']
        views['vehicle_vs_both_negatives']=(p,bg|loc)
        evaluated={}
        for view,(p,n) in views.items():
            metrics={name:summarize(s,p,n,ids) for name,s in scores.items()}
            improvements={name:pooled_interval(scores[name],scores['both_moments'],p,n,ids)
                          for name in ('actual_logit','refit_logits','background_moment')}
            evaluated[view]=dict(metrics=metrics,both_moments_vs=improvements)
        row=dict(group=group,support_positives=int(sp.sum()),support_backgrounds=int(sb.sum()),
            support_mislocalized=int(sl.sum()),support_images=len(np.unique(ids[sp|sn])),
            support_localization_group_counts={str(int(g)):int((sl&(groups==g)).sum()) for g in np.unique(groups[sl])},
            fits=fits,views=evaluated)
        rows.append(row)
        print(json.dumps(dict(group=group,pooled_deltas={v:d['both_moments_vs']['refit_logits'] for v,d in evaluated.items()})),flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('work_dir',type=Path)
    args=parser.parse_args()
    work=args.work_dir.resolve()
    assert json.loads((work/'protocol_audit.json').read_text())['status']=='completed'
    report_path=Path(json.loads((work/'roi_geometry_report.json').read_text())['json'])
    source=json.loads(report_path.read_text())
    cache_path=work/'polyak_final_roi_geometry.npz'
    assert source['split']=='train only' and sha256(cache_path)==source['hashes'][str(cache_path)]
    rows=analyze(dict(np.load(cache_path,allow_pickle=False)))
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_localization_negative_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Actual proposals; IoU>=.5 foreground, IoU<.5 assigned best proposal localization-negative; '
        'these are raw pre-regression IoUs and not final AP labels. True backgrounds have IoU zero. '
        'All query-group images excluded from every fit. Each fitting family sees the SAME positives '
        'and UNION of background/localization negatives, with group/image-balanced positives and '
        'image-balanced negatives; no chosen mixture weight. Moment estimates separately group-balance '
        'positive/localization GT groups and image-balance pure backgrounds. '
        'Base detector/basis already saw all seen groups: not strict detector OOD. '
        'Query-image bootstrap omits support/representation uncertainty; low-quality cache coverage is limited. '
        'No test labels, model training, threshold change, or hyperparameter search.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        counts=source['counts'],results=rows,caveat=caveat,
        hashes={str(p.resolve()):sha256(p) for p in [Path(__file__),cache_path,report_path,
            Path(__file__).with_name('probe_private_proposal_ranking.py'),Path(__file__).with_name('probe_loso_prototype_evidence.py')]})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Localization-negative prototype: held-group diagnostic','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Split: train only; car includes SUV.','Command: '+payload['command'],
        f'Images: {source["images"]}; GT: {source["gt"]}.',caveat,'',
        '| Group | Query stratum | Pos/neg RoIs | Pos/neg images | Actual AUC | Refit AUC | +BG moment | +Both moments | Both−refit [95% CI] |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    names={0:'car',1:'van',2:'truck',3:'bus'}
    for row in rows:
        for view,r in row['views'].items():
            m=r['metrics'];d=r['both_moments_vs']['refit_logits']
            if d is None:
                continue
            a=m['both_moments'];ci=d['ci95']
            vals=' | '.join(f'{m[k]["pooled_auc"]:.6f}' for k in ('actual_logit','refit_logits','background_moment','both_moments'))
            lines.append(f'| {names[row["group"]]} | {view} | {a["positives"]}/{a["negatives"]} | '
                f'{a["positive_images"]}/{a["negative_images"]} | {vals} | {d["delta"]:+.6f} [{ci[0]:+.6f},{ci[1]:+.6f}] |')
    lines+=['','Counts repeat across views and are not a dataset partition. '
        'A new structure is not justified by gains against pure background alone; '
        'inspect localization negatives, high-IoU ranking, and the unchanged actual logit.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':
    main()

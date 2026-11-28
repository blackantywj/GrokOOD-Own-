"""Train-only transfer: GT versus proposal fitting, pooled and quality ranking.

All query-group images are excluded from every fit. The base detector saw
all seen groups, so this is conditional probe transfer, not detector OOD.
No model update, test labels, regularizer sweep, or new inference rule.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from probe_actual_private_transfer import actual_residual
from probe_loso_prototype_evidence import balanced_weights,fit_probe
from probe_residual_second_moment import directional_moment,quadratic_scores
from probe_private_background_evidence import image_weights,weighted_auc
from analyze_prototype_drift_uncertainty import paired_interval
from diagnose_prototype_predictions import sha256


def split_masks(cache, group, source):
    k,g,ids,iou=[cache[key] for key in ('kind','group','image_id','iou')]
    query_ids=np.unique(ids[(k==0)&(g==group)])
    held=np.isin(ids,query_ids)
    if source=='gt':
        positive=(k==0)&~held
    elif source=='proposal':
        positive=(k==1)&(iou>=.5)&~held
    else:
        raise ValueError('Only GT or actual best-positive proposal fitting')
    negative=(k==3)&~held
    q=(k==1)&(g==group)&held
    views=dict(vehicle_vs_background=(q&(iou>=.5),(k==3)&held),
        vehicle_vs_mislocalized=(q&(iou>=.5),q&(iou<.5)),
        precise_vs_loose=(q&(iou>=.75),q&(iou>=.5)&(iou<.75)))
    assert not set(ids[positive|negative])&set(query_ids)
    return positive,negative,views


def summarize(scores,positive,negative,ids):
    if not positive.any() or not negative.any():
        return dict(available=False,positives=int(positive.sum()),negatives=int(negative.sum()))
    p,n=ids[positive],ids[negative]
    wp,wn=image_weights(p),image_weights(n)
    shared=np.intersect1d(p,n)
    per_image=[weighted_auc(scores[positive&(ids==i)],scores[negative&(ids==i)]) for i in shared]
    return dict(available=True,positives=int(positive.sum()),negatives=int(negative.sum()),
        positive_images=len(np.unique(p)),negative_images=len(np.unique(n)),paired_images=len(shared),
        pooled_auc=weighted_auc(scores[positive],scores[negative],wp,wn),
        within_image_auc=float(np.mean(per_image)) if len(shared) else None,
        within_image_values=per_image,paired_image_ids=shared.tolist())


def pooled_interval(old,new,positive,negative,ids,repetitions=2000):
    """Paired query-image bootstrap; no retraining of support-fitted probes."""
    if not positive.any() or not negative.any():
        return None
    unique=np.unique(ids[positive|negative])
    p,n=ids[positive],ids[negative]
    pi,ni=np.searchsorted(unique,p),np.searchsorted(unique,n)
    wp,wn=image_weights(p),image_weights(n)
    oldp,oldn,newp,newn=old[positive],old[negative],new[positive],new[negative]
    delta=weighted_auc(newp,newn,wp,wn)-weighted_auc(oldp,oldn,wp,wn)
    rng=np.random.default_rng(3407)
    diffs=[]
    for _ in range(repetitions):
        count=np.bincount(rng.integers(len(unique),size=len(unique)),minlength=len(unique))
        a,b=wp*count[pi],wn*count[ni]
        if a.sum() and b.sum():
            diffs.append(weighted_auc(newp,newn,a,b)-weighted_auc(oldp,oldn,a,b))
    return dict(delta=delta,ci95=np.quantile(diffs,[.025,.975]).tolist(),
        valid_repetitions=len(diffs),query_images=len(unique))


def analyze(cache):
    residual=actual_residual(cache)
    logits=np.asarray(cache['logits'],dtype=float)
    ids=cache['image_id']; groups=cache['group']
    rows=[]
    for group in range(4):
        for source in ('gt','proposal'):
            sp,sn,views=split_masks(cache,group,source)
            assert sp.any() and sn.any()
            wp,wn=balanced_weights(groups[sp],ids[sp],ids[sn])
            q=directional_moment(residual[sp],wp)-directional_moment(residual[sn],wn)
            evidence=quadratic_scores(residual,q)
            train=np.r_[np.where(sp)[0],np.where(sn)[0]]
            target=np.r_[np.ones(sp.sum()),np.zeros(sn.sum())]
            scores={'actual_logit':logits[:,0]}; fits={}
            for name,x in [('refit_logits',logits),('moment',np.c_[logits,evidence])]:
                _,scores[name],fits[name]=fit_probe(x[train],target,np.r_[wp,wn],x)
            result={}
            for view,(p,n) in views.items():
                m={name:summarize(s,p,n,ids) for name,s in scores.items()}
                comparisons={}
                for name in ('refit_logits','actual_logit'):
                    comparisons[name]=dict(pooled=pooled_interval(scores[name],scores['moment'],p,n,ids))
                    if m[name].get('paired_images',0):
                        comparisons[name]['within']=paired_interval(m[name]['within_image_values'],m['moment']['within_image_values'])
                result[view]=dict(metrics=m,moment_vs=comparisons)
            row=dict(group=group,fit_source=source,support_positives=int(sp.sum()),
                support_backgrounds=int(sn.sum()),support_images=len(np.unique(ids[sp|sn])),
                fits=fits,views=result)
            rows.append(row)
            print(json.dumps(dict(group=group,source=source,pooled_deltas={v:r['moment_vs']['refit_logits']['pooled'] for v,r in result.items()})),flush=True)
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
    cache=dict(np.load(cache_path,allow_pickle=False))
    rows=analyze(cache)
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_proposal_ranking_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Frozen trained best28 features; base detector and task basis saw all seen groups. '
        'Every query-group-containing image is excluded from moment and logistic fitting. '
        'Raw proposal IoU defines localization strata, not regressed IoU or detection AP. '
        'Only best-assigned proposals per GT are available; low-quality strata are not the full negative pool. '
        'Pooled AUC equalizes images within positive/negative classes; within-image AUC uses only shared images. '
        'Bootstrap resamples query images without refitting support or representations. '
        'No test labels, model update, threshold adjustment or hyperparameter scan.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        counts=source['counts'],results=rows,caveat=caveat,
        hashes={str(p.resolve()):sha256(p) for p in [Path(__file__),cache_path,report_path,
            Path(__file__).with_name('probe_actual_private_transfer.py'),Path(__file__).with_name('probe_loso_prototype_evidence.py')]})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Train-only proposal transfer and quality ranking','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Split: train only; car includes SUV.','Command: '+payload['command'],
        f'Images: {source["images"]}; GT: {source["gt"]}.',caveat,'',
        '| Group | Fit source | Query stratum | Positive / negative RoIs (% GT) | Actual pooled AUC | Refit pooled AUC | +Moment pooled AUC | Delta vs refit [95% CI] |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    names={0:'car',1:'van',2:'truck',3:'bus'}
    for row in rows:
        for view,r in row['views'].items():
            m=r['metrics']; d=r['moment_vs']['refit_logits']['pooled']
            if d is None:
                continue
            a=m['moment'];ci=d['ci95']
            lines.append(f'| {names[row["group"]]} | {row["fit_source"]} | {view} | '
                f'{a["positives"]}/{a["negatives"]} ({a["positives"]/source["gt"]:.2%}/{a["negatives"]/source["gt"]:.2%}) | '
                f'{m["actual_logit"]["pooled_auc"]:.6f} | {m["refit_logits"]["pooled_auc"]:.6f} | '
                f'{a["pooled_auc"]:.6f} | {d["delta"]:+.6f} [{ci[0]:+.6f},{ci[1]:+.6f}] |')
    lines+=['','Positive/negative percentages use4633GT as a reference count, not an exhaustive partition; '
        'background rows can exceed100%. Compare methods within each stratum; AUC is not AP. '
        'Do not use a within-image-only gain as the structure acceptance criterion.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':
    main()

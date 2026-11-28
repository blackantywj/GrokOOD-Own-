"""Image-conditioned visual background evidence, screened on train errors.

Only one predeclared scalar feature is added to the two-logit control. Query
labels never build its background prototype; global prototype/readout fits
exclude every query-group-containing image. No model update or test fitting.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
from diagnose_prototype_predictions import sha256
from probe_actual_detector_errors import masks
from probe_loso_prototype_evidence import balanced_weights,fit_probe
from probe_private_background_evidence import image_weights
from probe_private_proposal_ranking import summarize,pooled_interval


def local_background(unit, vehicle_logits, image_ids, global_background):
    x=np.asarray(unit,dtype=float);score=np.asarray(vehicle_logits,dtype=float)
    ids=np.asarray(image_ids);bg=np.asarray(global_background,dtype=float)
    if (x.ndim!=2 or score.shape!=(len(x),) or ids.shape!=(len(x),) or
            bg.shape!=(x.shape[1],) or not all(np.isfinite(a).all() for a in (x,score,bg))
            or np.linalg.norm(bg)<1e-12):
        raise ValueError('Finite aligned features, logits, IDs and nonzero background required')
    bg=bg/np.linalg.norm(bg)
    result=np.broadcast_to(bg,x.shape).copy();valid=np.zeros(len(x),dtype=bool)
    weight=expit(-score)  # Existing vehicle complement, not a new confidence cutoff.
    for image_id in np.unique(ids):
        index=np.flatnonzero(ids==image_id);w=weight[index]
        vectors=x[index]*w[:,None]
        # Leave the query RoI out of both numerator and denominator.
        numerator=vectors.sum(0)[None,:]-vectors
        mass=w.sum()-w;norm=np.linalg.norm(numerator,axis=1)
        use=(mass>1e-12)&(norm>1e-12)
        result[index[use]]=numerator[use]/norm[use,None]
        valid[index[use]]=True
    return result,valid


def analyze(cache):
    x=np.asarray(cache['factual'],dtype=float);x/=np.linalg.norm(x,axis=1,keepdims=True)
    logits=np.asarray(cache['logits'],dtype=float);ids=cache['image_id'];status=cache['status'][:,0]
    rows=[]
    for group in range(4):
        sp,sn,views=masks(cache,group)
        support_ids=np.unique(ids[sp|sn])
        bgmask=(status==1)&np.isin(ids,support_ids)
        if not sp.any() or not sn.any() or not bgmask.any():
            rows.append(dict(group=group,available=False));continue
        bg=np.average(x[bgmask],axis=0,weights=image_weights(ids[bgmask]));bg/=np.linalg.norm(bg)
        local,valid=local_background(x,logits[:,0],ids,bg)
        contrast=np.einsum('nd,nd->n',x,local-bg)
        wp,wn=balanced_weights(cache['matched_group'][sp,0],ids[sp],ids[sn])
        index=np.r_[np.flatnonzero(sp),np.flatnonzero(sn)]
        target=np.r_[np.ones(sp.sum()),np.zeros(sn.sum())];weight=np.r_[wp,wn]
        scores=dict(actual_logit=logits[:,0]);fits={}
        for name,design in dict(refit_logits=logits,local_contrast=np.c_[logits,contrast]).items():
            _,scores[name],fits[name]=fit_probe(design[index],target,weight,design)
        evaluated={}
        for name,(p,n) in views.items():
            metrics={key:summarize(value,p,n,ids) for key,value in scores.items()}
            comparison=pooled_interval(scores['refit_logits'],scores['local_contrast'],p,n,ids)
            evaluated[name]=dict(metrics=metrics,local_vs_refit=comparison)
        row=dict(group=group,available=True,support_images=len(support_ids),
            support_positive_detections=int(sp.sum()),support_negative_detections=int(sn.sum()),
            global_background_detections=int(bgmask.sum()),global_background_images=len(np.unique(ids[bgmask])),
            local_valid_fraction=float(valid.mean()),local_global_cos_mean=float((local@bg).mean()),
            fits=fits,views=evaluated)
        rows.append(row)
        print(json.dumps(dict(group=group,deltas={k:v['local_vs_refit'] for k,v in evaluated.items()})),flush=True)
    return rows


def main():
    parser=argparse.ArgumentParser();parser.add_argument('work_dir',type=Path);args=parser.parse_args()
    work=args.work_dir.resolve();assert json.loads((work/'protocol_audit.json').read_text())['status']=='completed'
    source_path=Path(json.loads((work/'detector_error_report.json').read_text())['json'])
    source=json.loads(source_path.read_text());assert source['split']=='train only'
    path=Path(source['feature_cache']);assert sha256(path)==source['feature_cache_sha256']
    cache=dict(np.load(path,allow_pickle=False));rows=analyze(cache)
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_local_background_contrast_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Same cached post-NMS detections of the trained reference on TRAIN images. '
        'All query-group-containing images excluded from global prototype and logistic fitting. '
        'Local prototypes use only image RoI features and model vehicle probabilities, leave current RoI out, '
        'and fall back to the support global prototype for empty numerical support. No query GT is used '
        'to choose local background. Detector itself trained on all seen groups. '
        'One predeclared scalar cosine contrast plus original2logits, no weight/rank scan. '
        'Conditional pooled query-image bootstrap with support/readout held fixed; no detector OOD or AP claim. '
        'Current cache covers post-NMS survivors, not every RPN proposal; deployment before NMS would '
        'need a new collection or end-to-end test. Alternate scores do not change original matching/statuses.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        detections=source['detections'],counts=source['counts50'],results=rows,caveat=caveat,
        hashes={str(p.resolve()):sha256(p) for p in (path,source_path,Path(__file__),
            Path(__file__).with_name('probe_actual_detector_errors.py'),
            Path(__file__).with_name('probe_loso_prototype_evidence.py'),
            Path(__file__).with_name('probe_private_proposal_ranking.py'))})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Image-conditioned background contrast evidence','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Command: '+payload['command'],'Split: train only; car includes SUV.',
        f'Images: {source["images"]}; GT: {source["gt"]}; detections: {source["detections"]}.',caveat,'',
        '| Query | Error type | Pos/neg detections | Pos/neg images | Refit AUC | +Local contrast AUC | Delta [conditional95%CI] |',
        '|---|---|---:|---:|---:|---:|---:|']
    names={0:'car',1:'van',2:'truck',3:'bus'}
    for row in rows:
        if not row['available']:continue
        for name,v in row['views'].items():
            a,b=v['metrics']['refit_logits'],v['metrics']['local_contrast'];d=v['local_vs_refit']
            if d is None:continue
            lines.append(f'| {names[row["group"]]} | {name} | {a["positives"]}/{a["negatives"]} | '
                f'{a["positive_images"]}/{a["negative_images"]} | {a["pooled_auc"]:.6f} | {b["pooled_auc"]:.6f} | '
                f'{d["delta"]:+.6f} [{d["ci95"][0]:+.6f}, {d["ci95"][1]:+.6f}] |')
    lines+=['','Error strata overlap across group queries; counts/ratios are not independent samples.',
        'Screening evidence only: do not launch a new detector if the extra contrast merely trades '
        'foreground/background ranking against localization ranking.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines));print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':main()

"""Measure private-normalization coupling on cached real detector errors.

Read-only train-feature diagnostic, not a detector AP estimate or a training
IntraOrth replay. No fitted predictor, test labels, new threshold, or model update.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from diagnose_prototype_predictions import sha256
from probe_actual_detector_errors import masks
from probe_private_proposal_ranking import summarize
from analyze_prototype_drift_uncertainty import paired_interval


def decompose(feature, basis, axis):
    f,u,a=[np.asarray(v,dtype=np.float64) for v in (feature,basis,axis)]
    if not all(np.isfinite(v).all() for v in (f,u,a)):
        raise ValueError('Finite geometry required')
    if not np.allclose(u.T@u,np.eye(u.shape[1]),atol=1e-5,rtol=1e-5):
        raise ValueError('Orthonormal common basis required')
    u=np.linalg.qr(u,mode='reduced')[0]  # Remove only stored FP32 orthogonality roundoff.
    a=a/np.linalg.norm(a)
    if np.linalg.norm(a-u@(u.T@a))>1e-5:raise ValueError('Axis must lie in common space')
    c=(f@u)@u.T;r=f-c
    norm=np.linalg.norm(f,axis=1);cn=np.linalg.norm(c,axis=1)
    if (norm<1e-12).any() or (cn<1e-12).any():raise ValueError('Nonzero features/common components required')
    rho=cn/norm
    margin=(f@a)/norm;directional=(c@a)/cn
    return dict(common=c,private=r,rho=rho,margin=margin,directional=directional,
        private_energy=(r*r).sum(1)/(norm*norm),unit=f/norm[:,None],common_unit=c/cn[:,None],
        identity_error=float(np.abs(margin-rho*directional).max()))


def pair_components(rho, directional, left, right):
    full=rho[left]*directional[left]-rho[right]*directional[right]
    angular=(rho[left]+rho[right])*.5*(directional[left]-directional[right])
    radial=(directional[left]+directional[right])*.5*(rho[left]-rho[right])
    np.testing.assert_allclose(full,angular+radial,atol=1e-12,rtol=1e-10)
    return full,angular,radial


def mnn(unit, groups):
    if len(unit)<2 or len(np.unique(groups))<2:return np.array([],dtype=int),np.array([],dtype=int)
    cross=groups[:,None]!=groups[None,:]
    sim=unit@unit.T;sim[~cross]=-np.inf
    nearest=sim.argmax(1);idx=np.arange(len(unit))
    left=idx[(nearest[nearest]==idx)&(idx<nearest)]
    return left,nearest[left]


def distribution(v):
    v=np.asarray(v,dtype=float)
    return dict(mean=float(v.mean()),median=float(np.median(v)),
        p05=float(np.quantile(v,.05)),p95=float(np.quantile(v,.95))) if len(v) else None


def analyze(cache):
    f=np.asarray(cache['factual'],dtype=float)
    d=decompose(f,cache['task_basis'],cache['offline_axis'])
    scale=float(cache['logit_scale']);text=np.asarray(cache['texts'],dtype=float)[0]
    text=text/np.linalg.norm(text)
    scores=dict(actual_amp=np.asarray(cache['logits'][:,0],dtype=float),
                factual_fp64=scale*(d['unit']@text),
                no_private_norm=scale*(d['common_unit']@text))
    ids=cache['image_id'];status=cache['status'][:,0]
    strata={}
    for value,name in enumerate(('true_positive','pure_background','localization','duplicate')):
        mask=status==value
        strata[name]=dict(detections=int(mask.sum()),images=len(np.unique(ids[mask])),
            fraction_of_detections=float(mask.mean()),private_energy=distribution(d['private_energy'][mask]),
            private_radius_margin_elasticity=distribution(-d['private_energy'][mask]),
            absolute_margin_change=distribution(np.abs(d['margin'][mask]-d['directional'][mask])),
            no_private_logit_change=distribution(scores['no_private_norm'][mask]-scores['factual_fp64'][mask]))
    rows=[]
    for group in range(4):
        _,_,views=masks(cache,group)
        result={}
        for name,(p,n) in views.items():
            measurements={k:summarize(v,p,n,ids) for k,v in scores.items()}
            ref,new=measurements['factual_fp64'],measurements['no_private_norm']
            comparisons={}
            if ref['available'] and new['available']:
                comparisons['pooled_delta']=new['pooled_auc']-ref['pooled_auc']
                if ref['paired_images']:
                    assert ref['paired_image_ids']==new['paired_image_ids']
                    comparisons['within_image_ci']=paired_interval(ref['within_image_values'],new['within_image_values'])
            result[name]=dict(metrics=measurements,change=comparisons)
        rows.append(dict(group=group,views=result))
        print(json.dumps(dict(group=group,pooled_deltas={k:v['change'].get('pooled_delta') for k,v in result.items()})),flush=True)
    # Proxy graph only: deterministic blocks of4 selected images and post-NMS
    # matched TPs, NOT the sampled training proposals/topquality selections.
    all_ids=np.unique(cache['gt_image_id']);all_pairs=[];batch_count=0;zero_count=0
    for start in range(0,len(all_ids),4):
        keep=(status==0)&np.isin(ids,all_ids[start:start+4]);ix=np.flatnonzero(keep)
        left,right=mnn(d['unit'][ix],cache['matched_group'][ix,0])
        batch_count+=1
        if not len(left):zero_count+=1;continue
        all_pairs.extend(zip(ix[left],ix[right]))
    pairs=np.asarray(all_pairs,dtype=int).reshape(-1,2)
    full,angular,radial=pair_components(d['rho'],d['directional'],pairs[:,0],pairs[:,1])
    rms=lambda x:float(np.sqrt(np.mean(x*x)))
    pair_stats=dict(proxy_batches=batch_count,zero_pair_batches=zero_count,pairs=len(pairs),
        full_rms=rms(full),angular_rms=rms(angular),radial_rms=rms(radial),
        radial_to_full_rms=rms(radial)/max(rms(full),1e-12),
        radial_angular_opposite_sign_fraction=float(np.mean(radial*angular<0)),
        mean_cross_term=float(np.mean(2*radial*angular)),
        sum_identity_error=float(np.abs(full-angular-radial).max()),
        caveat='Fixed same MNN graph from four-image blocks of cached post-NMS TPs. '
               'Not actual training batches/positive samplers/topquality selections; no calibrated training loss claim. '
               'RMS components do not add because of the cross term.')
    return dict(strata=strata,ranking=rows,pair_proxy=pair_stats,
                algebra_identity_error=d['identity_error'],
                amp_vs_fp64_logit_abs_difference=distribution(np.abs(scores['actual_amp']-scores['factual_fp64'])))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('work_dir',type=Path);args=parser.parse_args()
    work=args.work_dir.resolve();assert json.loads((work/'protocol_audit.json').read_text())['status']=='completed'
    source_path=Path(json.loads((work/'detector_error_report.json').read_text())['json'])
    source=json.loads(source_path.read_text());assert source['split']=='train only'
    cache_path=Path(source['feature_cache']);assert sha256(cache_path)==source['feature_cache_sha256']
    cache=dict(np.load(cache_path,allow_pickle=False));result=analyze(cache)
    now=datetime.now().astimezone();root=Path(__file__).resolve().parents[1]
    prefix=root/'dataset_stats'/('atr_umod_private_norm_coupling_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Original-score/NMS surviving train detections; frozen trained features. '
        'No fitting, strict detector OOD, new test AP, alternate rematching/NMS, or learning-trajectory evidence. '
        'Queries include the requested true-positive group and errors on group-containing images; errors '
        'can involve other groups. Counterfactual removes ONLY private normalization energy while retaining '
        'the factual common-plane readout. FP64 factual reconstruction is its precision-matched control; '
        'actual AMP logits reported separately. Within-image intervals condition on cached model/detections. '
        'Current direct IntraOrth gradients to private parameters are absent; value coupling is not gradient leakage.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        detections=source['detections'],caveat=caveat,results=result,
        hashes={str(p.resolve()):sha256(p) for p in (Path(__file__),cache_path,source_path,
            Path(__file__).with_name('probe_actual_detector_errors.py'),
            Path(__file__).with_name('probe_private_proposal_ranking.py'))})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Private-normalization coupling on actual detector errors','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Command: '+payload['command'],'Split: train only; car includes SUV.',
        f'Images: {source["images"]}; GT: {source["gt"]}; detections: {source["detections"]}.',caveat,'',
        '| Status | Detections (% all) | Images | Private energy mean / p95 | Absolute axis-margin change mean |',
        '|---|---:|---:|---:|---:|']
    for name,s in result['strata'].items():
        lines.append(f'| {name} | {s["detections"]} ({s["fraction_of_detections"]:.2%}) | {s["images"]} | '
            f'{s["private_energy"]["mean"]:.6f} / {s["private_energy"]["p95"]:.6f} | {s["absolute_margin_change"]["mean"]:.6f} |')
    lines+=['','| TP group | Negative kind | Pos/neg detections | Pos/neg images | Factual FP64 AUC | Remove private normalization AUC | Delta |',
            '|---|---|---:|---:|---:|---:|---:|']
    names={0:'car',1:'van',2:'truck',3:'bus'}
    for row in result['ranking']:
        for view,v in row['views'].items():
            a,b=v['metrics']['factual_fp64'],v['metrics']['no_private_norm']
            if not a['available']:continue
            lines.append(f'| {names[row["group"]]} | {view} | {a["positives"]}/{a["negatives"]} | '
                f'{a["positive_images"]}/{a["negative_images"]} | {a["pooled_auc"]:.6f} | {b["pooled_auc"]:.6f} | '
                f'{v["change"]["pooled_delta"]:+.6f} |')
    lines+=['','## Fixed-pair proxy decomposition','',json.dumps(result['pair_proxy'],indent=2),
        '', 'Counts overlap across query views/images. Value coupling exists algebraically; '
        'whether removing it helps training cannot be inferred from this diagnostic alone.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines));print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':main()

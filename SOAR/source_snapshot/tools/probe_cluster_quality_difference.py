"""Objective-only control: centered expected-quality regression, not CE.

Same13/20fixed columns and support/query clusters as conditional-CE screen.
No refit of vehicle confidence: final scores and detection count stay original.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from probe_cluster_quality_selector import build_clusters
from probe_multimodal_seen_preservation import image_fold
from probe_prototype_bbox_residual import subset,isolated
from diagnose_calibration_train_ap import detection_ap
from diagnose_prototype_predictions import sha256


def fit_difference(clusters,name):
    eligible=[c for c in clusters if c['eligible']]
    if not eligible:raise ValueError('Empty support')
    ids=np.array([c['image_id'] for c in eligible]);gt=np.array([c['target_index'] for c in eligible])
    weights=np.zeros(len(eligible))
    for image in np.unique(ids):
        targets=np.unique(gt[ids==image])
        for target in targets:
            use=(ids==image)&(gt==target)
            weights[use]=1./len(np.unique(ids))/len(targets)/use.sum()
    x=np.concatenate([c['design'][name] for c in eligible])
    y=np.concatenate([c['quality']-c['quality'].mean() for c in eligible])
    w=np.concatenate([np.full(len(c['indices']),weight/len(c['indices'])) for c,weight in zip(eligible,weights)])
    a=np.sqrt(w[:,None])*x;b=np.sqrt(w)*y
    theta,_,rank,s=np.linalg.lstsq(a,b,rcond=None)
    if rank!=x.shape[1]:raise ValueError('Rank-deficient design')
    residual=x@theta-y;normal=x.T@(w*residual)
    np.testing.assert_allclose(normal,0.,atol=1e-9)
    def select(c):return int(np.argmax(c['design'][name]@theta))
    before=np.array([c['quality'][0] for c in eligible]);after=np.array([c['quality'][select(c)] for c in eligible])
    return theta,dict(parameters=len(theta),coefficients=theta.tolist(),condition=float(s[0]/s[-1]),
        support_clusters=len(eligible),support_images=len(np.unique(ids)),support_candidates=len(x),
        weighted_zero_mse=float(w@(y*y)),weighted_fitted_mse=float(w@(residual*residual)),
        support_mean_q_before=float(before.mean()),support_mean_q_after=float(after.mean()),
        support_weighted_q_delta=float(weights@(after-before)))


def select_quality(clusters,theta,name):
    # No log probability offset: predicted conditional q difference itself is
    # the decision quantity. log(original score) IS one of the fixed columns.
    result=[]
    for c in clusters:
        score=c['design'][name]@theta
        if not np.isfinite(score).all():raise ValueError('Nonfinite predicted quality')
        result.append(c['indices'][int(np.argmax(score))])
    return np.asarray(result,dtype=np.int64)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('ce_report',type=Path);args=parser.parse_args()
    source=json.loads(args.ce_report.read_text())
    assert source['split']=='512selected train images'
    for p,h in source['hashes'].items():assert sha256(Path(p))==h
    paths={Path(p).name:Path(p) for p in source['hashes']}
    data=dict(np.load(paths['polyak_final_detector_errors.npz'],allow_pickle=False))
    extra=dict(np.load(paths['polyak_final_consensus.npz'],allow_pickle=False))
    clusters=build_clusters(data,extra);all_ids=np.unique(data['gt_image_id']);folds=image_fold(data['image_id'])
    names=('geometry','prototype');boxes={name:data['boxes'].copy() for name in names};fits=[]
    for fold in (0,1):
        support=[c for c in clusters if folds[c['row']]!=fold];query=[c for c in clusters if folds[c['row']]==fold]
        assert not {c['image_id'] for c in support}&{c['image_id'] for c in query}
        row=dict(fold=fold,fits={})
        for name in names:
            theta,fit=fit_difference(support,name);ix=np.array([c['row'] for c in query])
            selected=select_quality(query,theta,name);boxes[name][ix]=extra['pre_boxes'][selected]
            fit['query_changed']=int(sum(i!=c['winner'] for i,c in zip(selected,query)));row['fits'][name]=fit
        fits.append(row);print('fit',fold,json.dumps(row),flush=True)
    seen={}
    for name,box in dict(original=data['boxes'],**boxes).items():
        view=subset(data,all_ids,box)
        seen[name]=dict(vehicle=detection_ap(view,view['score']),groups={g:isolated(view,g) for g in range(4)})
    loso=[]
    for g in range(4):
        ids=np.unique(data['gt_image_id'][data['gt_group']==g]);qid=set(ids)
        support=[c for c in clusters if c['image_id'] not in qid];query=[c for c in clusters if c['image_id'] in qid]
        assert not {c['image_id'] for c in support}&qid
        row=dict(group=g,fits={},metrics=dict(original=isolated(subset(data,ids,data['boxes']),g)))
        for name in names:
            theta,fit=fit_difference(support,name);corrected=data['boxes'].copy();ix=[c['row'] for c in query]
            corrected[ix]=extra['pre_boxes'][select_quality(query,theta,name)]
            row['fits'][name]=fit;row['metrics'][name]=isolated(subset(data,ids,corrected),g)
        loso.append(row);print('LOSO',g,json.dumps(row['metrics']),flush=True)
    now=datetime.now().astimezone();prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_cluster_quality_difference_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Same TRAIN candidate cache/features/folds as CE screen, no detector training or test use. '
        'Only selector objective changes: regress q_i−mean_cluster(q) using centered features, '
        'weighted least squares, exact full-rank solution. Equal image/GT/cluster/candidate weights. '
        'Final vehicle confidence untouched; select one original candidate by predicted relative '
        'quality, retain original NMS cluster count. No re-NMS, extra cutoff, shrinkage or scan. '
        'Targets q are mean10IoU-threshold successes for winner-nearest training GT. Same eligible '
        'clusters as CE; background/targetless clusters excluded from fitting but included at query. '
        'Model/bases already saw these training groups, so image/LOSO holdout applies only to this '
        'selector. Conditional expected q optimality of unrestricted squared loss does not imply '
        'finite-linear predictor accuracy or guarantee AP. New GT rematching performed for AP1500.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split=source['split'],images=source['images'],gt=source['gt'],
        counts=source['counts'],crossfits=fits,seen=seen,loso=loso,caveat=caveat,
        source_ce_report=str(args.ce_report.resolve()),hashes={str(p):sha256(p) for p in (args.ce_report.resolve(),Path(__file__))})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Relative-quality objective control','', 'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],
        'Annotation: '+payload['annotation'],'Command: '+payload['command'],'Split: '+payload['split'],caveat,
        f'Images: {payload["images"]}; GT: {payload["gt"]}.','',
        '| Crossfit method | AP1500 | AP50 | AP75 |','|---|---:|---:|---:|']
    for name in ('original',*names):
        m=seen[name]['vehicle'];lines.append(f'| {name} | {m["map"]:.6f} | {m["ap50"]:.6f} | {m["ap75"]:.6f} |')
    lines+=['','| Group | GT (% total) | Images (% selected) | Seen raw / geometry / prototype AP | LOSO raw / geometry / prototype AP |',
        '|---|---:|---:|---:|---:|']
    for g,name in enumerate(('car','van','truck','bus')):
        c=source['counts'][str(g)]
        a=' / '.join(f'{seen[k]["groups"][g]["map"]:.6f}' for k in ('original',*names))
        b=' / '.join(f'{loso[g]["metrics"][k]["map"]:.6f}' for k in ('original',*names))
        lines.append(f'| {name} | {c["gt"]} ({c["gt"]/payload["gt"]:.2%}) | {c["images"]} ({c["images"]/payload["images"]:.2%}) | {a} | {b} |')
    lines+=['','car includes SUV. Group images overlap. Conditional train diagnostics only; no new test result.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines));print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':main()

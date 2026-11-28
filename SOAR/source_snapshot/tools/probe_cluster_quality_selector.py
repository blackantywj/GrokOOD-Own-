"""TRAIN-only image/group-held-out selection inside original NMS clusters.

Keep original vehicle scores and detection count. Select an EXISTING box;
no coordinate averaging, new NMS threshold, test fitting or detector update.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
import torch
from mmcv import Config
from mmdet.core import bbox_overlaps
from diagnose_prototype_predictions import sha256
from diagnose_calibration_train_ap import detection_ap
from probe_prototype_bbox_residual import isolated, subset
from probe_multimodal_seen_preservation import image_fold


def centered_cluster_features(boxes, scores, delta, common, private_even):
    """No GT/class/domain input. Coordinate translation/scale independent.

    13geometry columns: log score,4relative geometry, their4squares,4bbox deltas.
    Prototype arm adds4common and3private-even coordinates. Within-cluster
    centering removes additive cluster constants, not arbitrary style effects.
    """
    boxes,scores,delta,common,private_even=[np.asarray(a,dtype=float) for a in (boxes,scores,delta,common,private_even)]
    n=len(scores)
    if boxes.shape!=(n,4) or delta.shape!=(n,4) or common.shape!=(n,4) or private_even.shape!=(n,3):
        raise ValueError('Aligned candidate box/feature arrays required')
    if not n or (scores<=0).any() or (scores>1).any() or not all(np.isfinite(v).all() for v in (boxes,scores,delta,common,private_even)):
        raise ValueError('Finite candidates with original positive scores required')
    w=scores/scores.sum();mean=w@boxes
    size=np.maximum(boxes[:,2:]-boxes[:,:2],1e-12)
    reference_size=np.maximum(mean[2:]-mean[:2],1e-12)
    centers=(boxes[:,2:]+boxes[:,:2])/2;reference_center=(mean[2:]+mean[:2])/2
    relative=np.c_[(centers-reference_center)/reference_size,np.log(size/reference_size)]
    geometry=np.c_[np.log(scores),relative,relative**2,delta]
    full=np.c_[geometry,common,private_even]
    return dict(geometry=geometry-geometry.mean(0),prototype=full-full.mean(0))


def choice_objective(theta, design, offset, target, starts, row_cluster, cluster_weights):
    """Conditional multinomial cross entropy, convex in fixed linear theta."""
    score=offset+design@theta
    maximum=np.maximum.reduceat(score,starts)
    shifted=score-maximum[row_cluster]
    exp=np.exp(shifted);normalizer=np.add.reduceat(exp,starts)
    log_prob=shifted-np.log(normalizer[row_cluster])
    probabilities=exp/normalizer[row_cluster]
    weight=cluster_weights[row_cluster]
    value=-np.sum(weight*target*log_prob)
    gradient=design.T@(weight*(probabilities-target))
    return float(value),gradient


def fit_choice(clusters, design_name):
    """Fit one fixed conditional model; no ridge, temperature or weight scan."""
    eligible=[c for c in clusters if c['eligible']]
    if not eligible:raise ValueError('No informative GT-associated support clusters')
    # One image, then one target GT, then one cluster per target gets one vote.
    image_ids=np.array([c['image_id'] for c in eligible])
    target_ids=np.array([c['target_index'] for c in eligible])
    weights=np.zeros(len(eligible))
    for image in np.unique(image_ids):
        local=image_ids==image;targets=np.unique(target_ids[local])
        for target in targets:
            use=local&(target_ids==target)
            weights[use]=1./len(np.unique(image_ids))/len(targets)/use.sum()
    sizes=np.array([len(c['indices']) for c in eligible]);starts=np.r_[0,np.cumsum(sizes)[:-1]]
    row_cluster=np.repeat(np.arange(len(sizes)),sizes)
    x=np.concatenate([c['design'][design_name] for c in eligible])
    offset=np.concatenate([np.log(c['scores']) for c in eligible])
    targets=np.concatenate([c['quality']/c['quality'].sum() for c in eligible])
    # Full-rank invertible support-only coordinate conditioning. No added prior.
    observation_weight=np.repeat(weights/sizes,sizes)
    _,singular,vt=np.linalg.svd(np.sqrt(observation_weight[:,None])*x,full_matrices=False)
    if len(singular)!=x.shape[1] or singular[-1]<=singular[0]*max(x.shape)*np.finfo(float).eps:
        raise ValueError('Rank-deficient conditional design; no silent feature pruning')
    transform=vt.T/singular
    conditioned=x@transform
    args=(conditioned,offset,targets,starts,row_cluster,weights)
    result=minimize(choice_objective,np.zeros(x.shape[1]),args=args,jac=True,method='L-BFGS-B',
        options=dict(maxiter=2000,gtol=1e-8,ftol=1e-12))
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError('Conditional fit failed: '+result.message)
    theta=transform@result.x
    zero_loss=choice_objective(np.zeros(len(theta)),x,offset,targets,starts,row_cluster,weights)[0]
    return theta,dict(parameters=len(theta),coefficients=theta.tolist(),iterations=int(result.nit),
        grad_norm=float(np.linalg.norm(result.jac)),condition=float(singular[0]/singular[-1]),
        original_conditional_ce=zero_loss,fitted_conditional_ce=float(result.fun),
        support_images=len(np.unique(image_ids)),support_clusters=len(eligible),support_candidates=len(x))


def select_indices(clusters, theta, design_name):
    selected=[]
    for c in clusters:
        score=np.log(c['scores'])+c['design'][design_name]@theta
        if not np.isfinite(score).all():raise ValueError('Nonfinite selector')
        # Winner is deliberately first, preserving original-NMS ties at zero.
        selected.append(int(c['indices'][int(np.argmax(score))]))
    return np.asarray(selected,dtype=np.int64)


def build_clusters(data,extra):
    """Inference designs are made before accessing any target/GT statistic."""
    clusters=[]
    for image in np.unique(data['image_id']):
        rows=np.flatnonzero(data['image_id']==image)
        pre=np.flatnonzero(extra['pre_image_id']==image)
        ownership=extra['owner'][pre]
        boxes=extra['pre_boxes'][pre];scores=extra['pre_scores'][pre]
        local=[]
        for number,row in enumerate(rows):
            voters=np.flatnonzero(ownership==number)
            winner=int(data['proposal_index'][row]);assert winner in voters
            # Put original winner first WITHOUT sorting by any GT value.
            voters=np.r_[winner,voters[voters!=winner]]
            indices=pre[voters]
            np.testing.assert_array_equal(boxes[winner],data['boxes'][row])
            assert scores[winner]==data['score'][row] and (scores[winner]>=scores[voters]).all()
            design=centered_cluster_features(boxes[voters],scores[voters],extra['pre_delta'][indices],
                extra['pre_common'][indices],extra['pre_private_even'][indices])
            local.append(dict(row=int(row),image_id=int(image),indices=indices,scores=scores[voters].astype(float),
                              design=design,winner=int(pre[winner]),local_voters=voters))
        # Training labels ONLY. Associate to nearest GT of ORIGINAL winner,
        # including mislocalized/duplicate winners; skip targetless clusters.
        gt=data['gt_image_id']==image;gt_boxes=data['gt_boxes'][gt];groups=data['gt_group'][gt]
        overlap=bbox_overlaps(torch.from_numpy(boxes),torch.from_numpy(gt_boxes)).numpy()
        for c in local:
            voters=c.pop('local_voters');winner=voters[0]
            target=int(overlap[winner].argmax());winner_iou=float(overlap[winner,target])
            quality=(overlap[voters,target,None]>=np.arange(50,100,5)[None,:]/100).mean(1)
            c.update(target_index=target,target_group=int(groups[target]),quality=quality,
                winner_iou=winner_iou,eligible=bool(winner_iou>0 and quality.sum()>0 and len(voters)>1),
                oracle_iou=float(overlap[voters,target].max()))
        clusters.extend(local)
    clusters.sort(key=lambda c:c['row'])
    assert [c['row'] for c in clusters]==list(range(len(data['boxes'])))
    return clusters


def evaluate_selection(data,extra,clusters,theta,name,query_images):
    chosen=select_indices(clusters,theta,name)
    boxes=data['boxes'].copy()
    rows=np.array([c['row'] for c in clusters])
    boxes[rows]=extra['pre_boxes'][chosen]
    view=subset(data,query_images,boxes)
    return view,dict(clusters=len(clusters),changed=int(sum(i!=c['winner'] for i,c in zip(chosen,clusters))),
        mean_coordinate_change=float(np.abs(boxes[rows]-data['boxes'][rows]).mean()))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('work_dir',type=Path);args=parser.parse_args()
    work=args.work_dir.resolve();assert json.loads((work/'protocol_audit.json').read_text())['status']=='completed'
    source=json.loads((work/'consensus_train_screen.json').read_text())
    path,extra_path=[Path(source[k]) for k in ('cache','consensus_cache')]
    assert sha256(path)==source['cache_sha256'] and sha256(extra_path)==source['consensus_cache_sha256']
    data,extra=[dict(np.load(p,allow_pickle=False)) for p in (path,extra_path)]
    clusters=build_clusters(data,extra);all_ids=np.unique(data['gt_image_id'])
    zero=select_indices(clusters,np.zeros(13),'geometry')
    np.testing.assert_array_equal(extra['pre_boxes'][zero],data['boxes'])
    methods=('geometry','prototype');folds=image_fold(data['image_id'])
    cross_boxes={name:data['boxes'].copy() for name in methods};crossfits=[]
    for fold in (0,1):
        support=[c for c in clusters if folds[c['row']]!=fold]
        query=[c for c in clusters if folds[c['row']]==fold]
        assert not {c['image_id'] for c in support}&{c['image_id'] for c in query}
        row=dict(fold=fold,fits={},changes={})
        for name in methods:
            theta,report=fit_choice(support,name)
            chosen=select_indices(query,theta,name);ix=np.array([c['row'] for c in query])
            cross_boxes[name][ix]=extra['pre_boxes'][chosen]
            row['fits'][name]=report
            row['changes'][name]=dict(clusters=len(query),changed=int(sum(i!=c['winner'] for i,c in zip(chosen,query))))
        crossfits.append(row);print('crossfit',fold,json.dumps(row),flush=True)
    seen={}
    for name,boxes in dict(original=data['boxes'],**cross_boxes).items():
        view=subset(data,all_ids,boxes)
        seen[name]=dict(vehicle=detection_ap(view,view['score']),groups={g:isolated(view,g) for g in range(4)})
    loso=[]
    for group in range(4):
        query_ids=np.unique(data['gt_image_id'][data['gt_group']==group]);query_set=set(query_ids)
        support=[c for c in clusters if c['image_id'] not in query_set]
        query=[c for c in clusters if c['image_id'] in query_set]
        assert not {c['image_id'] for c in support}&query_set
        row=dict(group=group,query_images=len(query_ids),support_images=len({c['image_id'] for c in support}),
            fits={},changes={},metrics=dict(original=isolated(subset(data,query_ids,data['boxes']),group)))
        for name in methods:
            theta,report=fit_choice(support,name)
            view,changes=evaluate_selection(data,extra,query,theta,name,query_ids)
            row['fits'][name]=report;row['changes'][name]=changes;row['metrics'][name]=isolated(view,group)
        loso.append(row);print('LOSO',group,json.dumps(row['metrics']),flush=True)
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_cluster_selector_'+now.strftime('%Y%m%d_%H%M%S'))
    cfg=Config.fromfile(str(work/'slip-rs_convnext-l_vehicle_freight_consensusprobe_polyak_e1_20261009.py'))
    caveat=('TRAIN conditional readout screen; detector and existing prototype bases saw all train groups. '
        'No test labels or detector update. Fixed image folds and whole-group-image exclusions. '
        'Original NMS clusters, winner score and count retained. Select one existing decoded box; '
        'no averaging/new cutoff/re-NMS. Candidate score is log(original probability)+linear centered '
        'features; original score remains FINAL detection score. Geometry control13columns; prototype '
        'adds4common/3private-even coordinates. Centering removes additive cluster constants only. '
        'Targets use mean10IoU-threshold success (.50:.05:.95) to original winner nearest GT, normalized '
        'within cluster. Fit clusters need winner overlap>0, nonzero quality mass and >1candidate. '
        'All query clusters including background are predicted. Equal image/GT/cluster votes; no new '
        'temperature/ridge/loss weight. Support-only invertible conditioning. This is an extra learned '
        'selection method, not the original neural optimizer. New GT rematching for actual AP1500; '
        'subtype AP ignores other-subtype overlap, retains real BG, not additive vehicle AP. '
        'A frozen convex optimum cannot guarantee joint-training or OOD AP gains.')
    counts={g:dict(gt=int((data['gt_group']==g).sum()),images=len(np.unique(data['gt_image_id'][data['gt_group']==g])),
        fit_clusters=sum(c['eligible'] and c['target_group']==g for c in clusters)) for g in range(4)}
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=cfg.data.train.img_prefix,
        annotation=cfg.data.train.ann_file,split='512selected train images',images=len(all_ids),gt=len(data['gt_group']),
        candidates=int(sum(len(c['indices']) for c in clusters)),clusters=len(clusters),counts=counts,
        crossfits=crossfits,seen=seen,loso=loso,caveat=caveat,
        hashes={str(p):sha256(p) for p in (path,extra_path,Path(cfg.data.train.ann_file),Path(__file__))})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Conditional cluster quality selector','', 'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],
        'Annotation: '+payload['annotation'],'Command: '+payload['command'],'Split: '+payload['split'],caveat,
        f'Images: {len(all_ids)}; GT: {payload["gt"]}; clusters: {len(clusters)}; candidates: {payload["candidates"]}.','',
        '| Crossfit method | Vehicle AP1500 | AP50 | AP75 |','|---|---:|---:|---:|']
    for name in ('original',*methods):
        m=seen[name]['vehicle'];lines.append(f'| {name} | {m["map"]:.6f} | {m["ap50"]:.6f} | {m["ap75"]:.6f} |')
    lines+=['','| Group | GT (% total) | Images (% selected) | Eligible clusters | Seen raw / geometry / prototype AP | LOSO raw / geometry / prototype AP |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for g,label in enumerate(('car','van','truck','bus')):
        c=counts[g];a=' / '.join(f'{seen[k]["groups"][g]["map"]:.6f}' for k in ('original',*methods))
        b=' / '.join(f'{loso[g]["metrics"][k]["map"]:.6f}' for k in ('original',*methods))
        lines.append(f'| {label} | {c["gt"]} ({c["gt"]/payload["gt"]:.2%}) | {c["images"]} ({c["images"]/len(all_ids):.2%}) | {c["fit_clusters"]} | {a} | {b} |')
    lines+=['','car includes SUV. Group image counts overlap. All metrics here are train-only conditional screens, not test results.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines));print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':main()

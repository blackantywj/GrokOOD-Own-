"""Train-only conditional geometry diagnostic, not a changed detector.

Fit existing L1 encoded-box residual with/without current prototype coordinates.
All detections keep their ORIGINAL scores and original post-NMS membership.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linprog
from scipy import sparse
import torch
from mmcv import Config
from mmdet.core import bbox_overlaps
from mmdet.core.bbox.coder.delta_xywh_bbox_coder import DeltaXYWHBBoxCoder
from probe_multimodal_seen_preservation import image_fold
from diagnose_calibration_train_ap import detection_ap
from analyze_common_private_subtypes import isolated_fast
from diagnose_prototype_predictions import sha256


def fit_l1_residual(design, residual, query):
    """Exact convex L1 with free coefficients, no ridge/rank/weight search."""
    x = np.c_[np.asarray(design, dtype=float), np.ones(len(design))]
    q = np.c_[np.asarray(query, dtype=float), np.ones(len(query))]
    target = np.asarray(residual, dtype=float)
    if target.shape != (len(x), 4) or not np.isfinite(x).all() or not np.isfinite(target).all():
        raise ValueError('Finite Nx4 regression residuals required')
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    if len(s) != x.shape[1] or s[-1] <= s[0]*max(x.shape)*np.finfo(float).eps:
        raise ValueError('Rank-deficient design; no silently removed feature')
    transform = vt.T/s
    z = x @ transform
    n, p = z.shape
    ident = sparse.eye(n, format='csc')
    constraints = sparse.vstack([sparse.hstack([sparse.csc_matrix(z), -ident]),
                                 sparse.hstack([-sparse.csc_matrix(z), -ident])], format='csc')
    objective = np.r_[np.zeros(p), np.full(n, 1./n)]
    coefficients, solvers = [], []
    for k in range(4):
        fit = linprog(objective, A_ub=constraints, b_ub=np.r_[target[:, k], -target[:, k]],
            bounds=[(None, None)]*p + [(0., None)]*n, method='highs')
        if not fit.success or not np.isfinite(fit.x).all():
            raise RuntimeError('L1 solver failed: '+fit.message)
        theta = transform @ fit.x[:p]
        np.testing.assert_allclose(np.abs(x@theta-target[:, k]).mean(), fit.fun, atol=1e-6)
        coefficients.append(theta); solvers.append(dict(iterations=int(fit.nit), objective=float(fit.fun)))
    coefficients = np.stack(coefficients, 1)
    pred = q @ coefficients
    if not np.isfinite(pred).all():
        raise ValueError('Nonfinite corrected deltas')
    return pred, dict(parameters=int(coefficients.size), coefficients=coefficients.tolist(),
        condition=float(s[0]/s[-1]), solvers=solvers,
        train_mean_l1_before=float(np.abs(target).mean()),
        train_mean_l1_after=float(np.abs(x@coefficients-target).mean()))


def designs(data):
    p, c, factual = [np.asarray(data[key], dtype=float) for key in ('private_raw','common_raw','factual')]
    u, b = np.asarray(data['task_basis'], dtype=float), np.asarray(data['private_basis'], dtype=float)
    norm = np.maximum(np.linalg.norm(factual, axis=1, keepdims=True), 1e-12)
    common = (c@u)/norm
    private = p-(p@u)@u.T
    even = np.abs(private@b)/norm
    delta = np.asarray(data['bbox_delta'], dtype=float)
    return dict(delta_only=delta, prototype_conditioned=np.c_[delta, common, even])


def raw_targets(data, coder):
    targets = np.empty_like(data['bbox_delta']); positive = np.zeros(len(targets), dtype=bool)
    assigned_groups = np.full(len(targets), -1, dtype=int)
    for image_id in np.unique(data['image_id']):
        rows = data['image_id']==image_id; gt = data['gt_image_id']==image_id
        raw = torch.as_tensor(data['raw_boxes'][rows]).float()
        boxes = torch.as_tensor(data['gt_boxes'][gt]).float()
        overlap = bbox_overlaps(raw, boxes)
        best, assignment = overlap.max(1)
        np.testing.assert_allclose(best.numpy(), data['raw_iou'][rows], atol=2e-6, rtol=2e-6)
        targets[rows] = coder.encode(raw, boxes[assignment]).numpy()
        positive[rows] = best.numpy() >= .5
        assigned_groups[rows] = data['gt_group'][gt][assignment.numpy()]
    return targets, positive, assigned_groups


def decode(data, delta, coder, image_shapes, device='cpu'):
    result = np.empty_like(data['boxes'])
    for image_id in np.unique(data['image_id']):
        rows = data['image_id']==image_id
        result[rows] = coder.decode(torch.as_tensor(data['raw_boxes'][rows],device=device).float(),
            torch.as_tensor(delta[rows],device=device).float(), max_shape=image_shapes[int(image_id)]).cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite boxes')
    return result


def subset(data, images, boxes):
    rows = np.isin(data['image_id'], images); gt = np.isin(data['gt_image_id'], images)
    return dict(image_id=data['image_id'][rows], boxes=boxes[rows], score=data['score'][rows],
                gt_image_id=data['gt_image_id'][gt], gt_boxes=data['gt_boxes'][gt], gt_group=data['gt_group'][gt])


def isolated(data, group):
    def xywh(box):
        x1,y1,x2,y2 = map(float,box)
        return [x1,y1,x2-x1,y2-y1]
    records = [dict(image_id=int(i), bbox=xywh(b), subtype=int(g))
        for i,b,g in zip(data['gt_image_id'],data['gt_boxes'],data['gt_group'])]
    predictions = {int(i):[] for i in np.unique(data['gt_image_id'])}
    for i,b,s in zip(data['image_id'],data['boxes'],data['score']):
        predictions[int(i)].append((xywh(b),float(s)))
    return isolated_fast(records, predictions, group)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('work_dir',type=Path);args=parser.parse_args()
    work=args.work_dir.resolve(); audit=json.loads((work/'protocol_audit.json').read_text())
    assert audit['status']=='completed'
    fit_report=json.loads((work/'polyak_final_calibration.json').read_text())
    path=Path(fit_report['cache']); data=dict(np.load(path,allow_pickle=False))
    cfg=Config.fromfile(str(work/'slip-rs_convnext-l_vehicle_freight_finalcalibration_polyak_e1_20261009.py'))
    assert cfg.model.roi_head.bbox_head.loss_bbox.type=='L1Loss'
    coder=DeltaXYWHBBoxCoder(**{k:v for k,v in cfg.model.roi_head.bbox_head.bbox_coder.items() if k!='type'})
    from PIL import Image
    from mmcv.image.geometric import rescale_size
    annotation=json.loads(Path(cfg.data.train.ann_file).read_text())
    infos={int(i['id']):i for i in annotation['images']}
    resize=next(tuple(s['img_scale']) for s in cfg.data.train.pipeline if s['type']=='Resize')
    shapes={}
    for i in np.unique(data['gt_image_id']):
        info=infos[int(i)]
        with Image.open(Path(cfg.data.train.img_prefix)/info['file_name']) as im:
            size=im.size
        assert size==(info['width'],info['height'])
        w,h=rescale_size(size,resize)
        shapes[int(i)]=(h,w)
    # Match the collection device: CPU/CUDA exp differ by up to one image-
    # coordinate ULP here. Do not silently call that exact decoder parity.
    assert torch.cuda.is_available(), 'CUDA required for exact original decoder parity'
    rebuilt=decode(data,data['bbox_delta'],coder,shapes,device='cuda')
    np.testing.assert_array_equal(rebuilt,data['boxes'])
    target,positive,groups=raw_targets(data,coder)
    residual=target-data['bbox_delta']; feature=designs(data)
    all_ids=np.unique(data['gt_image_id']); folds=image_fold(data['image_id'])
    corrected={name:np.zeros_like(data['bbox_delta']) for name in feature}
    crossfits=[]
    for fold in (0,1):
        query=folds==fold; support=~query & positive
        row=dict(query_fold=fold,support_images=len(np.unique(data['image_id'][support])),support_positive=int(support.sum()),fits={})
        for name,x in feature.items():
            pred,fit=fit_l1_residual(x[support],residual[support],x[query])
            corrected[name][query]=data['bbox_delta'][query]+pred
            fit['query_positive_l1_after']=float(np.abs(target[query & positive]-corrected[name][query & positive]).mean())
            row['fits'][name]=fit
        crossfits.append(row)
        print('image_fold',fold,flush=True)
    cross_boxes={name:decode(data,delta,coder,shapes,device='cuda') for name,delta in corrected.items()}
    cross_boxes['original']=data['boxes']
    seen={}
    for name,boxes in cross_boxes.items():
        view=subset(data,all_ids,boxes)
        seen[name]=dict(vehicle=detection_ap(view,view['score']),groups={g:isolated(view,g) for g in range(4)})
    loso=[]
    for group in range(4):
        query_ids=np.unique(data['gt_image_id'][data['gt_group']==group])
        query=np.isin(data['image_id'],query_ids);support=~query & positive
        assert not set(data['image_id'][support]) & set(query_ids)
        row=dict(group=group,query_images=len(query_ids),support_images=len(np.unique(data['image_id'][support])),
            support_positive=int(support.sum()),fits={},metrics={})
        row['metrics']['original']=isolated(subset(data,query_ids,data['boxes']),group)
        for name,x in feature.items():
            pred,fit=fit_l1_residual(x[support],residual[support],x[query])
            delta=data['bbox_delta'].copy();delta[query]+=pred
            boxes=decode(data,delta,coder,shapes,device='cuda')
            row['fits'][name]=fit
            row['metrics'][name]=isolated(subset(data,query_ids,boxes),group)
        loso.append(row)
        print('loso',group,json.dumps(row['metrics']),flush=True)
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_bbox_residual_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Frozen TRAIN post-NMS cache, not a model or final AP claim. Same score/candidate membership; '
        'boxes alone change and GT rematching reruns. No re-NMS: this is a post-NMS refinement screen, '
        'not a pre-NMS detector replay. Two fixed image folds and four leave-group-image-out fits. '
        'Detector and existing fixed bases saw all training groups: only readout fitting is held out. '
        'Raw assignment replays IoU>=.5 without injected GT/full sampler. Uniform positive L1 matches '
        'loss type, not sampled training distribution. Encoded residual uses original bbox coder; '
        'image clipping reconstructed from verified image headers. Original boxes reproduce exactly. '
        'Free L1 optima found by LP, no ridge/weight/temperature scan; conditioning is invertible. '
        'delta-only controls generic bias; prototype-conditioned adds4common and3private-even normalized '
        'coordinates. Query GT never enters regression prediction. Isolated subtype AP ignores '
        'other-subtype overlaps, retains real BG. Different groups are not an additive AP decomposition.')
    counts={g:dict(gt=int((data['gt_group']==g).sum()),images=len(np.unique(data['gt_image_id'][data['gt_group']==g])),
        positive_rois=int((positive & (groups==g)).sum())) for g in range(4)}
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=cfg.data.train.img_prefix,
        annotation=cfg.data.train.ann_file,split='512 selected train images',images=len(all_ids),
        gt=len(data['gt_boxes']),detections=len(data['boxes']),positives=int(positive.sum()),counts=counts,
        crossfits=crossfits,seen=seen,loso=loso,caveat=caveat,
        hashes={str(p):sha256(p) for p in (path,Path(cfg.data.train.ann_file),Path(__file__))})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Prototype-conditioned bbox residual screen','', 'Date: '+payload['date'],
        'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],'Command: '+payload['command'],
        'Split: '+payload['split'],caveat,
        f'Images: {len(all_ids)}; GT: {payload["gt"]}; detections: {payload["detections"]}; raw positives: {positive.sum()}.','',
        '| Method | Crossfit vehicle AP1500 | AP50 | AP75 |','|---|---:|---:|---:|']
    for name in ('original','delta_only','prototype_conditioned'):
        m=seen[name]['vehicle'];lines.append(f'| {name} | {m["map"]:.6f} | {m["ap50"]:.6f} | {m["ap75"]:.6f} |')
    lines+=['','| Group | GT (% total) | Images (% selected) | Raw positive RoIs | Seen raw / delta / proto AP | LOSO raw / delta / proto AP |',
            '|---|---:|---:|---:|---:|---:|']
    for g,name in enumerate(('car','van','truck','bus')):
        c=counts[g];s=' / '.join(f'{seen[k]["groups"][g]["map"]:.6f}' for k in ('original','delta_only','prototype_conditioned'))
        l=' / '.join(f'{loso[g]["metrics"][k]["map"]:.6f}' for k in ('original','delta_only','prototype_conditioned'))
        lines.append(f'| {name} | {c["gt"]} ({c["gt"]/payload["gt"]:.2%}) | {c["images"]} ({c["images"]/len(all_ids):.2%}) | {c["positive_rois"]} | {s} | {l} |')
    lines+=['','car includes SUV. Group image counts overlap. No test evaluation or detector update.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines));print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':main()

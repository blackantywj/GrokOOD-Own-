"""Train-only explanation of a fixed proposal-vote estimator, no fitting.

Jensen improves over the weighted AVERAGE voter error, not necessarily over
the original highest-score NMS winner. Quantify that distinction explicitly.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
import torch
from mmcv import Config
from mmdet.core import bbox_overlaps
from diagnose_prototype_predictions import sha256


def squared_error_decomposition(errors, weights, winner_error):
    errors=np.asarray(errors,dtype=float);weights=np.asarray(weights,dtype=float)
    if errors.ndim!=2 or errors.shape[1]!=4 or weights.shape!=(len(errors),):
        raise ValueError('Aligned corner errors and weights required')
    if not len(errors) or not np.isfinite(errors).all() or (weights<=0).any():
        raise ValueError('Finite errors with positive probability weights required')
    weights=weights/weights.sum()
    mean=np.sum(weights[:,None]*errors,axis=0)
    voted=float(np.mean(mean**2)); average=float(weights@np.mean(errors**2,axis=1))
    scatter=float(weights@np.mean((errors-mean)**2,axis=1))
    np.testing.assert_allclose(average,voted+scatter,atol=1e-12,rtol=1e-10)
    return dict(winner_mse=float(np.mean(np.asarray(winner_error)**2)),
        voted_mse=voted,average_voter_mse=average,scatter=scatter)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('work_dir',type=Path);args=parser.parse_args()
    work=args.work_dir.resolve();audit=json.loads((work/'protocol_audit.json').read_text())
    assert audit['status']=='completed'
    screen=json.loads((work/'consensus_train_screen.json').read_text())
    path,extra_path=Path(screen['cache']),Path(screen['consensus_cache'])
    assert sha256(path)==screen['cache_sha256'] and sha256(extra_path)==screen['consensus_cache_sha256']
    data,extra=[dict(np.load(p,allow_pickle=False)) for p in (path,extra_path)]
    records=[]
    for image_id in np.unique(data['image_id']):
        det=np.flatnonzero(data['image_id']==image_id);pre=extra['pre_image_id']==image_id
        gt=data['gt_image_id']==image_id;gt_boxes=data['gt_boxes'][gt];gt_groups=data['gt_group'][gt]
        boxes=extra['pre_boxes'][pre];scores=extra['pre_scores'][pre];owners=extra['owner'][pre]
        overlap=bbox_overlaps(torch.from_numpy(boxes),torch.from_numpy(gt_boxes)).numpy()
        assigned=overlap.argmax(1);best=overlap.max(1)
        for local,row in enumerate(det):
            if data['status'][row,0]!=0:continue
            target_index=int(data['matched_gt'][row,0]);target=gt_boxes[target_index]
            ix=owners==local;assert ix.sum()==extra['voter_count'][row]
            w=scores[ix].astype(float);w/=w.sum()
            voted=extra['voted_boxes'][row];winner=data['boxes'][row]
            scale=np.tile(target[2:]-target[:2],2).astype(float);assert (scale>0).all()
            errors=(boxes[ix].astype(float)-target)/scale
            decomp=squared_error_decomposition(errors,w,(winner.astype(float)-target)/scale)
            pair=bbox_overlaps(torch.from_numpy(np.stack([winner,voted])),torch.from_numpy(target[None])).numpy()[:,0]
            same=(assigned[ix]==target_index)&(best[ix]>=.5)
            records.append(dict(image_id=int(image_id),group=int(gt_groups[target_index]),voters=int(ix.sum()),
                raw_iou=float(pair[0]),voted_iou=float(pair[1]),
                oracle_best_voter_iou=float(overlap[ix,target_index].max()),
                same_gt_weight=float(w@same.astype(float)),**decomp))
    summaries={}
    for group,name in [(-1,'all'),(0,'car'),(1,'van'),(2,'truck'),(3,'bus')]:
        rows=records if group<0 else [r for r in records if r['group']==group]
        n=len(rows);assert n
        means={k:float(np.mean([r[k] for r in rows])) for k in
            ('voters','raw_iou','voted_iou','oracle_best_voter_iou','same_gt_weight','winner_mse','voted_mse','average_voter_mse','scatter')}
        means.update(count=n,images=len({r['image_id'] for r in rows}),
            iou_improved_fraction=float(np.mean([r['voted_iou']>r['raw_iou'] for r in rows])),
            better_voter_available_fraction=float(np.mean([r['oracle_best_voter_iou']>r['raw_iou']+1e-7 for r in rows])),
            winner_better_than_average_voter_fraction=float(np.mean([r['winner_mse']<r['average_voter_mse'] for r in rows])),
            vote_worse_than_winner_fraction=float(np.mean([r['voted_mse']>r['winner_mse'] for r in rows])))
        summaries[name]=means
    config=Config.fromfile(str(work/'slip-rs_convnext-l_vehicle_freight_consensusprobe_polyak_e1_20261009.py'))
    now=datetime.now().astimezone();prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_consensus_geometry_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('TRAIN only; original score-ordered IoU.5 true positives define the conditional population. '
        'All original above-threshold NMS-cluster voters are retained; no voter selected by GT. '
        'GT is used only to measure errors AFTER fixed prediction. Corners normalized by matched-GT '
        'width/height. Oracle-best-voter IoU uses the matched TRAIN GT to measure geometric headroom '
        'only, NEVER an inference selector, detection result or attainable-AP bound. Corners use GT '
        'width/height. Exact weighted squared-error decomposition, not independence/unbiasedness proof. '
        'Same-GT weight is fraction with nearest GT equal to original matched GT and IoU>=.5, '
        'not a deployment input. These statistics exclude original false-positive winners and cannot '
        'replace full AP. Images overlap across groups; no test labels or fitted parameters.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=config.data.train.img_prefix,
        annotation=config.data.train.ann_file,split='512 selected training images',images=screen['images'],
        gt=screen['gt'],summaries=summaries,records=records,caveat=caveat,
        hashes={str(p):sha256(p) for p in (path,extra_path,Path(__file__))})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Winner versus proposal-vote localization errors','', 'Date: '+payload['date'],
        'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],'Command: '+payload['command'],
        'Split: '+payload['split'],caveat,'',
        '| Group | Original TP (% all TP) | Images (% selected) | Mean voters | Mean original IoU | Mean vote IoU | Oracle best-voter IoU | Vote worse MSE fraction |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,s in summaries.items():
        lines.append(f'| {name} | {s["count"]} ({s["count"]/len(records):.2%}) | {s["images"]} ({s["images"]/screen["images"]:.2%}) | '
            f'{s["voters"]:.3f} | {s["raw_iou"]:.6f} | {s["voted_iou"]:.6f} | {s["oracle_best_voter_iou"]:.6f} | {s["vote_worse_than_winner_fraction"]:.2%} |')
    lines+=['','The convex-average identity compares against an average voter, not the selected winner. '
        'Prediction changes were fixed before examining this diagnostic. car includes SUV.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines));print(json.dumps(dict(report=str(prefix.with_suffix('.md')),summaries=summaries),indent=2))


if __name__=='__main__':main()

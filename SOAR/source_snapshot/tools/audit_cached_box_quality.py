"""Decode saved actual bbox outputs; audit raw-vs-final quality labels."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
import torch
from mmcv import Config,rescale_size
from mmdet.core import build_bbox_coder,bbox_overlaps
from build_hard_negative_visual_axis import load_coco_boxes
from diagnose_prototype_predictions import sha256


def decode_quality(cache,coder,image_shapes):
    quality=np.zeros(len(cache['kind']),dtype=np.float32)
    raw=np.zeros_like(quality)
    assigned=np.zeros_like(quality)
    group=np.full(len(quality),-1,dtype=np.int64)
    for image in np.unique(cache['image_id']):
        ix=np.where(cache['image_id']==image)[0]
        gt_ix=ix[cache['kind'][ix]==0]
        gt=torch.tensor(cache['boxes'][gt_ix],dtype=torch.float32)
        assert len(gt)>0
        boxes=torch.tensor(cache['boxes'][ix],dtype=torch.float32)
        delta=torch.tensor(cache['bbox_delta'][ix],dtype=torch.float32)
        decoded=coder.decode(boxes,delta,max_shape=image_shapes[int(image)])
        overlaps=bbox_overlaps(decoded,gt)
        best,indices=overlaps.max(1)
        raw[ix]=bbox_overlaps(boxes,gt).max(1).values.numpy()
        quality[ix]=best.numpy()
        group[ix]=cache['group'][gt_ix][indices.numpy()]
        for local,record in enumerate(ix):
            j=int(cache['gt_index'][record])
            if j>=0:
                assert j<len(gt_ix) and int(cache['gt_index'][gt_ix[j]])==j
                assigned[record]=float(overlaps[local,j])
    # Stored IoUs describe best assigned current proposals and true GT/bg.
    current=np.isin(cache['kind'],[0,1,2,3])
    np.testing.assert_allclose(raw[current],cache['iou'][current],atol=2e-6,rtol=1e-5)
    return dict(decoded_iou=quality,decoded_original_gt_iou=assigned,decoded_group=group)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('work_dir',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    work=args.work_dir.resolve()
    assert json.loads((work/'protocol_audit.json').read_text())['status']=='completed'
    report_path=Path(json.loads((work/'roi_geometry_report.json').read_text())['json'])
    source=json.loads(report_path.read_text())
    cache_path=work/'polyak_final_roi_geometry.npz'
    assert source['split']=='train only' and sha256(cache_path)==source['hashes'][str(cache_path)]
    config_path=Path('sliprs_configs/slip-rs_convnext-l_vehicle_freight_protoevenreadout_geometryprobe_polyak_e1_20260927.py').resolve()
    cfg=Config.fromfile(str(config_path))
    assert cfg.data.train.ann_file==source['annotation']
    images,anns=load_coco_boxes(source['annotation'])
    resize=[s for s in cfg.data.train.pipeline if s['type']=='Resize']
    assert len(resize)==1 and resize[0].get('keep_ratio',False)
    target=tuple(resize[0]['img_scale'])
    cache=dict(np.load(cache_path,allow_pickle=False))
    lookup={i['id']:i for i in images};shapes={}
    for image in np.unique(cache['image_id']):
        info=lookup[int(image)]
        (w,h),scale=rescale_size((info['width'],info['height']),target,return_scale=True)
        shapes[int(image)]=(h,w)
        gt=(cache['image_id']==image)&(cache['kind']==0)
        expected=np.asarray([r[:4] for r in anns[int(image)]],dtype=np.float32)*scale
        np.testing.assert_allclose(cache['boxes'][gt],expected,atol=2e-4,rtol=1e-5)
    coder=build_bbox_coder(cfg.model.roi_head.bbox_head.bbox_coder)
    derived=decode_quality(cache,coder,shapes)
    rows=[]
    for group in range(4):
        best=(cache['kind']==1)&(cache['group']==group)
        poor=best&(cache['iou']<.5); good=best&(cache['iou']>=.5)
        final=derived['decoded_iou']
        rows.append(dict(group=group,proposals=int(best.sum()),images=len(np.unique(cache['image_id'][best])),
            raw_bad=int(poor.sum()),raw_bad_recovered50=int((poor&(final>=.5)).sum()),
            raw_bad_still_bad50=int((poor&(final<.5)).sum()),
            raw_good=int(good.sum()),raw_good_lost50=int((good&(final<.5)).sum()),
            final_good50=int((best&(final>=.5)).sum()),final_good75=int((best&(final>=.75)).sum()),
            gt_group_changed=int((best&(derived['decoded_group']!=cache['group'])).sum())))
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_decoded_quality_'+now.strftime('%Y%m%d_%H%M%S'))
    destination=prefix.with_suffix('.npz')
    np.savez_compressed(destination,**derived)
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        source_cache=str(cache_path),source_cache_sha256=sha256(cache_path),derived_cache=str(destination),
        derived_cache_sha256=sha256(destination),bbox_coder=dict(cfg.model.roi_head.bbox_head.bbox_coder),rows=rows,
        background_recovered50=int(((cache['kind']==3)&(derived['decoded_iou']>=.5)).sum()),
        caveat='Actual cached deltas decoded with original bbox coder and image clipping. '
            'Best IoU to ALL image GT; may change GT/group assignment. No NMS, not detection recall. '
            'Rows use original assigned group to audit transition. No test images or model updates.',
        hashes={str(p):sha256(p) for p in (config_path,Path(__file__).resolve(),Path(source['annotation']))})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Cached RoI quality after actual bbox regression','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Split: train only; car includes SUV.','Command: '+payload['command'],
        f'Images: {source["images"]}; GT: {source["gt"]}.',payload['caveat'],'',
        '| Group | Images | Proposals | Raw IoU<.5 | Recovered to ≥.5 (% raw bad) | Still <.5 | Good→bad | Final ≥.75 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    names={0:'car',1:'van',2:'truck',3:'bus'}
    for r in rows:
        lines.append(f'| {names[r["group"]]} | {r["images"]} | {r["proposals"]} | {r["raw_bad"]} | '
            f'{r["raw_bad_recovered50"]} ({r["raw_bad_recovered50"]/max(r["raw_bad"],1):.2%}) | '
            f'{r["raw_bad_still_bad50"]} | {r["raw_good_lost50"]} | {r["final_good75"]} |')
    lines+=['','Use decoded quality, not raw IoU alone, when assessing final-score ranking. '
        'Use the original raw assignment when emulating the unchanged classifier training targets.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(prefix.with_suffix('.json')),rows=rows),indent=2))


if __name__=='__main__':
    main()

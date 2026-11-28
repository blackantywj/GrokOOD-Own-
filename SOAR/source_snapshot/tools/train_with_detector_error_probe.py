"""Final-only observation of actual training-image detector errors, best28."""
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
import torch
from mmcv.runner import HOOKS,Hook
from train_with_prototype_drift_probe import preserved_observation
from roi_geometry_observation import capture_components
from detector_error_observation import match_errors,checked_nms_indices,ERROR_NAMES
from diagnose_prototype_predictions import sha256


@HOOKS.register_module()
class DetectorErrorObservationHook(Hook):
    def __init__(self,source_config,selection_report,diagnostic_images=512):
        self.source_config=source_config;self.selection_report=selection_report
        self.diagnostic_images=diagnostic_images

    def collect(self,runner,phase):
        import mmcv
        from mmcv import Config
        from mmdet.core import bbox2roi,bbox_overlaps,multiclass_nms
        from build_hard_negative_visual_axis import load_coco_boxes,resize_norm_pad
        cfg=Config.fromfile(self.source_config)
        selection=json.loads(Path(self.selection_report).read_text())
        assert selection['split']=='train only' and selection['annotation']==cfg.data.train.ann_file
        images,anns=load_coco_boxes(cfg.data.train.ann_file)
        wanted=selection['image_ids'][:self.diagnostic_images];lookup={i['id']:i for i in images}
        model=runner.model.module if hasattr(runner.model,'module') else runner.model
        head=model.roi_head.bbox_head;device=next(model.parameters()).device
        records=[];gt_records=[];image_stats=[]
        with preserved_observation(model),torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
            texts=head.dual_texts.detach().clone() if bool(head.dual_ready) else model.extract_text_embedding(['vehicle'],device,False)
            for step,image_id in enumerate(wanted,1):
                info,rows=lookup[image_id],anns[image_id]
                assert rows and all(r[4] in range(5) for r in rows)
                img=mmcv.imread(str(Path(cfg.data.train.img_prefix)/info['file_name']))
                if img is None:
                    raise FileNotFoundError(info['file_name'])
                tensor,scale,resized,padded=resize_norm_pad(img,cfg)
                gt=torch.tensor([r[:4] for r in rows],device=device)*scale
                groups=np.array([[0,0,1,2,3][r[4]] for r in rows],dtype=np.int64)
                meta=dict(img_shape=(*resized,3),pad_shape=(*padded,3),ori_shape=img.shape,
                    scale_factor=np.array([scale]*4,dtype=np.float32),flip=False)
                feats=model.extract_feat(tensor.to(device))
                proposals=model.rpn_head.simple_test_rpn(feats,[meta])[0]
                rois=bbox2roi([proposals[:,:4]])
                ext=model.roi_head.bbox_roi_extractor
                roi=ext(feats[:ext.num_inputs],rois)
                observed=capture_components(head,roi,texts,rois)
                logits=torch.from_numpy(observed['logits']).to(device)
                delta=torch.from_numpy(observed['bbox_delta']).to(device)
                with torch.autocast(device_type=device.type,enabled=False):
                    boxes,scores=head.get_bboxes(rois.float(),logits,delta,meta['img_shape'],meta['scale_factor'],rescale=False,cfg=None)
                    opts=model.roi_head.test_cfg
                    dets,labels,keep=multiclass_nms(boxes,scores,opts.score_thr,opts.nms,opts.max_per_img,return_inds=True)
                    checked_nms_indices(boxes,scores,dets,labels,keep)
                    # Verify the ordinary public decoder/NMS path is identical.
                    ordinary,ordinary_labels=head.get_bboxes(rois.float(),logits,delta,meta['img_shape'],meta['scale_factor'],rescale=False,cfg=opts)
                    torch.testing.assert_close(ordinary,dets,atol=0,rtol=0)
                    torch.testing.assert_close(ordinary_labels,labels,atol=0,rtol=0)
                    overlaps=bbox_overlaps(dets[:,:4],gt.float()).cpu().numpy()
                    raw_overlap=bbox_overlaps(proposals[keep,:4].float(),gt.float()).cpu().numpy()
                match=match_errors(overlaps,dets[:,4].cpu().numpy())
                ix=keep.cpu().numpy()
                record={k:v[ix] for k,v in observed.items()}
                record.update(match)
                nearest=match['nearest_gt'];group=groups[nearest].copy()
                group[match['best_iou']==0]=-1
                record.update(group=group,image_id=np.full(len(ix),image_id,dtype=np.int64),
                    proposal_index=ix,boxes=dets[:,:4].cpu().numpy(),score=dets[:,4].cpu().numpy(),
                    raw_iou=raw_overlap.max(1),rpn_objectness=proposals[keep,4].float().cpu().numpy(),
                    raw_boxes=proposals[keep,:4].float().cpu().numpy(),
                    matched_group=np.where(match['matched_gt']>=0,groups[match['matched_gt'].clip(min=0)],-1))
                records.append(record)
                gt_records.append(dict(gt_image_id=np.full(len(gt),image_id,dtype=np.int64),
                    gt_group=groups,gt_boxes=gt.float().cpu().numpy()))
                image_stats.append(dict(image_id=image_id,gt=len(gt),proposals=len(proposals),detections=len(dets),
                    errors50={name:int((match['status'][:,0]==k).sum()) for k,name in ERROR_NAMES.items()}))
                if step%32==0 or step==len(wanted):
                    runner.logger.info('DETECTOR_ERROR_OBSERVATION %s %d/%d',phase,step,len(wanted))
            result={k:np.concatenate([r[k] for r in records]) for k in records[0]}
            result.update({k:np.concatenate([r[k] for r in gt_records]) for k in gt_records[0]})
            for key,value in (('task_basis',head.dual_basis),('private_basis',head.private_group_basis),
                ('texts',texts),('offline_axis',head.frozen_visual_task_axis),('logit_scale',head.logit_scale.exp())):
                result[key]=value.detach().float().cpu().numpy().copy()
        out=Path(runner.work_dir)/(phase+'_detector_errors.npz')
        assert not out.exists()
        np.savez_compressed(out,**result)
        return out,result,image_stats

    def after_run(self,runner):
        average=next(h for h in runner.hooks if type(h).__name__=='WarmupPolyakAverageHook')
        assert average.count==988 and average._original is not None
        path,data,images=self.collect(runner,'polyak_final')
        from mmcv import Config
        cfg=Config.fromfile(self.source_config);now=datetime.now().astimezone()
        prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_detector_errors_'+now.strftime('%Y%m%d_%H%M%S'))
        counts={name:dict(detections=int((data['status'][:,0]==k).sum()),
            images=len(np.unique(data['image_id'][data['status'][:,0]==k]))) for k,name in ERROR_NAMES.items()}
        caveat=('Final Polyak model, all original-threshold/NMS surviving detections on the same512 training images; '
            'not RPN-top16 negatives. Exact original decoder/NMS output and retained row indices verified. '
            'Score-ordered one-to-one matching to ALL vehicle GT at IoU .50:.05:.95. Status: '
            'TP, zero-overlap pure background, nonzero-overlap localization, or duplicate after GT consumed. '
            'No added confidence cutoff. Raw common/private/factual vectors are from the actual full-proposal '
            'forward before NMS, not recomputed cropped subsets. Model state/modes/RNG restored and hashed. '
            'Training-data diagnostic, not independent generalization test. No test fitting, new model or saved weights.')
        payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=cfg.data.train.img_prefix,
            annotation=cfg.data.train.ann_file,split='train only',images=len(images),gt=len(data['gt_group']),
            detections=len(data['status']),counts50=counts,image_stats=images,
            feature_cache=str(path),feature_cache_sha256=sha256(path),polyak_count=average.count,
            thresholds=np.linspace(.5,.95,10).tolist(),caveat=caveat,
            hashes={str(p.resolve()):sha256(p) for p in [Path(__file__),Path(self.source_config),
                Path(self.selection_report),Path(cfg.data.train.ann_file),Path(__file__).with_name('detector_error_observation.py')]})
        prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
        lines=['# Actual vehicle detector error feature cache','',
            'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
            'Split: train only; car includes SUV.','Command: '+payload['command'],
            f'Images: {len(images)}; GT: {len(data["gt_group"])}; detections: {len(data["status"])}.',caveat,'',
            '| IoU.50 status | Detections | % detections | Images | % images |','|---|---:|---:|---:|---:|']
        for name,c in counts.items():
            lines.append(f'| {name} | {c["detections"]} | {c["detections"]/max(len(data["status"]),1):.2%} | {c["images"]} | {c["images"]/len(images):.2%} |')
        lines+=['','Use this cache to audit actual score-ranked error types before approving another prototype/readout structure. '
            'Image counts overlap. At other IoU thresholds status may change.','']
        prefix.with_suffix('.md').write_text('\n'.join(lines))
        (Path(runner.work_dir)/'detector_error_report.json').write_text(json.dumps(dict(json=str(prefix.with_suffix('.json')),report=str(prefix.with_suffix('.md')))))


def main():
    sys.modules.setdefault('train_with_detector_error_probe',sys.modules[__name__])
    from train_with_stage_export import main as train
    train()


if __name__=='__main__':
    main()

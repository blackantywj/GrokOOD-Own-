"""Unchanged best28 training plus read-only paired train RoI observations."""
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
import torch
from mmcv.runner import HOOKS
from train_with_prototype_drift_probe import PrototypeDriftObservationHook,preserved_observation
from roi_geometry_observation import select_records,append_initial_records,capture_components,paired_geometry,KINDS
from probe_private_background_evidence import group_comparison
from diagnose_prototype_predictions import sha256


@HOOKS.register_module()
class RoIGeometryObservationHook(PrototypeDriftObservationHook):
    def collect(self,runner,phase):
        import mmcv
        from mmcv import Config
        from mmdet.core import bbox2roi
        from build_hard_negative_visual_axis import load_coco_boxes,resize_norm_pad
        cfg=Config.fromfile(self.source_config)
        selection=json.loads(Path(self.selection_report).read_text())
        assert selection['split']=='train only' and selection['annotation']==cfg.data.train.ann_file
        images,anns=load_coco_boxes(cfg.data.train.ann_file)
        wanted=selection['image_ids'][:self.diagnostic_images]
        lookup={i['id']:i for i in images}
        model=runner.model.module if hasattr(runner.model,'module') else runner.model
        head=model.roi_head.bbox_head
        device=next(model.parameters()).device
        records=[]
        with preserved_observation(model),torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
            texts=head.dual_texts.detach().clone() if bool(head.dual_ready) else model.extract_text_embedding(['vehicle'],device,False)
            for step,image_id in enumerate(wanted,1):
                info,rows=lookup[image_id],anns[image_id]
                if not rows or any(r[4] not in range(5) for r in rows):
                    raise ValueError('Require positive training images and known domain mapping')
                img=mmcv.imread(str(Path(cfg.data.train.img_prefix)/info['file_name']))
                if img is None:
                    raise FileNotFoundError(info['file_name'])
                image,scale,resized,padded=resize_norm_pad(img,cfg)
                gt=torch.tensor([r[:4] for r in rows],device=device)*scale
                domains=torch.tensor([[0,0,1,2,3][r[4]] for r in rows],device=device)
                meta=dict(img_shape=(*resized,3),pad_shape=(*padded,3),ori_shape=img.shape,
                    scale_factor=np.array([scale]*4,dtype=np.float32),flip=False)
                feats=model.extract_feat(image.to(device))
                proposals=model.rpn_head.simple_test_rpn(feats,[meta])[0]
                current=select_records(gt,proposals)
                if phase=='initial':
                    self.box_bank[image_id]={k:v.detach().cpu().clone() for k,v in current.items()}
                selected=append_initial_records(current,self.box_bank[image_id])
                rois=bbox2roi([selected['boxes']])
                ext=model.roi_head.bbox_roi_extractor
                roi=ext(feats[:ext.num_inputs],rois)
                observed=capture_components(head,roi,texts,rois)
                groups=domains[selected['gt_index'].clamp_min(0)]
                groups[selected['gt_index']<0]=-1
                observed.update({k:v.detach().cpu().numpy().copy() for k,v in selected.items()})
                observed.update(group=groups.cpu().numpy(),image_id=np.full(len(rois),image_id,dtype=np.int64))
                records.append(observed)
                if step%32==0 or step==len(wanted):
                    runner.logger.info('ROI_GEOMETRY_OBSERVATION %s %d/%d',phase,step,len(wanted))
            result={k:np.concatenate([r[k] for r in records]) for k in records[0]}
            for key,value in (('task_basis',head.dual_basis),('private_basis',head.private_group_basis),
                              ('private_readout',head.private_task_readout),('texts',texts),
                              ('offline_axis',head.frozen_visual_task_axis),('logit_scale',head.logit_scale.exp())):
                result[key]=value.detach().float().cpu().numpy().copy()
        np.savez_compressed(Path(runner.work_dir)/(phase+'_roi_geometry.npz'),**result)
        return result

    def after_run(self,runner):
        averages=[h for h in runner.hooks if type(h).__name__=='WarmupPolyakAverageHook']
        assert len(averages)==1 and averages[0].count==988 and averages[0]._original is not None
        final=self.collect(runner,'polyak_final')
        self.write_report(runner,final)
        self.initial=None
        self.box_bank.clear()

    def write_report(self,runner,final):
        from mmcv import Config
        cfg=Config.fromfile(self.source_config)
        now=datetime.now().astimezone()
        root=Path(__file__).resolve().parents[1]
        prefix=root/'dataset_stats'/('atr_umod_roi_geometry_'+now.strftime('%Y%m%d_%H%M%S'))
        results={}
        for phase,cache in (('initial',self.initial),('polyak_final',final)):
            background={}
            for positive in (0,1,2):
                pos=(cache['kind']==positive)
                # Only genuine IoU>=.5 proposal positives enter FG/BG AUC.
                if positive:
                    pos &= cache['iou']>=.5
                for negative in (3,5):
                    neg=cache['kind']==negative
                    background[KINDS[positive]+'_vs_'+KINDS[negative]]=group_comparison(
                        cache['logits'][pos,0],cache['logits'][neg,0],cache['group'][pos],
                        cache['image_id'][pos],cache['image_id'][neg])
            results[phase]=dict(paired=paired_geometry(cache),auc=background,
                records={name:int((cache['kind']==i).sum()) for i,name in KINDS.items()})
        mask=final['kind']==0
        counts={int(g):dict(gt=int((mask&(final['group']==g)).sum()),
            images=len(np.unique(final['image_id'][mask&(final['group']==g)]))) for g in np.unique(final['group'][mask])}
        caches=[Path(runner.work_dir)/(p+'_roi_geometry.npz') for p in ('initial','polyak_final')]
        protocol=('Read-only same512 training images at initialization and actual Polyak weights. '
            'GT boxes, per-GT highest-IoU assigned RPN proposals, lowest-IoU assigned positives '
            '(>=.5), current top16 IoU-zero RPN backgrounds; also replay initial best/background '
            'boxes at final weights. Assignment is max IoU to ALL GT before per-GT selection. '
            'Missing assigned proposals are not fabricated. GT may lack a positive proposal; '
            'reported paired means condition on available pairs. Box coordinates are resized pixels. '
            'Exact actual fused feature and actual logits reconstruction checked for every image. '
            'Model parameters/buffers/modes/RNG restored around each observation. No test fitting, '
            'no detector change. AUC is training descriptive, not OOD detection AP. Lowest-positive '
            'selection is an intentional boundary diagnostic, not a random proposal sample.')
        payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=cfg.data.train.img_prefix,
            annotation=cfg.data.train.ann_file,split='train only',images=self.diagnostic_images,
            gt=int(mask.sum()),counts=counts,polyak_count=988,work_dir=str(runner.work_dir),
            results=results,protocol=protocol,
            hashes={str(p):sha256(p) for p in caches+[Path(__file__),root/'tools/roi_geometry_observation.py',
                Path(self.selection_report),Path(cfg.data.train.ann_file)]})
        prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
        names={0:'car',1:'van',2:'truck',3:'bus'}
        lines=['# Paired GT/proposal common-private diagnosis','',
            'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
            'Split: train only; car includes SUV.','Command: '+payload['command'],protocol,'',
            f'Images: {self.diagnostic_images}; GT: {int(mask.sum())}.','',
            '| Group | GT (% sample) | Images (% sample) |','|---|---:|---:|']
        for g,c in counts.items():
            lines.append(f'| {names[g]} | {c["gt"]} ({c["gt"]/mask.sum():.2%}) | {c["images"]} ({c["images"]/self.diagnostic_images:.2%}) |')
        lines += ['','| Phase | Group | Proposal type | Available pairs | Mean IoU | Mean logit change from paired GT | Common cosine | Private cosine |',
                  '|---|---|---|---:|---:|---:|---:|---:|']
        for phase,data in results.items():
            for g,rows in data['paired'].items():
                for name,r in rows.items():
                    if r['pairs']:
                        lines.append(f'| {phase} | {names[g]} | {name} | {r["pairs"]}/{r["total_gt"]} | {r["mean_iou"]:.4f} | {r["mean_logit_change"]:+.4f} | {r["common_cosine"]:.5f} | {r["private_cosine"]:.5f} |')
        lines += ['','Current/fixed background AUC comparisons and raw encoders, fused features, '
            'logits, box deltas and identities are retained in JSON/NPZ. Differences between '
            'branch cosines do not alone establish a causal AP bottleneck. No model improvement '
            'is claimed for this unchanged-reference diagnostic.','']
        prefix.with_suffix('.md').write_text('\n'.join(lines))
        (Path(runner.work_dir)/'roi_geometry_report.json').write_text(json.dumps(dict(report=str(prefix.with_suffix('.md')),json=str(prefix.with_suffix('.json')))))


def main():
    sys.modules.setdefault('train_with_roi_geometry_probe',sys.modules[__name__])
    from train_with_stage_export import main as train
    train()


if __name__=='__main__':
    main()

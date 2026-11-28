"""Training-only paired coordinate refresh, one independent axis per major class."""
from pathlib import Path
import json
import numpy as np
import torch
import mmcv
import torch.nn.functional as F
from mmcv.runner import HOOKS, Hook
from mmdet.core import bbox2roi, bbox_overlaps
from mmdet.models.SLIP_RS.prototype_even_readout_head import PrototypeEvenReadoutBBoxHead
from paired_prototype_transport_hook import paired_anchor_refresh
from build_hard_negative_visual_axis import resize_norm_pad

@HOOKS.register_module()
class IntraOrthPrototypeScheduleHook(Hook):
    """Expose the global runner iteration to the delayed IntraOrth prototype term."""
    def before_train_iter(self, runner):
        model=runner.model.module if hasattr(runner.model,'module') else runner.model
        for branch in getattr(model, 'branches', []):
            head=branch.bbox_head
            if getattr(head, 'dosl_intraorth_mode', None) == \
                    'instance_topquality_frozenvisualaxis_proto_global_margin':
                head.dosl_intraorth_proto_iter=int(runner.iter)

@HOOKS.register_module()
class TransportPairedAxisHook(Hook):
    def __init__(self,manifest,config,refresh_iter=500,hard_negatives=16):
        self.manifest=Path(manifest); self.config=config
        self.refresh_iter=int(refresh_iter); self.hard_negatives=int(hard_negatives)
        self.samples=None; self.negative_boxes={}; self.initial={}; self.refresh_count=0

    def _collect(self,runner,stage):
        model=runner.model.module if hasattr(runner.model,'module') else runner.model
        modes={m:m.training for m in model.modules()}; model.eval()
        device=next(model.parameters()).device
        data=json.loads(self.manifest.read_text())['images']
        gathered={}
        try:
            with torch.no_grad(),torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                for ci,(name,rows,head) in enumerate(zip(('vehicle','ship','plane'),
                        [data[n] for n in ('vehicle','ship','plane')],model.branches)):
                    prompt=model.extract_text_embedding([name],device=device,train_mode=False)
                    # The plain baseline head has no common/private basis
                    # to prepare; both heads expose the same fc_cls feature tap.
                    if isinstance(head.bbox_head, PrototypeEvenReadoutBBoxHead):
                        head.bbox_head._prepare([prompt])
                    pos=[];groups=[];pids=[];neg=[];nids=[]
                    for step,row in enumerate(rows,1):
                        allanns=row['annotations']
                        boxes=torch.tensor([[a['bbox'][0],a['bbox'][1],a['bbox'][0]+a['bbox'][2],a['bbox'][1]+a['bbox'][3]] for a in allanns],device=device,dtype=torch.float32)
                        target=[a for a in allanns if a['category_id']==ci+1 and a['domain_id']>=0]
                        if not target: continue
                        target_boxes=torch.tensor([[a['bbox'][0],a['bbox'][1],a['bbox'][0]+a['bbox'][2],a['bbox'][1]+a['bbox'][3]] for a in target],device=device,dtype=torch.float32)
                        path=Path(runner.cfg.data.train.img_prefix)/row['file_name']
                        img=mmcv.imread(str(path))
                        if img is None: raise FileNotFoundError(path)
                        tensor,scale,(h,w),(ph,pw)=resize_norm_pad(img,runner.cfg)
                        target_boxes*=scale; boxes*=scale
                        meta=dict(ori_shape=img.shape,img_shape=(h,w,3),pad_shape=(ph,pw,3),scale_factor=np.array([scale]*4,dtype=np.float32),flip=False)
                        feat=model.extract_feat(tensor.to(device))
                        if stage=='initial':
                            proposals=model.rpn_head.simple_test_rpn(feat,[meta])[0]
                            candidates=proposals[:,:4]
                            keep=bbox_overlaps(candidates,boxes).max(1).values==0 if len(boxes) else torch.ones(len(candidates),device=device,dtype=torch.bool)
                            candidates=candidates[keep][:self.hard_negatives]
                            self.negative_boxes[(name,int(row['id']))]=candidates.detach().cpu()
                        else:
                            candidates=self.negative_boxes[(name,int(row['id']))].to(device)
                        roi=torch.cat((target_boxes,candidates),0)
                        rois=bbox2roi([roi])
                        ext=head.bbox_roi_extractor
                        roi_feat=ext(feat[:ext.num_inputs],rois)
                        capture=[]
                        handle=head.bbox_head.fc_cls.register_forward_hook(lambda m,i,o:capture.append(o.detach()))
                        try: head.bbox_head.forward_test(roi_feat,prompt,rois)
                        finally: handle.remove()
                        if len(capture)!=2 or not torch.equal(capture[0],capture[1]):
                            raise RuntimeError('The paired-axis feature tap diverged from detector output')
                        values=F.normalize(capture[0].float(),dim=-1,eps=1e-6).cpu().numpy()
                        count=len(target_boxes)
                        pos.append(values[:count]); neg.append(values[count:])
                        groups.extend([int(a['domain_id']) for a in target]);pids.extend([int(row['id'])]*count)
                        nids.extend([int(row['id'])]*len(candidates))
                        if step%128==0 or step==len(rows):
                            runner.logger.info('TRANSPORT_AXIS_OBSERVE %s %s %d/%d',stage,name,step,len(rows))
                    if not pos or not neg: raise RuntimeError(f'No paired positives/negatives for {name}')
                    gathered[name]=dict(positives=np.concatenate(pos),negatives=np.concatenate(neg),
                        groups=np.asarray(groups),positive_image_ids=np.asarray(pids),negative_image_ids=np.asarray(nids))
        finally:
            for m,flag in modes.items(): m.training=flag
        return gathered

    def before_run(self,runner):
        runner.cfg=mmcv.Config.fromfile(self.config)
        self.samples=self._collect(runner,'initial')
        out=Path(runner.work_dir)
        for name,bank in self.samples.items(): np.savez_compressed(out/f'{name}_initial_axis_features.npz',**bank)

    def after_train_iter(self,runner):
        if runner.iter+1!=self.refresh_iter:return
        if self.refresh_count: raise RuntimeError('Paired coordinate refresh may only run once')
        current=self._collect(runner,'warmup_end')
        model=runner.model.module if hasattr(runner.model,'module') else runner.model
        rows=[]
        for name,head in zip(('vehicle','ship','plane'),model.branches):
            module=head.bbox_head; initial=self.samples[name]; final=current[name]
            names=('frozen_visual_pos_proto','frozen_visual_neg_proto','frozen_visual_task_axis')
            old=np.stack([getattr(module,k).detach().float().cpu().numpy() for k in names])
            moved,stats=paired_anchor_refresh(initial,final,old)
            for key,row in zip(names,moved): getattr(module,key).copy_(torch.as_tensor(row,device=getattr(module,key).device,dtype=getattr(module,key).dtype))
            stats.update(name=name,images=len(np.unique(initial['positive_image_ids'])),gt=len(initial['positives']),backgrounds=len(initial['negatives']))
            rows.append(stats)
        Path(runner.work_dir,'paired_transport_refresh.json').write_text(json.dumps(rows,indent=2))
        runner.logger.info('TRANSPORT_PAIRED_REFRESH %s',json.dumps(rows))
        self.refresh_count=1; self.samples=None;self.negative_boxes.clear()

    def after_run(self,runner):
        if self.refresh_count!=1: raise RuntimeError('Training ended without paired-axis refresh')

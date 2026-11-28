"""One causal, paired coordinate refresh at the existing warmup boundary.

The factual encoders/partition/readout never change here. Only the visual IntraOrth
anchors are transported. No EMA, new loss, fitted test data or scale reset.
"""
import json
from pathlib import Path
import numpy as np
import torch
from mmcv.runner import HOOKS
from train_with_prototype_drift_probe import PrototypeDriftObservationHook
from probe_loso_prototype_evidence import balanced_weights
from probe_paired_prototype_transport import fit_transport


def paired_anchor_refresh(initial, current, anchors):
    for key in ('groups','positive_image_ids','negative_image_ids'):
        np.testing.assert_array_equal(initial[key],current[key])
    wp,wn=balanced_weights(initial['groups'],initial['positive_image_ids'],initial['negative_image_ids'])
    r,stats=fit_transport(np.r_[initial['positives'],initial['negatives']],
                         np.r_[current['positives'],current['negatives']],np.r_[wp,wn])
    a=np.asarray(anchors,dtype=np.float64)
    if a.shape!=(3,r.shape[0]) or not np.isfinite(a).all():
        raise ValueError('Require finite foreground/background/task-axis anchors')
    updated=a@r
    stats.update(anchor_gram_error=float(np.max(np.abs(updated@updated.T-a@a.T))),
                 axis_cos_initial=float(np.dot(a[2],updated[2])/(np.linalg.norm(a[2])*np.linalg.norm(updated[2]))))
    return updated,stats


@HOOKS.register_module()
class PairedPrototypeTransportHook(PrototypeDriftObservationHook):
    def before_run(self,runner):
        warmups=[h.warmup_iters for h in runner.hooks
                 if getattr(h,'warmup',None) is not None and hasattr(h,'warmup_iters')]
        if len(warmups)!=1 or int(warmups[0])!=500:
            raise ValueError('Require the unchanged reference 500-iteration warmup')
        self.refresh_iter=int(warmups[0]);self.refresh_count=0;self.refresh_stats=None
        super().before_run(runner)

    @torch.no_grad()
    def refresh(self,runner):
        if self.refresh_count:
            raise RuntimeError('Refuse repeated anchor transport')
        model=runner.model.module if hasattr(runner.model,'module') else runner.model
        head=model.roi_head.bbox_head
        names=('frozen_visual_pos_proto','frozen_visual_neg_proto','frozen_visual_task_axis')
        old=np.stack([getattr(head,k).detach().float().cpu().numpy() for k in names])
        state={k:v.detach().clone() for k,v in head.named_buffers() if k not in names}
        current=self.collect(runner,'warmup_end')
        moved,stats=paired_anchor_refresh(self.initial,current,old)
        for key,row in zip(names,moved):
            getattr(head,key).copy_(torch.as_tensor(row,device=getattr(head,key).device,dtype=getattr(head,key).dtype))
        for key,value in head.named_buffers():
            if key not in names and not torch.equal(value,state[key]):
                raise RuntimeError('Non-anchor buffer changed: '+key)
        stats['axis_common_plane_energy']=float((head.dual_basis.float().T@head.frozen_visual_task_axis.float()).square().sum())
        stats['refresh_after_iteration']=int(runner.iter)+1
        stats['images']=self.diagnostic_images
        stats['gt']=len(current['positives']);stats['backgrounds']=len(current['negatives'])
        stats['no_scale_reset']=True;stats['factual_partition_unchanged']=True
        self.refresh_stats=stats;self.refresh_count=1
        (Path(runner.work_dir)/'paired_transport_refresh.json').write_text(json.dumps(stats,indent=2))
        runner.logger.info('PAIRED_PROTOTYPE_REFRESH %s',json.dumps(stats))
        self.initial=None;self.box_bank.clear()

    def after_train_iter(self,runner):
        if runner.iter==0:
            super().after_train_iter(runner)
        if runner.iter+1==self.refresh_iter:
            self.refresh(runner)
        stats=dict(paired_axis_refresh_count=float(self.refresh_count))
        if self.refresh_stats is not None:
            stats.update(paired_axis_cos_initial=self.refresh_stats['axis_cos_initial'],
                         paired_axis_common_energy=self.refresh_stats['axis_common_plane_energy'])
        runner.log_buffer.update(stats,runner.outputs['num_samples'])

    def after_run(self,runner):
        if self.refresh_count!=1:
            raise RuntimeError('Training ended without the planned anchor refresh')

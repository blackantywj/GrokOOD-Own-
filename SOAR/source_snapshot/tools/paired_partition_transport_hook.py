"""Measured prototype transport with coherent common/private frames.

Reuse the established warmup/observation schedule. Only deterministic geometry
buffers change, never learned readout weights or optimizer state.
"""
import json
from pathlib import Path
import numpy as np
import torch
from mmcv.runner import HOOKS
from paired_prototype_transport_hook import PairedPrototypeTransportHook
from probe_paired_prototype_transport import fit_transport
from probe_loso_prototype_evidence import balanced_weights


def closest_frame(span, reference):
    """Closest orthonormal frame inside span to a transported old frame."""
    span,reference=np.asarray(span,dtype=np.float64),np.asarray(reference,dtype=np.float64)
    if span.ndim!=2 or reference.ndim!=2 or span.shape[0]!=reference.shape[0]:
        raise ValueError('Aligned matrix rows required')
    rank=reference.shape[1]
    u,s,_=np.linalg.svd(span,full_matrices=False)
    actual=int((s>np.finfo(float).eps*max(span.shape)*s[0]).sum())
    if actual!=rank:
        raise ValueError(f'Expected span rank {rank}, received {actual}')
    basis=u[:,:rank]
    left,_,right=np.linalg.svd(basis.T@reference,full_matrices=False)
    return basis@(left@right)


def coherent_geometry(rotation, anchors, group_means, texts, old_common, old_private):
    r,a,m,t,u,b=[np.asarray(v,dtype=np.float64) for v in
                 (rotation,anchors,group_means,texts,old_common,old_private)]
    if not all(np.isfinite(v).all() for v in (r,a,m,t,u,b)):
        raise ValueError('Finite geometry required')
    d=u.shape[0]
    if (r.shape!=(d,d) or a.shape!=(3,d) or m.shape!=(4,d) or
            t.shape!=(2,d) or u.shape!=(d,4) or b.shape[0]!=d):
        raise ValueError('Unexpected geometry dimensions')
    if not np.allclose(r.T@r,np.eye(d),atol=1e-7,rtol=1e-7):
        raise ValueError('Transport must be orthogonal')
    moved_a,moved_m=a@r,m@r
    # Axis plus prototype sum plus the FIXED runtime text pair: rank remains4.
    span=np.column_stack((moved_a[2],moved_a[0]+moved_a[1],t.T))
    new_u=closest_frame(span,r.T@u)
    contrast=(moved_m-moved_m.mean(0)).T
    residual=contrast-new_u@(new_u.T@contrast)
    new_b=closest_frame(residual,r.T@b)
    axis=moved_a[2]/np.linalg.norm(moved_a[2])
    stats=dict(common_orth_error=float(np.linalg.norm(new_u.T@new_u-np.eye(4))),
        private_orth_error=float(np.linalg.norm(new_b.T@new_b-np.eye(b.shape[1]))),
        common_private_overlap=float(np.linalg.norm(new_u.T@new_b)),
        fixed_text_outside_common=float(np.linalg.norm(t-(t@new_u)@new_u.T)),
        axis_common_plane_energy_before=float(np.linalg.norm(u.T@axis)**2),
        axis_common_plane_energy=float(np.linalg.norm(new_u.T@axis)**2),
        common_frame_change=float(np.linalg.norm(new_u-u)),
        private_frame_change=float(np.linalg.norm(new_b-b)),
        anchor_gram_error=float(np.max(np.abs(moved_a@moved_a.T-a@a.T))),
        axis_cos_initial=float(np.dot(a[2],moved_a[2])/(np.linalg.norm(a[2])*np.linalg.norm(moved_a[2]))))
    return dict(anchors=moved_a,means=moved_m,common=new_u,private=new_b),stats


@HOOKS.register_module()
class PairedPartitionTransportHook(PairedPrototypeTransportHook):
    @torch.no_grad()
    def refresh(self,runner):
        if self.refresh_count:raise RuntimeError('Refuse repeated partition refresh')
        model=runner.model.module if hasattr(runner.model,'module') else runner.model
        head=model.roi_head.bbox_head
        names=('frozen_visual_pos_proto','frozen_visual_neg_proto','frozen_visual_task_axis')
        modified=set(names)|{'dual_basis','private_group_basis','private_group_task_basis','private_group_means'}
        before={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
        current=self.collect(runner,'warmup_end')
        for key in ('groups','positive_image_ids','negative_image_ids'):
            np.testing.assert_array_equal(self.initial[key],current[key])
        wp,wn=balanced_weights(self.initial['groups'],self.initial['positive_image_ids'],self.initial['negative_image_ids'])
        r,fit=fit_transport(np.r_[self.initial['positives'],self.initial['negatives']],
                           np.r_[current['positives'],current['negatives']],np.r_[wp,wn])
        array=lambda k:before[k].double().numpy()
        geometry,stats=coherent_geometry(r,np.stack([array(k) for k in names]),
            array('private_group_means'),array('dual_texts'),array('dual_basis'),array('private_group_basis'))
        values={k:row for k,row in zip(names,geometry['anchors'])}
        values.update(dual_basis=geometry['common'],private_group_task_basis=geometry['common'],
                      private_group_basis=geometry['private'],private_group_means=geometry['means'])
        for k,v in values.items():
            target=getattr(head,k);target.copy_(torch.as_tensor(v,device=target.device,dtype=target.dtype))
        for k,v in head.state_dict().items():
            if k not in modified and not torch.equal(v.detach().cpu(),before[k]):
                raise RuntimeError('Unexpected parameter/buffer mutation: '+k)
        # Same weights/boxes, actual AMP forward replay quantifies the jump.
        after=self.collect(runner,'partition_switched')
        score_delta=np.r_[after['positive_logits']-current['positive_logits'],
                          after['negative_logits']-current['negative_logits']]
        prob=lambda z:1/(1+np.exp(-np.clip(z,-80,80)))
        before_scores=np.r_[current['positive_logits'][:,0],current['negative_logits'][:,0]]
        after_scores=np.r_[after['positive_logits'][:,0],after['negative_logits'][:,0]]
        stats.update(fit,logit_abs_change_mean=float(np.abs(score_delta).mean()),
            logit_abs_change_max=float(np.abs(score_delta).max()),
            vehicle_probability_abs_change_mean=float(np.abs(prob(after_scores)-prob(before_scores)).mean()),
            vehicle_probability_abs_change_max=float(np.abs(prob(after_scores)-prob(before_scores)).max()),
            refresh_after_iteration=int(runner.iter)+1,images=self.diagnostic_images,
            gt=len(current['positives']),backgrounds=len(current['negatives']),
            no_scale_reset=True,factual_partition_unchanged=False,parameters_unchanged=True,
            common_rank=geometry['common'].shape[1],private_rank=geometry['private'].shape[1])
        self.refresh_stats=stats;self.refresh_count=1
        (Path(runner.work_dir)/'paired_transport_refresh.json').write_text(json.dumps(stats,indent=2))
        runner.logger.info('PAIRED_PARTITION_REFRESH %s',json.dumps(stats))
        self.initial=None;self.box_bank.clear()

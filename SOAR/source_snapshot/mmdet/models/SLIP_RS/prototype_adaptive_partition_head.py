"""Task-learned common/private partition and coherently moving visual anchors.

Unlike output transport, encoder features are not globally rotated. The two
encoders retain their coordinates; their projected ownership changes. No new
loss, gating, score sidecar or empirical EMA bank. IntraOrth cannot optimize the
partition parameters directly. Fixed text embeddings need not remain inside
the moving common plane, allowing private evidence a direct task readout.
"""
import torch
from torch import nn
from mmdet.models.builder import HEADS
from .prototype_even_readout_head import PrototypeEvenReadoutBBoxHead
from .prototype_transport_head import cayley_transport


@HEADS.register_module()
class PrototypeAdaptivePartitionBBoxHead(PrototypeEvenReadoutBBoxHead):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.partition_transport=nn.Parameter(torch.zeros(self.fc_cls.out_features,4))
        self._partition_u=self._partition_b=None

    def _rotate(self,rows,detached=False):
        with torch.autocast(device_type=rows.device.type,enabled=False):
            parameter=self.partition_transport.detach() if detached else self.partition_transport
            return cayley_transport(rows.float(),self.dual_basis.float(),parameter.float())

    def _begin(self,x,texts,training):
        super()._begin(x,texts,training)
        self._partition_u=self._rotate(self.dual_basis.T).T
        self._partition_b=self._rotate(self.private_group_basis.T).T

    def _end(self):
        super()._end()
        self._partition_u=self._partition_b=None

    @staticmethod
    def _projection(z,u):
        return (z.float()@u.float())@u.float().T

    def _compose_with_basis(self,private,u,b):
        with torch.autocast(device_type=private.device.type,enabled=False):
            combined=private.float()+self._projection(self._common.float()-private.float(),u)
            residual=private.float()-self._projection(private,u)
            coordinates=(residual@b.float()).abs()
            correction=(coordinates@self.private_task_readout.float().T)@u.float().T
        # Preserve best28's two AMP casts and operation order exactly at zero.
        combined=combined.to(private.dtype)
        return combined+correction.to(combined.dtype),combined,correction,residual

    def _compose(self,module,inputs,private):
        if self._common is None:
            return
        assert self._partition_u is not None and self._partition_b is not None
        u,b=self._partition_u,self._partition_b
        result,combined,correction,residual=self._compose_with_basis(private,u,b)
        if self._intraorth_common is not None:
            with torch.autocast(device_type=private.device.type,enabled=False):
                observation=self._projection(self._intraorth_common,u.detach())
            self._intraorth_observation=result.detach()+(observation-observation.detach()).to(result.dtype)
        with torch.no_grad(),torch.autocast(device_type=private.device.type,enabled=False):
            common=self._projection(self._common,u)
            total=(private.float()+self._projection(self._common.float()-private.float(),u)).square().sum().clamp_min(1e-12)
            coords=residual@b.float()
            text_residual=self.dual_texts.float()-self._projection(self.dual_texts,u)
            self._dual_stats=dict(
                proto_dual_rank=total.new_tensor(4.),
                proto_dual_common_energy=common.square().sum()/total,
                proto_dual_private_energy=residual.square().sum()/total,
                proto_dual_orth_error=(common*residual).sum().abs()/total,
                proto_dual_encoder_difference=(self._common.float()-private.float()).norm()/private.float().norm().clamp_min(1e-12),
                proto_private_readout_relative_change=correction.norm()/combined.float().norm().clamp_min(1e-12),
                proto_private_readout_weight_norm=self.private_task_readout.detach().norm(),
                proto_private_group_rank=total.new_tensor(b.shape[1]),
                proto_private_group_energy_fraction=coords.square().sum()/residual.square().sum().clamp_min(1e-12),
                proto_private_group_task_overlap=(u.T@b).norm(),
                proto_partition_weight_norm=self.partition_transport.detach().norm(),
                proto_partition_basis_change=(u-self.dual_basis.float()).norm(),
                proto_partition_orth_error=(u.T@u-torch.eye(4,device=u.device)).norm(),
                proto_partition_private_text_energy=text_residual.square().sum()/self.dual_texts.float().square().sum().clamp_min(1e-12))
        return result

    @torch.no_grad()
    def adaptive_prototypes(self):
        if not self.dual_ready:
            raise RuntimeError('Prepare the runtime basis before moving anchors')
        return self._rotate(torch.stack((self.frozen_visual_pos_proto,self.frozen_visual_neg_proto,
                                        self.frozen_visual_task_axis)),detached=True)

    def loss_dosl(self,*args,**kwargs):
        # Single-GPU scoped anchor binding: leave the legacy loss implementation
        # untouched. Bind new tensor objects (never copy into saved tensors), and
        # restore even on errors. All target axes are detached from parameters.
        if not self.dual_ready:
            return super().loss_dosl(*args,**kwargs)
        names=('frozen_visual_pos_proto','frozen_visual_neg_proto','frozen_visual_task_axis')
        originals=[getattr(self,k) for k in names]
        anchors=self.adaptive_prototypes()
        try:
            for k,v in zip(names,anchors):
                setattr(self,k,v.detach())
            result=super().loss_dosl(*args,**kwargs)
            result['intraorth_adaptive_axis_cos_initial']=torch.nn.functional.cosine_similarity(
                anchors[2],originals[2],dim=0).detach()
            result['intraorth_adaptive_axis_active']=anchors.new_tensor(1.)
            return result
        finally:
            for k,v in zip(names,originals):
                setattr(self,k,v)

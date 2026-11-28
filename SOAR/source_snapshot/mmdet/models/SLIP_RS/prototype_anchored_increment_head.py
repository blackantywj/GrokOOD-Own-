"""Learn a common increment while retaining the full trainable factual head.

Unlike reference-private retention, the original private/task encoder remains
fully trainable and its task-plane response is not subtracted. A frozen copy
anchors only the extra common increment; it is not a detection teacher loss.
"""
import copy
import torch
from mmdet.models.builder import HEADS
from .prototype_common_upstream_head import PrototypeCommonUpstreamBBoxHead


@HEADS.register_module()
class PrototypeAnchoredIncrementBBoxHead(PrototypeCommonUpstreamBBoxHead):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.anchor_shared_fcs = copy.deepcopy(self.common_shared_fcs).requires_grad_(False)
        self.anchor_fc_cls = copy.deepcopy(self.common_fc_cls).requires_grad_(False)
        self._anchor = None

    @torch.no_grad()
    def _prepare(self,texts):
        ready = bool(self.dual_ready)
        super()._prepare(texts)
        if not ready:
            for source,target in ((self.common_shared_fcs,self.anchor_shared_fcs),
                                  (self.common_fc_cls,self.anchor_fc_cls)):
                for a,b in zip(source.parameters(),target.parameters()):
                    b.copy_(a)

    def _begin(self,x,texts,training):
        super()._begin(x,texts,training)
        # No no_grad/detach: common-anchor input Jacobians must cancel at
        # initialization. Anchor parameters alone are frozen.
        h = x.flatten(1)
        for layer in self.anchor_shared_fcs:
            h = self.relu(layer(h))
        self._anchor = self.anchor_fc_cls(h)

    def _end(self):
        super()._end()
        self._anchor = None

    def _compose(self,module,inputs,private):
        if self._common is None:
            return
        if self._anchor is None:
            raise RuntimeError('Missing frozen increment anchor')
        with torch.autocast(device_type=private.device.type,enabled=False):
            increment = self._project(self._common.float()-self._anchor.float())
            combined = private.float()+increment
            common = self._project(private)+increment
            residual = private.float()-self._project(private)
            total = combined.square().sum().clamp_min(1e-12)
            correction = (residual@self.private_task_readout.float().T)@self.dual_basis.float().T
            self._dual_stats = dict(
                proto_dual_rank=total.new_tensor(4.),
                proto_dual_common_energy=(common.square().sum()/total).detach(),
                proto_dual_private_energy=(residual.square().sum()/total).detach(),
                proto_dual_orth_error=((common*residual).sum().abs()/total).detach(),
                proto_dual_encoder_difference=((self._common.float()-private.float()).norm()/private.float().norm().clamp_min(1e-12)).detach(),
                proto_common_increment_relative_norm=(increment.norm()/private.float().norm().clamp_min(1e-12)).detach(),
                proto_private_readout_relative_change=(correction.norm()/total.sqrt()).detach(),
                proto_private_readout_weight_norm=self.private_task_readout.detach().norm())
        result = (combined+correction).to(private.dtype)
        if self._intraorth_common is not None:
            observation = self._project(self._intraorth_common)
            self._intraorth_observation = result.detach()+(
                observation-observation.detach()).to(result.dtype)
        return result

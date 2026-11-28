"""Restore a trainable task readout of the explicit private RoI component."""
import torch
from torch import nn
from mmdet.models.builder import HEADS
from .prototype_dual_output_head import PrototypeDualOutputBBoxHead


@HEADS.register_module()
class PrototypePrivateReadoutBBoxHead(PrototypeDualOutputBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Task-span dimension is induced by the existing four directions.
        # Zero initialization preserves the loaded detector and RNG stream.
        self.private_task_readout = nn.Parameter(torch.zeros(4,self.fc_cls.out_features))

    def _compose(self, module, inputs, private):
        combined = super()._compose(module,inputs,private)
        if combined is None:
            return
        with torch.autocast(device_type=private.device.type,enabled=False):
            residual=private.float()-self._project(private)
            correction=(residual @ self.private_task_readout.float().T) @ self.dual_basis.float().T
            self._dual_stats['proto_private_readout_relative_change']=(
                correction.norm()/combined.float().norm().clamp_min(1e-12)).detach()
            self._dual_stats['proto_private_readout_weight_norm']=self.private_task_readout.detach().norm()
        result=combined+correction.to(combined.dtype)
        if self._intraorth_observation is not None:
            # IntraOrth sees the very same forward value but only the inherited
            # common-encoder Jacobian; private readout learns through task/CON.
            self._intraorth_observation=result.detach()+(
                self._intraorth_observation-self._intraorth_observation.detach())
        return result

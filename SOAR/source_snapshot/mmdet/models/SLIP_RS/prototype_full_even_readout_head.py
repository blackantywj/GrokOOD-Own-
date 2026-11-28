"""Sign-symmetric readout of the FULL retained private RoI residual.

Same capacity as the full linear readout. Only the readout's input is
rectified; the detector retains the complete signed private vector.
"""
import torch
from mmdet.models.builder import HEADS
from .prototype_common_upstream_head import PrototypeCommonUpstreamBBoxHead
from .prototype_dual_output_head import PrototypeDualOutputBBoxHead


@HEADS.register_module()
class PrototypeFullEvenReadoutBBoxHead(PrototypeCommonUpstreamBBoxHead):
    def _compose(self, module, inputs, private):
        combined = PrototypeDualOutputBBoxHead._compose(self, module, inputs, private)
        if combined is None:
            return
        with torch.autocast(device_type=private.device.type, enabled=False):
            residual = private.float()-self._project(private)
            correction = (residual.abs()@self.private_task_readout.float().T)@self.dual_basis.float().T
            self._dual_stats['proto_private_readout_relative_change'] = (
                correction.norm()/combined.float().norm().clamp_min(1e-12)).detach()
            self._dual_stats['proto_private_readout_weight_norm'] = self.private_task_readout.detach().norm()
            self._dual_stats['proto_private_readout_input_dim'] = combined.new_tensor(residual.shape[1])
        result = combined+correction.to(combined.dtype)
        if self._intraorth_observation is not None:
            self._intraorth_observation = result.detach()+(
                self._intraorth_observation-self._intraorth_observation.detach())
        return result

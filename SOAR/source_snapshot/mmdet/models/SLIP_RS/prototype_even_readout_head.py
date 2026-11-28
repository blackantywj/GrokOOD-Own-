"""Sign-symmetric private evidence; IntraOrth and full residual remain unchanged."""
import torch
from mmdet.models.builder import HEADS
from .prototype_group_readout_head import PrototypeGroupReadoutBBoxHead
from .prototype_dual_output_head import PrototypeDualOutputBBoxHead


@HEADS.register_module()
class PrototypeEvenReadoutBBoxHead(PrototypeGroupReadoutBBoxHead):
    def _compose(self, module, inputs, private):
        combined = PrototypeDualOutputBBoxHead._compose(self, module, inputs, private)
        if combined is None:
            return
        with torch.autocast(device_type=private.device.type, enabled=False):
            residual = private.float()-self._project(private)
            signed_coordinates = residual@self.private_group_basis.float()
            coordinates = signed_coordinates.abs()
            correction = (coordinates@self.private_task_readout.float().T)@self.dual_basis.float().T
            self._dual_stats['proto_private_readout_relative_change'] = (
                correction.norm()/combined.float().norm().clamp_min(1e-12)).detach()
            self._dual_stats['proto_private_readout_weight_norm'] = self.private_task_readout.detach().norm()
            self._dual_stats['proto_private_group_rank'] = combined.new_tensor(self.private_group_basis.shape[1])
            self._dual_stats['proto_private_group_energy_fraction'] = (
                coordinates.square().sum()/residual.square().sum().clamp_min(1e-12)).detach()
            self._dual_stats['proto_private_group_task_overlap'] = (
                self.dual_basis.float().T@self.private_group_basis.float()).norm().detach()
        result = combined+correction.to(combined.dtype)
        if self._intraorth_observation is not None:
            self._intraorth_observation = result.detach()+(
                self._intraorth_observation-self._intraorth_observation.detach())
        return result

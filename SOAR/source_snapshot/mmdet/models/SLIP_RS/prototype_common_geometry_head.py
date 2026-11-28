"""Geometry readout from the common encoder's unused task complement.

Keep private regression and all semantic paths. Only add W (I-P) z_common
to encoded box deltas, with W initialized to zero without consuming RNG.
Output-space orthogonality is not a guarantee of parameter-space isolation
or non-decreasing known-class AP; both require explicit empirical checks.
"""
import torch
from torch import nn
from torch.nn import functional as F
from mmdet.models.builder import HEADS
from .prototype_source_group_readout_head import SourceGroupEvenReadoutBBoxHead


def complement_box_delta(common, basis, weight):
    """Existing frozen orthonormal task basis; FP32 correction, no new scale."""
    with torch.autocast(device_type=common.device.type, enabled=False):
        common = common.float()
        basis = basis.float()
        complement = common - (common @ basis) @ basis.t()
        return F.linear(complement, weight.float())


@HEADS.register_module()
class SourceGroupCommonGeometryBBoxHead(SourceGroupEvenReadoutBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.fc_reg.out_features != 4:
            raise ValueError('Requires unchanged class-agnostic four-delta regression')
        self.common_geometry_weight = nn.Parameter(
            torch.zeros(4, self.fc_cls.out_features))
        self.fc_reg.register_forward_hook(self._add_common_geometry)

    def _add_common_geometry(self, module, inputs, output):
        if self._common is None:
            return None  # Preserve standalone fc_reg usage outside head.forward.
        correction = complement_box_delta(
            self._common, self.dual_basis, self.common_geometry_weight)
        cast = correction.to(output.dtype)
        updated = output + cast
        self._dual_stats.update(
            geometry_delta_abs=correction.detach().abs().sum()/max(correction.numel(), 1),
            geometry_delta_cast_abs=cast.detach().float().abs().sum()/max(cast.numel(), 1),
            geometry_output_change_abs=(updated.detach().float()-output.detach().float()).abs().sum()/max(output.numel(), 1),
            geometry_weight_norm=self.common_geometry_weight.detach().norm())
        return updated

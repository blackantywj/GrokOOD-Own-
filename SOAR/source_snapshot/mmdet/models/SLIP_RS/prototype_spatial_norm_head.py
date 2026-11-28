"""Keep auxiliary RoI gradient length while selecting its common direction.

For each RoI, P=vv^T and g'=||g||_F gP/||gP||_F if gP is nonzero.
This is the closest vector to g in range(P) with the original norm.
When gP=0, return zero rather than inventing a direction. P is recomputed
per RoI but held fixed for the local backward. This surrogate derivative
is not the derivative of the feature-dependent forward decomposition.
No statement about an AdamW update or semantic invariance follows from it.
"""
import torch
from torch.autograd.function import once_differentiable

from mmdet.models.builder import HEADS
from .prototype_saliency import frozen_axis_input_gradient
from .prototype_spatial_aux_head import PrototypeSpatialAuxBBoxHead
from .prototype_spatial_projected_head import fixed_visual_spatial_prototype


def norm_preserving_common_gradient(gradient, spatial):
    with torch.autocast(device_type=gradient.device.type, enabled=False):
        value = gradient.float().flatten(2)
        direction = spatial.detach().float()
        projected = (value*direction[:, None]).sum(-1, keepdim=True)*direction[:, None]
        incoming_norm = value.flatten(1).norm(dim=1, keepdim=True)
        projected_norm = projected.flatten(1).norm(dim=1, keepdim=True)
        # Exact zero is the only fallback. No threshold or fitted coefficient.
        nonzero = projected_norm > 0
        denominator = torch.where(nonzero, projected_norm, torch.ones_like(projected_norm))
        output = projected/denominator[:, :, None]*incoming_norm[:, :, None]
        output_norm = output.flatten(1).norm(dim=1, keepdim=True)
        twice = (output*direction[:, None]).sum(-1, keepdim=True)*direction[:, None]
        finite = torch.isfinite(value).all() & torch.isfinite(output).all()
        safe_incoming = incoming_norm.clamp_min(torch.finfo(torch.float32).tiny)
        relative_error = torch.where(nonzero, (output_norm-incoming_norm).abs()/safe_incoming,
                                     torch.zeros_like(incoming_norm))
        statistics = dict(incoming_norm=value.norm(), output_norm=output.norm(),
            maximum_active_norm_relative_error=relative_error.max(),
            private_leak_relative=(output-twice).norm()/output.norm().clamp_min(1e-12),
            zero_projection_fraction=(~nonzero & (incoming_norm > 0)).float().mean(),
            unscaled_projection_retention=projected.norm()/value.norm().clamp_min(1e-12),
            nonfinite_gradient=(~finite).float())
    return output.reshape_as(gradient).to(gradient.dtype), {
        key: item.detach() for key, item in statistics.items()}


class _CommonDirectionBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, feature, common_value, spatial, observations):
        ctx.save_for_backward(spatial)
        ctx.observations = observations
        return common_value

    @staticmethod
    @once_differentiable
    def backward(ctx, incoming):
        spatial, = ctx.saved_tensors
        output, statistics = norm_preserving_common_gradient(incoming, spatial)
        ctx.observations.update(statistics)
        return output, None, None, None


@HEADS.register_module()
class PrototypeSpatialNormBBoxHead(PrototypeSpatialAuxBBoxHead):
    def _common_map(self, x):
        self._prepare_spatial_reference()
        attribution = frozen_axis_input_gradient(x, self.reference_shared_fcs,
            self.spatial_aux_classifier_weight, self.frozen_visual_task_axis)
        common, _, spatial, self._spatial_aux_stats = fixed_visual_spatial_prototype(x, attribution)
        self._norm_projection_previous_stats = getattr(self, '_norm_projection_gradient_stats', {})
        self._norm_projection_gradient_stats = {}
        return _CommonDirectionBackward.apply(x, common.detach(), spatial,
                                               self._norm_projection_gradient_stats)

    def loss(self, *args, **kwargs):
        result = super().loss(*args, **kwargs)
        # Explicitly previous-batch, observation-only diagnostics. Nonfinite
        # gradients themselves are never masked; the existing AMP handles them.
        for name, value in getattr(self, '_norm_projection_previous_stats', {}).items():
            result['proto_norm_previous_'+name] = torch.nan_to_num(value,
                nan=0., posinf=0., neginf=0.)
        return result

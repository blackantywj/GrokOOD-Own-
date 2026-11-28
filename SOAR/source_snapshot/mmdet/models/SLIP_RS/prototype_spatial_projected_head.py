"""Same per-object spatial prototype, a locally fixed auxiliary projector.

Recompute v for every RoI using current features and frozen visual evidence,
but detach v for backward. C=X vv^T, R=X-C are exact complementary maps.
CON/IntraOrth's incoming RoI gradient G becomes G vv^T; main detection stays full.
This is an intentional surrogate derivative, not the full derivative of a
feature-dependent projection. The bound is local, not about AdamW or AP.
"""
import math

import torch
from mmdet.models.builder import HEADS
from .prototype_spatial_aux_head import PrototypeSpatialAuxBBoxHead
from .prototype_saliency import frozen_axis_input_gradient


def fixed_visual_spatial_prototype(x, teacher_gradient):
    if x.dim() != 4 or x.shape != teacher_gradient.shape:
        raise ValueError('Expected equal NCHW RoI maps and attribution gradients')
    with torch.autocast(device_type=x.device.type, enabled=False):
        value = x.float().flatten(2)
        with torch.no_grad():
            evidence = (x.float()*teacher_gradient.detach().float()).sum(1).flatten(1)
            positive = evidence.relu()
            norm = positive.norm(dim=1, keepdim=True)
            tiny = torch.finfo(torch.float32).tiny
            spatial = torch.where(norm > 0, positive/norm.clamp_min(tiny),
                torch.full_like(positive, 1/math.sqrt(positive.shape[1])))
        prototype = (value*spatial[:, None, :]).sum(-1, keepdim=True)
        common = (prototype*spatial[:, None, :]).reshape_as(x)
        residual = x.float()-common
        total = x.float().square().sum().clamp_min(1e-12)
        stats = dict(
            proto_saliency_common_energy=common.square().sum()/total,
            proto_saliency_private_energy=residual.square().sum()/total,
            proto_saliency_orth_error=(common*residual).sum().abs()/total,
            proto_saliency_reconstruction_error=(common+residual-x.float()).norm()/total.sqrt(),
            proto_saliency_uniform_fallback=(norm == 0).float().mean(),
            proto_saliency_positive_fraction=(evidence > 0).float().mean(),
            proto_saliency_effective_locations=(1/spatial.pow(4).sum(-1)).mean())
    return common, residual, spatial, {k: v.detach() for k, v in stats.items()}


@HEADS.register_module()
class PrototypeSpatialProjectedBBoxHead(PrototypeSpatialAuxBBoxHead):
    def _common_map(self, x):
        self._prepare_spatial_reference()
        attribution = frozen_axis_input_gradient(x, self.reference_shared_fcs,
            self.spatial_aux_classifier_weight, self.frozen_visual_task_axis)
        common, _, spatial, self._spatial_aux_stats = fixed_visual_spatial_prototype(x, attribution)
        self._spatial_projection_gradient_stats = {}
        if common.requires_grad:
            def observe(incoming):
                with torch.no_grad():
                    gradient = incoming.float().flatten(2)
                    projected = (gradient*spatial[:, None]).sum(-1, keepdim=True)*spatial[:, None]
                    projected_again = (projected*spatial[:, None]).sum(-1, keepdim=True)*spatial[:, None]
                    self._spatial_projection_gradient_stats = dict(
                        incoming_norm=gradient.norm(), projected_norm=projected.norm(),
                        private_leak_norm=(projected-projected_again).norm())
            common.register_hook(observe)
        return common


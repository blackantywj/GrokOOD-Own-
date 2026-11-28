"""Object-local prototype from a frozen visual-axis attribution.

This module contains only tensor operations, no detector or registration.
The common map is an orthogonal rank-one spatial projection, with residual
details reconstructed exactly. Foreground semantics remain a hypothesis
to verify on real RoIs, not a consequence of orthogonality alone.
"""
import math
import torch
from torch.nn import functional as F


@torch.no_grad()
def frozen_axis_input_gradient(x, shared_fcs, classifier_weight, axis):
    """Analytic input gradient of a dot fc0(ReLU-MLP0(X)), in FP32.

Teacher parameters are not differentiated. ReLU masks are piecewise constant
away from their nondifferentiable boundaries. No labels or text are used.
"""
    with torch.autocast(device_type=x.device.type, enabled=False):
        value = x.detach().float().flatten(1)
        masks = []
        for layer in shared_fcs:
            value = F.linear(value, layer.weight.float(),
                             None if layer.bias is None else layer.bias.float())
            masks.append(value > 0)
            value = value.relu()
        gradient = (axis.detach().float() @ classifier_weight.detach().float()).expand(x.shape[0], -1)
        for layer, mask in zip(reversed(shared_fcs), reversed(masks)):
            gradient = (gradient*mask) @ layer.weight.float()
        return gradient.reshape_as(x)


def visual_spatial_prototype(x, teacher_gradient):
    """Project each RoI onto its own positive visual-evidence spatial pattern.

v is normalized positive gradient-times-activation evidence across locations.
For each RoI/channel, C = X v v^T and R = X-C. If all evidence is nonpositive,
use the uniform unit vector (ordinary spatial mean). This is a zero-evidence
fallback, not a learned gate or a tuned foreground threshold. The attribution
gradient is detached; X still differentiates through the projection and v.
"""
    if x.dim() != 4 or x.shape != teacher_gradient.shape:
        raise ValueError('Expected equal NCHW RoI maps and attribution gradients')
    with torch.autocast(device_type=x.device.type, enabled=False):
        value = x.float().flatten(2)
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
    return common, residual, {k:v.detach() for k,v in stats.items()}

"""Route auxiliary gradients through a frozen visual-prototype subspace.

The detector keeps its complete feature and original classifier. This module
changes only the Jacobian of the auxiliary view, not its value. It provides
local feature/linear-weight protection, not a guarantee about AdamW updates
or the shared backbone's finite parameter changes.
"""
import torch
from torch import nn
from torch.nn import functional as F


class PrototypeGradientSplit(nn.Module):
    def __init__(self, feature_dim):
        super().__init__()
        self.register_buffer('basis', torch.zeros(feature_dim, 2))
        self.register_buffer('rank', torch.zeros((), dtype=torch.long))
        self.register_buffer('ready', torch.zeros((), dtype=torch.bool))
        self.last_stats = {}

    @torch.no_grad()
    def prepare(self, weight, foreground, background, axis):
        """Call after checkpoint loading, before the first optimizer step.

        Pull the discriminant and foreground/background midpoint through the
        initial semantic classifier. Their span has at most two dimensions;
        rank follows numerical independence, never a tuned rank parameter.
        """
        if bool(self.ready.item()):
            return
        weight = weight.detach().double()
        directions = (axis.detach().double(),
                      foreground.detach().double() + background.detach().double())
        columns = []
        for direction in directions:
            value = weight.t() @ direction.to(weight.device)
            initial_norm = value.norm()
            for previous in columns:
                value = value - torch.dot(previous, value) * previous
            # A second pass avoids loss of orthogonality for near collinearity.
            for previous in columns:
                value = value - torch.dot(previous, value) * previous
            if value.norm() > torch.finfo(weight.dtype).eps * 1024 * initial_norm.clamp_min(1):
                columns.append(value / value.norm())
        if not columns:
            raise ValueError('Visual prototypes have zero pullback through fc_cls')
        self.basis.zero_()
        self.basis[:, :len(columns)].copy_(torch.stack(columns, dim=1))
        self.rank.fill_(len(columns))
        self.ready.fill_(True)

    def components(self, feature):
        if not bool(self.ready.item()):
            raise RuntimeError('Prepare prototype split after loading the checkpoint')
        # Shared RoI activations use FP16. Project/subtract in FP32 so
        # rounding does not leak into the orthogonal complement.
        dtype = (torch.float32 if feature.dtype in
                 (torch.float16, torch.bfloat16) else feature.dtype)
        with torch.autocast(device_type=feature.device.type, enabled=False):
            value = feature.to(dtype=dtype)
            basis = self.basis.to(device=feature.device, dtype=dtype)
            common = (value @ basis) @ basis.t()
            return common, value - common

    def forward(self, feature, weight, bias, detector_embedding):
        common, residual = self.components(feature)
        with torch.autocast(device_type=feature.device.type, enabled=False):
            common_embedding = F.linear(
                common, weight.to(common.dtype),
                None if bias is None else bias.to(common.dtype))
        # Exactly equal forward values, including float32/AMP rounding of
        # the original classifier. Only the common path has an auxiliary
        # gradient; the detector's own graph remains completely untouched.
        auxiliary = detector_embedding.detach() + (
            common_embedding - common_embedding.detach()).to(detector_embedding.dtype)
        with torch.no_grad():
            total = feature.float().square().sum().clamp_min(1e-12)
            self.last_stats.update({
                'proto_split_rank': self.rank.float().detach(),
                'proto_split_common_energy': common.float().square().sum() / total,
                'proto_split_residual_energy': residual.float().square().sum() / total,
                'proto_split_reconstruction_error': (
                    common + residual - feature.float()).float().norm() / total.sqrt(),
            })
        if auxiliary.requires_grad:
            # These backward diagnostics are reported on the next forward.
            # They describe combined CON/IntraOrth gradients, not a separate IntraOrth
            # gradient or a guarantee after the AdamW preconditioner.
            def record_gradient(gradient):
                with torch.no_grad():
                    basis = self.basis.float()
                    original = gradient.float() @ weight.detach().float()
                    routed = (original @ basis) @ basis.t()
                    self.last_stats['proto_aux_grad_retained'] = (
                        routed.norm() / original.norm().clamp_min(1e-12))
                    self.last_stats['proto_aux_grad_nonzero'] = (
                        routed.norm() > 0).float()
                return gradient
            auxiliary.register_hook(record_gradient)
        return auxiliary

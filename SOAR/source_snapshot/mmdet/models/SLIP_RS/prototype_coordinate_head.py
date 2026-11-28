"""Explicit common/residual classifier coordinates for independent Adam moments.

Unlike projection of a gradient in ambient coordinates, auxiliary gradients
are exactly zero in the residual parameter block. Detection still trains
the entire classifier, MLP and backbone. This is a full-rank orthogonal
reparameterization, not a low-rank adapter or a new inference branch.
"""
import torch
from torch import nn
from torch.nn import functional as F

from mmdet.models.builder import HEADS
from .prototype_gradient_split import PrototypeGradientSplit
from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead


class PrototypeCoordinateLinear(nn.Module):
    def __init__(self, source):
        super().__init__()
        # Reuse parameters, so optimizer construction/checkpoint key names
        # and RNG consumption are unchanged. No new learnable coefficient.
        self.weight = source.weight
        self.bias = source.bias
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.register_buffer('coordinate_basis', torch.zeros(
            self.in_features, self.in_features))
        self.register_buffer('coordinate_ready', torch.zeros((), dtype=torch.bool))
        self.register_buffer('coordinate_rank', torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def prepare(self, foreground, background, axis):
        if bool(self.coordinate_ready.item()):
            return
        builder = PrototypeGradientSplit(self.in_features).to(self.weight.device)
        builder.prepare(self.weight, foreground, background, axis)
        rank = int(builder.rank.item())
        with torch.autocast(device_type=self.weight.device.type, enabled=False):
            basis = torch.linalg.qr(
                builder.basis[:, :rank].double(), mode='complete').Q.float()
            self.coordinate_basis.copy_(basis)
            # The optimizer has not taken a step yet. There are no existing
            # Adam moments to rotate. Original checkpoint W becomes WQ.
            self.weight.copy_(self.weight.float() @ basis)
        self.coordinate_rank.fill_(rank)
        self.coordinate_ready.fill_(True)

    def effective_weight(self):
        if not bool(self.coordinate_ready.item()):
            raise RuntimeError('Prepare coordinates after loading the checkpoint')
        with torch.autocast(device_type=self.weight.device.type, enabled=False):
            return self.weight.float() @ self.coordinate_basis.float().t()

    def forward(self, feature):
        # Reconstruct the full matrix in FP32 before the normal AMP linear.
        # This avoids quantizing a separate rotated FP16 activation. The
        # original W is preserved mathematically at initialization, up to
        # the measured floating-point reparameterization tolerance.
        return F.linear(feature, self.effective_weight(), self.bias)


class CoordinateAuxiliaryView(PrototypeGradientSplit):
    @torch.no_grad()
    def set_coordinates(self, coordinate_basis, rank):
        if bool(self.ready.item()):
            return
        self.basis.zero_()
        self.basis[:, :rank].copy_(coordinate_basis[:, :rank])
        self.rank.fill_(rank)
        self.ready.fill_(True)

    def prepare(self, *args):
        if not bool(self.ready.item()):
            raise RuntimeError('Head must set coordinates before its first forward')

    def forward(self, feature, weight, bias, detector_embedding):
        common, residual = self.components(feature)
        rank = int(self.rank.item())
        with torch.autocast(device_type=feature.device.type, enabled=False):
            coordinates = feature.float() @ self.basis[:, :rank].float()
            common_embedding = F.linear(coordinates, weight[:, :rank].float(),
                                        None if bias is None else bias.float())
        auxiliary = detector_embedding.detach() + (
            common_embedding - common_embedding.detach()).to(detector_embedding.dtype)
        with torch.no_grad():
            total = feature.float().square().sum().clamp_min(1e-12)
            self.last_stats.update({
                'proto_split_rank': self.rank.float().detach(),
                'proto_split_common_energy': common.square().sum() / total,
                'proto_split_residual_energy': residual.square().sum() / total,
                'proto_split_reconstruction_error': (
                    common + residual - feature.float()).norm() / total.sqrt(),
            })
        if auxiliary.requires_grad:
            def record_gradient(gradient):
                with torch.no_grad():
                    all_coordinates = gradient.float() @ weight.detach().float()
                    selected = all_coordinates[:, :rank]
                    self.last_stats['proto_aux_grad_retained'] = (
                        selected.norm() / all_coordinates.norm().clamp_min(1e-12))
                    self.last_stats['proto_aux_grad_nonzero'] = (selected.norm() > 0).float()
                return gradient
            auxiliary.register_hook(record_gradient)
        return auxiliary


@HEADS.register_module()
class PrototypeCoordinateBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, *args, **kwargs):
        if not kwargs.get('dosl_prototype_gradient_split', False):
            raise ValueError('Coordinate head requires explicit prototype split')
        super().__init__(*args, **kwargs)
        self.fc_cls = PrototypeCoordinateLinear(self.fc_cls)
        self.prototype_gradient_split = CoordinateAuxiliaryView(self.fc_out_channels)

    def _prepare_coordinates(self):
        self.fc_cls.prepare(self.frozen_visual_pos_proto,
                            self.frozen_visual_neg_proto,
                            self.frozen_visual_task_axis)
        self.prototype_gradient_split.set_coordinates(
            self.fc_cls.coordinate_basis, int(self.fc_cls.coordinate_rank.item()))

    def forward(self, *args, **kwargs):
        self._prepare_coordinates()
        return super().forward(*args, **kwargs)

    def forward_test(self, *args, **kwargs):
        self._prepare_coordinates()
        return super().forward_test(*args, **kwargs)

"""Fixed twofold same-box sampling, learned only in the private input path."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from mmdet.models.builder import HEADS
from .prototype_even_readout_head import PrototypeEvenReadoutBBoxHead
from .slip_rs_roi_head import SLIP_RS_RoIHead


def haar_subbin_components(context):
    """Return three signed phases, ordered horizontal, vertical, diagonal."""
    if (context.ndim != 4 or context.shape[-2] != context.shape[-1]
            or context.shape[-1] < 2 or context.shape[-1] % 2):
        raise ValueError('Require N x C x (2*bins) x (2*bins) context')
    with torch.autocast(device_type=context.device.type, enabled=False):
        x = context if context.dtype == torch.float64 else context.float()
        a, b = x[:, :, 0::2, 0::2], x[:, :, 0::2, 1::2]
        c, d = x[:, :, 1::2, 0::2], x[:, :, 1::2, 1::2]
        return torch.cat(((a-b+c-d)/2, (a+b-c-d)/2, (a-b-c+d)/2), dim=1)


@HEADS.register_module()
class PrototypeSubbinPhaseBBoxHead(PrototypeEvenReadoutBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Functional convolution avoids constructor RNG draws before zeroing.
        self.phase_weight = nn.Parameter(torch.zeros(
            self.in_channels, 3*self.in_channels, 1, 1))
        self._subbin_context = self._subbin_original = None
        self._subbin_stats = {}

    def set_subbin_context(self, context):
        self._subbin_context = context

    def clear_subbin_context(self):
        self._subbin_context = self._subbin_original = None

    def _private_input(self, x):
        if x.ndim != 4 or x.shape[-2] != x.shape[-1]:
            raise ValueError('Require square N x C x bins x bins input')
        context = self._subbin_context
        expected = (x.shape[0], x.shape[1], 2*x.shape[2], 2*x.shape[3])
        if (context is None or tuple(context.shape) != expected
                or context.device != x.device):
            raise ValueError('Missing or mismatched same-box subbin context')
        self._subbin_original = x
        with torch.autocast(device_type=x.device.type, enabled=False):
            detail = haar_subbin_components(context).float()
            correction = F.conv2d(detail, self.phase_weight.float())
            private = (x.float()+correction).to(x.dtype)
            denominator = x.detach().float().norm().clamp_min(1e-12)
            self._subbin_stats = dict(
                subbin_roi_count=x.new_tensor(float(len(x))),
                subbin_detail_relative_rms=(detail.detach().norm()/3**.5)/denominator,
                subbin_correction_precast_ratio=correction.detach().norm()/denominator,
                subbin_correction_postcast_ratio=(private.detach().float()-x.detach().float()).norm()/denominator,
                subbin_weight_norm=self.phase_weight.detach().float().norm(),
                subbin_weight_max_abs=self.phase_weight.detach().float().abs().max())
        return private

    def _begin(self, x, texts, training):
        if self._subbin_original is None:
            raise RuntimeError('Original common input was not supplied')
        # Parent forward receives Xp for shared_fcs/fc_reg.  Only _begin is
        # redirected to original X; original common/upstream IntraOrth is retained.
        super()._begin(self._subbin_original, texts, training)

    def forward(self, x, *args, **kwargs):
        try:
            private = self._private_input(x)
            return super().forward(private, *args, **kwargs)
        finally:
            self._end()
            self.clear_subbin_context()

    def forward_test(self, x, *args, **kwargs):
        try:
            private = self._private_input(x)
            return super().forward_test(private, *args, **kwargs)
        finally:
            self._end()
            self.clear_subbin_context()

    def loss(self, *args, **kwargs):
        result = super().loss(*args, **kwargs)
        result.update(self._subbin_stats)
        return result


@HEADS.register_module()
class PrototypeSubbinPhaseRoIHead(SLIP_RS_RoIHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.bbox_head, PrototypeSubbinPhaseBBoxHead):
            raise TypeError('Require PrototypeSubbinPhaseBBoxHead')
        extractor = self.bbox_roi_extractor
        sizes = [tuple(layer.output_size) for layer in extractor.roi_layers]
        if (not sizes or any(s != sizes[0] for s in sizes)
                or sizes[0][0] != sizes[0][1]
                or not hasattr(extractor, 'map_roi_levels')):
            raise ValueError('Require square SingleRoIExtractor layers')
        self.subbin_bins = sizes[0][0]
        self.subbin_roi_layers = copy.deepcopy(extractor.roi_layers)
        for layer in self.subbin_roi_layers:
            if (getattr(layer, 'pool_mode', None) != 'avg'
                    or getattr(layer, 'aligned', None) is not True
                    or getattr(layer, 'sampling_ratio', None) != 0):
                raise ValueError('Subbin research requires average RoIAlign '
                                 'with aligned=True and sampling_ratio=0')
            layer.output_size = (2*self.subbin_bins, 2*self.subbin_bins)
        self._subbin_active = False
        extractor.register_forward_hook(self._provide_subbin_context)

    def _provide_subbin_context(self, extractor, inputs, original):
        if not self._subbin_active:
            return None
        features, rois = inputs[:2]
        levels = extractor.map_roi_levels(rois.float(), len(features))
        with torch.autocast(device_type=original.device.type, enabled=False):
            context = original.new_zeros((len(rois), original.shape[1],
                2*self.subbin_bins, 2*self.subbin_bins), dtype=torch.float32)
            for level, layer in enumerate(self.subbin_roi_layers[:len(features)]):
                indices = torch.nonzero(levels == level, as_tuple=False).flatten()
                if indices.numel():
                    context[indices] = layer(features[level].float(), rois[indices].float())
        self.bbox_head.set_subbin_context(context)
        return None

    def _bbox_forward(self, *args, **kwargs):
        self._subbin_active = True
        try:
            return super()._bbox_forward(*args, **kwargs)
        finally:
            self._subbin_active = False
            self.bbox_head.clear_subbin_context()

    def _bbox_forward_test(self, *args, **kwargs):
        self._subbin_active = True
        try:
            return super()._bbox_forward_test(*args, **kwargs)
        finally:
            self._subbin_active = False
            self.bbox_head.clear_subbin_context()

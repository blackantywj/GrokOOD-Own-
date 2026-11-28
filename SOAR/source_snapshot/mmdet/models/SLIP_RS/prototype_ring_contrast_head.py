"""One-bin exterior evidence in the common input; original private path stays.

The only new parameter is a static channelwise residual coefficient.  Neither
the losses nor the common/private output composition is changed.  Exterior
RoIs remain unclipped and use MMCV RoIAlign's original boundary convention;
Coons affine cancellation is claimed only away from image/padding boundaries.
"""
import copy

import torch
from torch import nn

from mmdet.models.builder import HEADS
from .prototype_even_readout_head import PrototypeEvenReadoutBBoxHead
from .slip_rs_roi_head import SLIP_RS_RoIHead


def coons_background(context):
    """Interpolate four exterior sides, ignoring every interior observation."""
    if (context.ndim != 4 or context.shape[-1] != context.shape[-2]
            or context.shape[-1] < 3):
        raise ValueError('Context must be N x C x (bins+2) x (bins+2)')
    bins = context.shape[-1] - 2
    with torch.autocast(device_type=context.device.type, enabled=False):
        # Keep double precision for mathematical tests; ordinary AMP inputs
        # use FP32 interpolation and addition, then the original input dtype.
        value = context if context.dtype == torch.float64 else context.float()
        fraction = torch.arange(1, bins + 1, device=value.device,
                                dtype=value.dtype) / (bins + 1)
        u = fraction.view(1, 1, 1, bins)
        v = fraction.view(1, 1, bins, 1)
        left = value[:, :, 1:-1, :1]
        right = value[:, :, 1:-1, -1:]
        top = value[:, :, :1, 1:-1]
        bottom = value[:, :, -1:, 1:-1]
        corners = ((1-u)*(1-v)*value[:, :, :1, :1]
                   + u*(1-v)*value[:, :, :1, -1:]
                   + (1-u)*v*value[:, :, -1:, :1]
                   + u*v*value[:, :, -1:, -1:])
        return (1-u)*left + u*right + (1-v)*top + v*bottom - corners


def expand_rois_one_bin(rois, bins):
    """Expand each side by one ORIGINAL bin, without clipping or level remap."""
    if (not isinstance(bins, int) or isinstance(bins, bool) or bins < 1
            or rois.ndim != 2 or rois.shape[1] != 5):
        raise ValueError('Require positive integer bins and N x 5 RoIs')
    value = rois.float().clone()
    width = (value[:, 3] - value[:, 1]) / bins
    height = (value[:, 4] - value[:, 2]) / bins
    value[:, 1] -= width
    value[:, 2] -= height
    value[:, 3] += width
    value[:, 4] += height
    return value


@HEADS.register_module()
class PrototypeRingContrastBBoxHead(PrototypeEvenReadoutBBoxHead):
    """Learn X_common = X + theta * (X - Coons(exterior))."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # No initialization RNG draw and no additional learned loss or gate.
        self.ring_gain = nn.Parameter(torch.zeros(self.in_channels))
        self._ring_context = None
        self._ring_outside_fraction = None
        self._ring_stats = {}

    def set_ring_context(self, context):
        self._ring_context = context

    def clear_ring_context(self):
        self._ring_context = None
        self._ring_outside_fraction = None

    def _begin(self, x, texts, training):
        context = self._ring_context
        if context is None:
            raise ValueError('Common ring path requires the matching exterior RoIs')
        if x.ndim != 4 or x.shape[-1] != x.shape[-2]:
            raise ValueError('Original RoI features must be N x C x bins x bins')
        expected = (x.shape[0], x.shape[1], x.shape[2]+2, x.shape[3]+2)
        if tuple(context.shape) != expected or context.device != x.device:
            raise ValueError('Exterior context does not match the original RoIs')
        self._prepare(texts)
        with torch.autocast(device_type=x.device.type, enabled=False):
            contrast = x.float() - coons_background(context).float()
            correction = self.ring_gain.float()[None, :, None, None] * contrast
            common_input = (x.float() + correction).to(x.dtype)
            denominator = x.detach().float().norm().clamp_min(1e-12)
            self._ring_stats = dict(
                ring_roi_count=x.new_tensor(float(len(x))),
                ring_contrast_relative_rms=contrast.detach().norm()/denominator,
                ring_correction_precast_ratio=correction.detach().norm()/denominator,
                ring_correction_postcast_ratio=(
                    common_input.detach().float()-x.detach().float()).norm()/denominator,
                ring_outside_fraction=(x.new_zeros(())
                    if self._ring_outside_fraction is None
                    else self._ring_outside_fraction.detach()),
                ring_gain_min=self.ring_gain.detach().float().min(),
                ring_gain_max=self.ring_gain.detach().float().max(),
                ring_gain_norm=self.ring_gain.detach().float().norm())
        self._common = self._encode_common(common_input)
        # Keep the reference common-only IntraOrth Jacobian, including its input.
        self._intraorth_common = self._common if training else None

    def forward(self, *args, **kwargs):
        # The parent calls _begin before entering its try/finally.  This outer
        # guard also clears state when validation or prompt preparation fails.
        try:
            return super().forward(*args, **kwargs)
        finally:
            self._end()
            self.clear_ring_context()

    def forward_test(self, *args, **kwargs):
        try:
            return super().forward_test(*args, **kwargs)
        finally:
            self._end()
            self.clear_ring_context()

    def loss(self, *args, **kwargs):
        result = super().loss(*args, **kwargs)
        result.update(self._ring_stats)
        return result


@HEADS.register_module()
class PrototypeRingContrastRoIHead(SLIP_RS_RoIHead):
    """Observe exterior at original FPN levels, leaving original pooling intact."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.bbox_head, PrototypeRingContrastBBoxHead):
            raise TypeError('Ring RoI head requires RingContrastBBoxHead')
        extractor = self.bbox_roi_extractor
        sizes = [tuple(layer.output_size) for layer in extractor.roi_layers]
        if (not sizes or any(size != sizes[0] for size in sizes)
                or sizes[0][0] != sizes[0][1]
                or not hasattr(extractor, 'map_roi_levels')):
            raise ValueError('Require square same-size SingleRoIExtractor layers')
        self.ring_bins = sizes[0][0]
        self.ring_roi_layers = copy.deepcopy(extractor.roi_layers)
        for layer in self.ring_roi_layers:
            if getattr(layer, 'pool_mode', None) != 'avg':
                raise ValueError('Coons context requires average RoIAlign')
            layer.output_size = (self.ring_bins+2, self.ring_bins+2)
        self._ring_active = False
        self._ring_image_shapes = None
        extractor.register_forward_hook(self._provide_ring_context)

    def _provide_ring_context(self, extractor, inputs, original):
        if not self._ring_active:
            return None
        features, rois = inputs[:2]
        expanded = expand_rois_one_bin(rois, self.ring_bins)
        levels = extractor.map_roi_levels(rois.float(), len(features))
        # RoIAlign requires matching feature/coordinate dtypes.  Explicit FP32
        # agrees with the reference extractor's force_fp32 sampling convention.
        with torch.autocast(device_type=original.device.type, enabled=False):
            context = original.new_zeros(
                (len(rois), original.shape[1], self.ring_bins+2, self.ring_bins+2),
                dtype=torch.float32)
            for level, layer in enumerate(self.ring_roi_layers[:len(features)]):
                indices = torch.nonzero(levels == level, as_tuple=False).flatten()
                if indices.numel():
                    context[indices] = layer(features[level].float(), expanded[indices])
            # This is the fraction of expanded RECTANGLES crossing the true
            # resized image, not a count of zero-valued feature samples.  The
            # normal public train/test entry points always supply img_shape.
            outside = expanded.new_zeros((len(rois),), dtype=torch.bool)
            shapes = self._ring_image_shapes
            if shapes is not None:
                for image_index, shape in enumerate(shapes):
                    mask = rois[:, 0] == image_index
                    outside |= mask & ((expanded[:, 1] < 0) | (expanded[:, 2] < 0)
                        | (expanded[:, 3] > shape[1]) | (expanded[:, 4] > shape[0]))
            fraction = (outside.float().mean() if len(rois)
                        else context.new_zeros(()))
        self.bbox_head.set_ring_context(context)
        self.bbox_head._ring_outside_fraction = fraction
        # Never substitute the 9x9 central block for original X.
        return None

    def _bbox_forward(self, *args, **kwargs):
        self._ring_active = True
        try:
            return super()._bbox_forward(*args, **kwargs)
        finally:
            self._ring_active = False
            self.bbox_head.clear_ring_context()

    def _bbox_forward_test(self, *args, **kwargs):
        self._ring_active = True
        try:
            return super()._bbox_forward_test(*args, **kwargs)
        finally:
            self._ring_active = False
            self.bbox_head.clear_ring_context()

    def forward_train(self, x, img_metas, *args, **kwargs):
        self._ring_image_shapes = tuple(meta['img_shape'] for meta in img_metas)
        try:
            return super().forward_train(x, img_metas, *args, **kwargs)
        finally:
            self._ring_image_shapes = None
            self.bbox_head.clear_ring_context()

    def simple_test_bboxes(self, x, img_metas, *args, **kwargs):
        self._ring_image_shapes = tuple(meta['img_shape'] for meta in img_metas)
        try:
            return super().simple_test_bboxes(x, img_metas, *args, **kwargs)
        finally:
            self._ring_image_shapes = None
            self.bbox_head.clear_ring_context()

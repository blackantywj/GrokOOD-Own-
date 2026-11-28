"""One re-extraction for an object prototype; original sampling/NMS remain.

Coordinates come only from the existing class-agnostic regressor. They are
detached (RoIAlign does not optimize coordinates), clipped with the same
image shape used by the original decoder, and used in both train/test.
No GT/domain/text information selects or refines the prototype crop.
"""
import torch
from mmdet.models.builder import HEADS
from .prototype_box_aligned_head import PrototypeBoxAlignedBBoxHead
from .slip_rs_roi_head import SLIP_RS_RoIHead


@HEADS.register_module()
class PrototypeBoxAlignedRoIHead(SLIP_RS_RoIHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.bbox_head, PrototypeBoxAlignedBBoxHead):
            raise TypeError('Requires PrototypeBoxAlignedBBoxHead')
        self._image_shapes = None
        self._align_active = False
        self._extracting_aligned = False
        self.bbox_roi_extractor.register_forward_hook(self._provide_aligned_map)

    @torch.no_grad()
    def _refine_coordinates(self, original, rois):
        if self._image_shapes is None:
            raise RuntimeError('Image shapes required for original decoder clipping')
        head = self.bbox_head
        # A no-grad first call must not cache requires_grad=False casts of
        # weights subsequently reused by the trainable detector. Keep the
        # caller's AMP precision but isolate this coordinate-only prepass.
        with torch.autocast(device_type=original.device.type,
                enabled=torch.is_autocast_enabled(original.device.type),
                dtype=torch.get_autocast_dtype(original.device.type),
                cache_enabled=False):
            value = original.flatten(1)
            for layer in head.shared_fcs:
                value = head.relu(layer(value))
            delta = head.fc_reg(value)
        refined = rois.float().clone()
        for index, shape in enumerate(self._image_shapes):
            mask = rois[:, 0] == index
            if mask.any():
                refined[mask, 1:] = head.bbox_coder.decode(
                    rois[mask, 1:].float(), delta[mask].float(), max_shape=shape)
        if not torch.isfinite(refined).all():
            raise FloatingPointError('Nonfinite regressed prototype coordinates')
        return refined.detach()

    def _provide_aligned_map(self, extractor, inputs, original):
        if not self._align_active or self._extracting_aligned:
            return None
        features, rois = inputs[:2]
        refined = self._refine_coordinates(original, rois)
        self._extracting_aligned = True
        try:
            aligned = extractor(features, refined)
        finally:
            self._extracting_aligned = False
        self.bbox_head.set_aligned_map(aligned)
        with torch.no_grad():
            if len(rois):
                wh = (rois[:, 3:5]-rois[:, 1:3]).clamp_min(1e-6)
                shift = (refined[:, 1:]-rois[:, 1:].float()).abs()/wh.repeat(1, 2)
                mean_shift = shift.mean()
            else:
                mean_shift = original.sum()*0
            self.bbox_head._boxalign_stats.update(
                proto_boxalign_roi_count=original.new_tensor(float(len(rois))),
                proto_boxalign_coordinate_shift=mean_shift.detach())
        # Keep original output exactly; the main box path still consumes it.
        return None

    def forward_train(self, x, img_metas, *args, **kwargs):
        self._image_shapes = tuple(meta['img_shape'] for meta in img_metas)
        try:
            return super().forward_train(x, img_metas, *args, **kwargs)
        finally:
            self._image_shapes = None

    def simple_test_bboxes(self, x, img_metas, *args, **kwargs):
        self._image_shapes = tuple(meta['img_shape'] for meta in img_metas)
        try:
            return super().simple_test_bboxes(x, img_metas, *args, **kwargs)
        finally:
            self._image_shapes = None

    def _bbox_forward(self, *args, **kwargs):
        self._align_active = True
        try:
            return super()._bbox_forward(*args, **kwargs)
        finally:
            self._align_active = False
            self.bbox_head.clear_aligned_map()

    def _bbox_forward_test(self, *args, **kwargs):
        self._align_active = True
        try:
            return super()._bbox_forward_test(*args, **kwargs)
        finally:
            self._align_active = False
            self.bbox_head.clear_aligned_map()

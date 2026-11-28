"""Replace only the spatial DC prototype by the regressed-box prototype.

For original RoI X and re-extracted RoI Y: C=mean_spatial(Y),
R=X-mean_spatial(X), X_cls=C+R. The regressor still sees X.
Means are per object/channel, never over images or object categories.
This is a geometric decomposition, not a semantic invariance guarantee.
"""
import torch
from mmdet.models.builder import HEADS
from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead


def replace_spatial_prototype(original, aligned):
    if original.dim() != 4 or original.shape != aligned.shape:
        raise ValueError('Expected matching NCHW RoI maps')
    # Stable identity when the two sampled maps are identical.
    common = aligned.mean((-2, -1), keepdim=True)
    old_common = original.mean((-2, -1), keepdim=True)
    return original + (common-old_common), common, original-old_common


@HEADS.register_module()
class PrototypeBoxAlignedBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (not self.dosl_on_cls_embedding or self.num_shared_fcs <= 0 or
                self.use_object_style_norm or self.use_object_style_aux or
                self.use_visual_three_branch or self.dosl_use_dmg_masks or
                self.prototype_gradient_split is not None or
                self.dosl_coordinate_down is not None or self.fc_reg.out_features != 4):
            raise ValueError('Requires the factual single-class shared-MLP reference')
        self._aligned_map = None
        self._aligned_feature = None
        self._boxalign_stats = {}
        self.fc_cls.register_forward_pre_hook(self._classifier_input)

    def set_aligned_map(self, value):
        self._aligned_map = value

    def clear_aligned_map(self):
        self._aligned_map = None
        self._aligned_feature = None

    def _begin(self, x):
        if self._aligned_map is None:
            raise RuntimeError('Use PrototypeBoxAlignedRoIHead to provide refined-box RoIs')
        with torch.autocast(device_type=x.device.type, enabled=False):
            composite, common, residual = replace_spatial_prototype(
                x.float(), self._aligned_map.float())
            energy = x.float().square().sum().clamp_min(1e-12)
            self._boxalign_stats.update(
                proto_boxalign_shift=(
                    (composite-x.float()).norm()/energy.sqrt()).detach(),
                proto_boxalign_private_energy=(residual.square().sum()/energy).detach(),
                proto_boxalign_orth_error=((common*residual).sum().abs()/energy).detach(),
                proto_boxalign_reconstruction_error=(
                    (composite-common-residual).norm()/energy.sqrt()).detach())
        value = composite.to(x.dtype).flatten(1)
        for layer in self.shared_fcs:
            value = self.relu(layer(value))
        self._aligned_feature = value

    def _classifier_input(self, module, inputs):
        if self._aligned_feature is None:
            return inputs
        return (self._aligned_feature,) + inputs[1:]

    def forward(self, x, cls_text_embedding_list, rois,
                dosl_text_anchors=None, roi_domain_labels=None):
        try:
            self._begin(x)
            return super().forward(x, cls_text_embedding_list, rois,
                dosl_text_anchors, roi_domain_labels=roi_domain_labels)
        finally:
            self.clear_aligned_map()

    def forward_test(self, x, cls_text_embedding, rois, dosl_text_anchors=None):
        try:
            self._begin(x)
            return super().forward_test(x, cls_text_embedding, rois, dosl_text_anchors)
        finally:
            self.clear_aligned_map()

    def loss(self, *args, **kwargs):
        result = super().loss(*args, **kwargs)
        result.update(self._boxalign_stats)
        return result

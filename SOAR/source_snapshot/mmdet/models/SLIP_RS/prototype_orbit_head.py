"""Object-local common prototype over all square-grid orientations.

The classifier/CON/IntraOrth observe the mean shared-MLP feature of the eight D4
RoI-grid transformations. Regression observes the original MLP feature,
equal to this prototype plus the orientation residual. No image-level
equivariance of ConvNeXt is assumed or claimed.
"""
import torch
from mmdet.models.builder import HEADS
from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead


def orbit_views(x):
    if x.dim() != 4 or x.shape[-2] != x.shape[-1]:
        raise ValueError('D4 orbit requires square NCHW RoI feature maps')
    return [torch.rot90(x, k, (-2, -1)) for k in range(4)] + [
        torch.rot90(x.flip(-1), k, (-2, -1)) for k in range(4)]


@HEADS.register_module()
class PrototypeOrbitBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (not self.dosl_on_cls_embedding or self.num_shared_fcs <= 0 or
                self.use_object_style_norm or self.use_object_style_aux or
                self.use_visual_three_branch or self.dosl_use_dmg_masks or
                self.prototype_gradient_split is not None or
                self.dosl_coordinate_down is not None):
            raise ValueError('Orbit head requires the unmodified shared-MLP reference')
        self._other_orientations = None
        self._orbit_stats = {}
        self.fc_cls.register_forward_pre_hook(self._prototype_input)

    def _begin(self, x):
        # Reuse the factual orientation from the inherited forward. All
        # transforms share the original parameters and consume no RNG.
        features = []
        for view in orbit_views(x)[1:]:
            value = view.flatten(1)
            for layer in self.shared_fcs:
                value = self.relu(layer(value))
            features.append(value)
        self._other_orientations = features

    def _prototype_input(self, module, inputs):
        if self._other_orientations is None:
            return inputs
        factual = inputs[0]
        with torch.autocast(device_type=factual.device.type, enabled=False):
            features = torch.stack([factual.float()] +
                                   [value.float() for value in self._other_orientations])
            common = features.mean(dim=0)
            residuals = features - common.unsqueeze(0)
            total = features.square().sum(dim=(1, 2)).mean().clamp_min(1e-12)
            self._orbit_stats = dict(
                proto_orbit_common_energy=(common.square().sum()/total).detach(),
                proto_orbit_residual_energy=(residuals.square().sum(dim=(1, 2)).mean()/total).detach(),
                proto_orbit_mean_residual_error=(residuals.mean(dim=0).norm()/total.sqrt()).detach(),
                proto_orbit_reconstruction_error=(
                    (common+residuals[0]-factual.float()).norm()/total.sqrt()).detach(),
                proto_orbit_factual_relative_change=(
                    (common-factual.float()).norm()/factual.float().norm().clamp_min(1e-12)).detach())
        return (common.to(factual.dtype),) + inputs[1:]

    def forward(self, x, cls_text_embedding_list, rois,
                dosl_text_anchors=None, roi_domain_labels=None):
        self._begin(x)
        try:
            return super().forward(x, cls_text_embedding_list, rois,
                dosl_text_anchors, roi_domain_labels=roi_domain_labels)
        finally:
            self._other_orientations = None

    def forward_test(self, x, cls_text_embedding, rois, dosl_text_anchors=None):
        self._begin(x)
        try:
            return super().forward_test(x, cls_text_embedding, rois, dosl_text_anchors)
        finally:
            self._other_orientations = None

    def loss(self, *args, **kwargs):
        result = super().loss(*args, **kwargs)
        result.update(self._orbit_stats)
        return result

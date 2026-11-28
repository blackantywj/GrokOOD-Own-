"""Learn object-local visual-evidence prototypes and retain pretrained detail.

For each RoI X, q is the frozen MLP/classifier gradient of the existing
visual-axis projection. Positive q*X defines its unit spatial pattern v.
C=X v v^T and R=X-C are explicit orthogonal RoIAlign-map components.
The observed MLP feature is phi0(X)+phi(C)-phi0(C); regression stays phi(X).
No new gate, task loss, text, trainable parameter or loss weight is added.
"""
import torch
from mmdet.models.builder import HEADS
from .prototype_spatial_residual_head import PrototypeSpatialResidualBBoxHead
from .prototype_saliency import frozen_axis_input_gradient, visual_spatial_prototype


@HEADS.register_module()
class PrototypeSaliencyBBoxHead(PrototypeSpatialResidualBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.frozen_visual_axis_ready.item():
            raise ValueError('A pre-existing frozen visual axis is required')
        # A weight buffer avoids copying fc_cls's registered parent hooks.
        self.register_buffer('saliency_classifier_weight', self.fc_cls.weight.detach().clone())
        self.register_buffer('saliency_reference_ready', torch.zeros((),dtype=torch.bool))

    @torch.no_grad()
    def _prepare_reference(self):
        super()._prepare_reference()
        if not self.saliency_reference_ready.item():
            self.saliency_classifier_weight.copy_(self.fc_cls.weight)
            self.saliency_reference_ready.fill_(True)

    def _begin(self, x):
        self._prepare_reference()
        gradient = frozen_axis_input_gradient(x, self.reference_shared_fcs,
            self.saliency_classifier_weight, self.frozen_visual_task_axis)
        common, residual, stats = visual_spatial_prototype(x, gradient)
        # Generic spatial diagnostics retain their mathematical meanings.
        self._spatial_stats = dict(stats)
        for old, new in (('common_energy','common_energy'),
                         ('private_energy','detail_energy'),
                         ('orth_error','orth_error'),
                         ('reconstruction_error','reconstruction_error')):
            self._spatial_stats['proto_spatial_'+new] = stats['proto_saliency_'+old]
        common = common.to(x.dtype)
        learned = common.flatten(1)
        reference_common = common.flatten(1)
        reference_factual = x.flatten(1)
        for layer in self.shared_fcs:
            learned = self.relu(layer(learned))
        for layer in self.reference_shared_fcs:
            reference_common = self.relu(layer(reference_common))
            reference_factual = self.relu(layer(reference_factual))
        # Parent composition keeps exact initialization, factual regression,
        # and the existing common-only auxiliary observation lifecycle.
        self._other_orientations = [learned]
        self._reference_orientations = [reference_factual, reference_common]

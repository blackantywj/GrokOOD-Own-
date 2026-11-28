"""One object coordinate system for common and private RoI information.

X is the original RoI; Y samples its detached decoded box. Detection uses
phi(Y), and the original box regressor still uses X. C(Y) is the frozen
visual-attribution spatial prototype; R=Y-C(Y) remains in the detector.
Only auxiliary input derivatives use C(Y); auxiliary forward values and
head-parameter gradients are factual. This is a surrogate auxiliary
backward, not a claim that spatial commonality guarantees OOD semantics.
"""
import copy

import torch
from torch.nn import functional as F
from mmdet.models.builder import HEADS
from .prototype_box_aligned_head import PrototypeBoxAlignedBBoxHead
from .prototype_saliency import frozen_axis_input_gradient, visual_spatial_prototype


@HEADS.register_module()
class PrototypeCoherentAlignedBBoxHead(PrototypeBoxAlignedBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (not self.frozen_visual_axis_ready.item() or
                self.dosl_gradient_scale != 1. or self.dosl_detach_input or
                self.dosl_detach_cls_for_dosl or self.dosl_feature_pcgrad):
            raise ValueError('Requires factual auxiliary head with frozen visual axis')
        self.reference_shared_fcs = copy.deepcopy(self.shared_fcs)
        self.reference_shared_fcs.requires_grad_(False)
        self.register_buffer('coherent_classifier_weight', self.fc_cls.weight.detach().clone())
        self.register_buffer('coherent_reference_ready', torch.zeros((), dtype=torch.bool))
        self._coherent_common = None
        self._coherent_stats = {}
        self._coherent_gradient_stats = {}

    @torch.no_grad()
    def _prepare_reference(self):
        if not self.coherent_reference_ready.item():
            for source, target in zip(self.shared_fcs.parameters(),
                                      self.reference_shared_fcs.parameters()):
                target.copy_(source)
            self.coherent_classifier_weight.copy_(self.fc_cls.weight)
            self.coherent_reference_ready.fill_(True)

    def _begin(self, original):
        aligned = self._aligned_map
        if aligned is None or aligned.shape != original.shape or original.dim() != 4:
            raise ValueError('Matching original and decoded-box NCHW RoIs required')
        with torch.no_grad():
            energy = original.float().square().sum().clamp_min(1e-12)
            self._coherent_stats = dict(proto_coherent_crop_change=(
                (aligned.float()-original.float()).norm()/energy.sqrt()))
        if self.training:
            self._prepare_reference()
            attribution = frozen_axis_input_gradient(aligned, self.reference_shared_fcs,
                self.coherent_classifier_weight, self.frozen_visual_task_axis)
            common, private, stats = visual_spatial_prototype(aligned, attribution)
            self._coherent_common = common
            self._coherent_stats.update(stats)
            # In contrast to candidate17, BOTH components are from Y.
            # Classification directly uses Y, avoiding roundoff in C+(Y-C).
        value = aligned.flatten(1)
        for layer in self.shared_fcs:
            value = self.relu(layer(value))
        self._aligned_feature = value

    def _observe_gradient(self, name):
        def record(gradient):
            self._coherent_gradient_stats[name] = gradient.detach().float().norm()
        return record

    def forward(self, x, cls_text_embedding_list, rois,
                dosl_text_anchors=None, roi_domain_labels=None):
        aligned = self._aligned_map
        try:
            result = list(super().forward(x, cls_text_embedding_list, rois,
                dosl_text_anchors, roi_domain_labels=roi_domain_labels))
            if not self.training:
                return tuple(result)
            common = self._coherent_common
            proxy_input = aligned.detach() + (common-common.detach()).to(aligned.dtype)
            self._coherent_gradient_stats = {}
            if proxy_input.requires_grad:
                proxy_input.register_hook(self._observe_gradient('factual_input_norm'))
                common.register_hook(self._observe_gradient('common_input_norm'))
            proxy = proxy_input.flatten(1)
            for layer in self.shared_fcs:
                proxy = self.relu(layer(proxy))
            # F.linear bypasses the parent classifier-input hook.
            proxy = F.linear(proxy, self.fc_cls.weight, self.fc_cls.bias)
            for index in (2, 3):
                replacement = []
                for factual, image_id in zip(result[index], rois[:, 0].unique().tolist()):
                    observed = proxy[rois[:, 0] == image_id]
                    replacement.append(factual.detach() + (observed-observed.detach()))
                result[index] = replacement
            return tuple(result)
        finally:
            self._coherent_common = None

    def forward_test(self, x, cls_text_embedding, rois, dosl_text_anchors=None):
        try:
            return super().forward_test(x, cls_text_embedding, rois, dosl_text_anchors)
        finally:
            self._coherent_common = None

    def loss(self, *args, **kwargs):
        result = super().loss(*args, **kwargs)
        result.update(self._coherent_stats)
        return result

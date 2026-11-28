"""Object-local common auxiliary Jacobian with a fully plastic detector.

The ordinary classification/regression forwards are unchanged at EVERY
state. Only CON/IntraOrth use X_aux = stop(X) + C(X) - stop(C(X)), where C is
the visual-evidence spatial prototype. Their values and all head-parameter
gradients remain factual; their RoI-input gradient passes through dC/dX.
Because v depends on X, dC/dX is not a fixed orthogonal projector.
"""
import copy

import torch
from torch.nn import functional as F

from mmdet.models.builder import HEADS
from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead
from .prototype_saliency import frozen_axis_input_gradient, visual_spatial_prototype


@HEADS.register_module()
class PrototypeSpatialAuxBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (not self.frozen_visual_axis_ready.item() or
                not self.dosl_on_cls_embedding or self.num_shared_fcs <= 0 or
                self.dosl_gradient_scale != 1. or self.dosl_detach_input or
                self.dosl_detach_cls_for_dosl or self.dosl_feature_pcgrad or
                self.use_object_style_norm or self.use_object_style_aux or
                self.use_visual_three_branch or self.dosl_use_dmg_masks or
                self.prototype_gradient_split is not None or
                self.dosl_coordinate_down is not None):
            raise ValueError('Spatial auxiliary split requires the factual shared-MLP reference')
        self.reference_shared_fcs = copy.deepcopy(self.shared_fcs)
        self.reference_shared_fcs.requires_grad_(False)
        self.register_buffer('spatial_aux_classifier_weight', self.fc_cls.weight.detach().clone())
        self.register_buffer('spatial_aux_reference_ready', torch.zeros((), dtype=torch.bool))
        self._spatial_aux_stats = {}
        self._spatial_aux_gradient_stats = {}

    @torch.no_grad()
    def _prepare_spatial_reference(self):
        if not self.spatial_aux_reference_ready.item():
            for source, target in zip(self.shared_fcs.parameters(),
                                      self.reference_shared_fcs.parameters()):
                target.copy_(source)
            self.spatial_aux_classifier_weight.copy_(self.fc_cls.weight)
            self.spatial_aux_reference_ready.fill_(True)

    def _common_map(self, x):
        self._prepare_spatial_reference()
        attribution = frozen_axis_input_gradient(x, self.reference_shared_fcs,
            self.spatial_aux_classifier_weight, self.frozen_visual_task_axis)
        common, _, stats = visual_spatial_prototype(x, attribution)
        self._spatial_aux_stats = stats
        return common

    def _record_gradient(self, name):
        def observe(gradient):
            # Detached diagnostic only; never alter a backward tensor.
            self._spatial_aux_gradient_stats[name] = gradient.detach().float().norm()
        return observe

    def forward(self, x, cls_text_embedding_list, rois,
                dosl_text_anchors=None, roi_domain_labels=None):
        result = list(super().forward(x, cls_text_embedding_list, rois,
            dosl_text_anchors, roi_domain_labels=roi_domain_labels))
        if not self.training:
            return tuple(result)
        common = self._common_map(x)
        # Parentheses preserve the exact forward value even in AMP.
        proxy_input = x.detach() + (common-common.detach()).to(x.dtype)
        self._spatial_aux_gradient_stats = {}
        if proxy_input.requires_grad:
            proxy_input.register_hook(self._record_gradient('factual_input_norm'))
            common.register_hook(self._record_gradient('common_input_norm'))
        proxy = proxy_input.flatten(1)
        for layer in self.shared_fcs:
            proxy = self.relu(layer(proxy))
        proxy = F.linear(proxy, self.fc_cls.weight, self.fc_cls.bias)
        for index in (2, 3):
            replacement = []
            for factual, image_id in zip(result[index], rois[:, 0].unique().tolist()):
                observed = proxy[rois[:, 0] == image_id]
                replacement.append(factual.detach() + (observed-observed.detach()))
            result[index] = replacement
        return tuple(result)

    def loss(self, *args, **kwargs):
        result = super().loss(*args, **kwargs)
        result.update(self._spatial_aux_stats)
        return result


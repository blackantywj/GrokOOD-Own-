"""Explicit common/private RoI transforms with separate optimizer parameters.

Both transforms start from the pretrained shared MLP. Their outputs occupy
orthogonal prototype-defined subspaces and feed ONE original detector head.
CON/IntraOrth train the common transform, while detection trains both transforms.
"""
import copy
import torch
from torch.nn import functional as F
from mmdet.models.builder import HEADS
from .prototype_gradient_split import PrototypeGradientSplit
from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead


@HEADS.register_module()
class PrototypeParameterBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, *args, **kwargs):
        if kwargs.get('dosl_prototype_gradient_split', False):
            raise ValueError('This head implements its own parameter separation')
        super().__init__(*args, **kwargs)
        if (not self.dosl_on_cls_embedding or self.num_shared_fcs <= 0 or
                self.dosl_gradient_scale != 1.0 or self.use_visual_three_branch):
            raise ValueError('Parameter split requires the unchanged main head protocol')
        if self.frozen_visual_pos_proto is None:
            raise ValueError('The reference frozen visual prototypes are required')
        # deepcopy does not draw random numbers. Copy the LOADED checkpoint
        # lazily before first use; parameter identities remain optimizer-safe.
        self.private_shared_fcs = copy.deepcopy(self.shared_fcs)
        self.prototype_basis = PrototypeGradientSplit(self.fc_out_channels)
        self.register_buffer('prototype_parameters_ready', torch.zeros((), dtype=torch.bool))
        self._private_feature = None
        self._combined_feature = None
        self._common_feature = None
        self._auxiliary_embedding = None
        self._separate_training = False
        self._parameter_stats = {}
        # These local hooks replace only the two inputs that actually consume
        # the shared feature. The inherited loss and inference logic is reused.
        self.fc_cls.register_forward_pre_hook(self._classifier_input)
        self.fc_cls.register_forward_hook(self._classifier_output)
        self.fc_reg.register_forward_pre_hook(self._regressor_input)

    @torch.no_grad()
    def _prepare_parameters(self):
        if bool(self.prototype_parameters_ready.item()):
            return
        for source, target in zip(self.shared_fcs.parameters(),
                                  self.private_shared_fcs.parameters()):
            target.copy_(source)
        self.prototype_basis.prepare(
            self.fc_cls.weight, self.frozen_visual_pos_proto,
            self.frozen_visual_neg_proto, self.frozen_visual_task_axis)
        self.prototype_parameters_ready.fill_(True)

    def _begin(self, x, training):
        self._prepare_parameters()
        private = x.flatten(1)
        for layer in self.private_shared_fcs:
            private = self.relu(layer(private))
        self._private_feature = private
        self._separate_training = training

    def _end(self):
        self._private_feature = None
        self._combined_feature = None
        self._common_feature = None
        self._auxiliary_embedding = None
        self._separate_training = False

    def _classifier_input(self, module, inputs):
        if self._private_feature is None:
            return inputs
        original = inputs[0]
        private = self._private_feature
        with torch.autocast(device_type=original.device.type, enabled=False):
            common, _ = self.prototype_basis.components(original)
            personal_common, personal = self.prototype_basis.components(private)
            # Equivalent to P*h_common + (I-P)*h_private, but exactly equal
            # to the pretrained h when both transforms have identical values.
            delta_common, _ = self.prototype_basis.components(original.float()-private.float())
            combined = private.float() + delta_common
            total = combined.square().sum().clamp_min(1e-12)
            self._parameter_stats = dict(
                proto_parameter_common_energy=(common.square().sum()/total).detach(),
                proto_parameter_private_energy=(personal.square().sum()/total).detach(),
                proto_parameter_orth_error=(
                    (common*personal).sum().abs()/total).detach(),
                proto_parameter_reconstruction_error=(
                    (common+personal-combined).norm()/total.sqrt()).detach(),
                proto_parameter_transform_delta=(
                    (original.float()-private.float()).norm()/private.float().norm().clamp_min(1e-12)).detach())
        self._combined_feature = combined.to(original.dtype)
        self._common_feature = common
        return (self._combined_feature,) + inputs[1:]

    def _classifier_output(self, module, inputs, output):
        if self._private_feature is None or not self._separate_training:
            return
        # Preserve all classifier-weight calibration, while auxiliary input
        # gradients can reach only the separate common MLP and the backbone.
        observed = self._combined_feature.detach() + (
            self._common_feature-self._common_feature.detach()).to(self._combined_feature.dtype)
        proxy = F.linear(observed, module.weight, module.bias)
        self._auxiliary_embedding = output.detach() + (proxy-proxy.detach())

    def _regressor_input(self, module, inputs):
        if self._private_feature is None:
            return inputs
        if self._combined_feature is None:
            raise RuntimeError('Classification must construct the shared prototype feature first')
        return (self._combined_feature,) + inputs[1:]

    def forward(self, x, cls_text_embedding_list, rois,
                dosl_text_anchors=None, roi_domain_labels=None):
        self._begin(x, training=True)
        try:
            result = list(super().forward(x, cls_text_embedding_list, rois,
                dosl_text_anchors, roi_domain_labels=roi_domain_labels))
            if self._auxiliary_embedding is None:
                raise RuntimeError('The classifier auxiliary observation was not constructed')
            auxiliary = [self._auxiliary_embedding[rois[:, 0] == image_id]
                         for image_id in rois[:, 0].unique().tolist()]
            result[2] = auxiliary
            result[3] = auxiliary
            return tuple(result)
        finally:
            self._end()

    def forward_test(self, x, cls_text_embedding, rois, dosl_text_anchors=None):
        self._begin(x, training=False)
        try:
            return super().forward_test(x, cls_text_embedding, rois, dosl_text_anchors)
        finally:
            self._end()

    def loss(self, *args, **kwargs):
        result = super().loss(*args, **kwargs)
        result.update(self._parameter_stats)
        return result

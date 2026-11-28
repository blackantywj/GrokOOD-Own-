"""Expose IntraOrth's visual common coordinate to the supervised vehicle readout.

The added global coefficient is a learned head parameter, not an OOD gate
or a loss weight. It starts at zero to preserve the pretrained detector.
The complete original text readout and regression feature remain available.
"""
import torch
from torch import nn
from torch.nn import functional as F

from mmdet.models.builder import HEADS
from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead


def prototype_components(embedding, axis):
    with torch.autocast(device_type=embedding.device.type, enabled=False):
        value = F.normalize(embedding.float(), dim=-1, eps=1e-6)
        direction = F.normalize(axis.float().to(value.device), dim=0, eps=1e-6)
        coordinate = value @ direction
        common = coordinate[:, None] * direction
        residual = value - common
    return value, coordinate, common, residual


@HEADS.register_module()
class PrototypeReadoutBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, *args, **kwargs):
        if kwargs.get('dosl_prototype_gradient_split', False):
            raise ValueError('Readout experiment retains the original auxiliary gradients')
        super().__init__(*args, **kwargs)
        if self.frozen_visual_task_axis is None:
            raise ValueError('A fixed visual task axis is required')
        # One new trainable scalar. zeros() consumes no random initialization.
        self.prototype_common_gain = nn.Parameter(torch.zeros(()))
        self._prototype_readout_stats = {}

    def _readout(self, scores, embedding):
        if scores.shape[-1] != 2:
            raise ValueError('This experiment requires vehicle/background prompts')
        value, coordinate, common, residual = prototype_components(
            embedding, self.frozen_visual_task_axis)
        delta = self.logit_scale.exp() * self.prototype_common_gain * coordinate
        corrected = scores.clone()
        corrected[:, 0] = corrected[:, 0] + delta.to(scores.dtype)
        with torch.no_grad():
            total = value.square().sum().clamp_min(1e-12)
            self._prototype_readout_stats = dict(
                proto_readout_gain=self.prototype_common_gain.detach().clone(),
                proto_common_energy=common.square().sum() / total,
                proto_residual_energy=residual.square().sum() / total,
                proto_readout_abs=delta.abs().mean() if delta.numel() else total * 0,
                proto_reconstruction_error=(value-common-residual).norm() / total.sqrt())
        return corrected

    def forward(self, x, cls_text_embedding_list, rois,
                dosl_text_anchors=None, roi_domain_labels=None):
        output = list(super().forward(
            x, cls_text_embedding_list, rois, dosl_text_anchors,
            roi_domain_labels=roi_domain_labels))
        # Slot 5 is the original full fc_cls embedding, not an auxiliary view.
        output[0] = [self._readout(scores, embedding)
                     for scores, embedding in zip(output[0], output[5])]
        if cls_text_embedding_list:
            with torch.no_grad():
                text = F.normalize(cls_text_embedding_list[0][0].float(), dim=0)
                axis = F.normalize(self.frozen_visual_task_axis.float(), dim=0)
                self._prototype_readout_stats['proto_axis_text_cos'] = (text * axis).sum()
        return tuple(output)

    def forward_test(self, x, cls_text_embedding, rois, dosl_text_anchors=None):
        captured = []
        handle = self.fc_cls.register_forward_hook(
            lambda module, inputs, output: captured.append(output))
        try:
            scores, boxes = super().forward_test(
                x, cls_text_embedding, rois, dosl_text_anchors)
        finally:
            handle.remove()
        if not captured:
            raise RuntimeError('The original classifier embedding was not observed')
        # First invocation is the original individual classifier; the parent
        # may also compute a second identical common view in this protocol.
        return self._readout(scores, captured[0]), boxes

    def loss(self, *args, **kwargs):
        result = super().loss(*args, **kwargs)
        result.update({k: v.detach() for k, v in self._prototype_readout_stats.items()})
        return result

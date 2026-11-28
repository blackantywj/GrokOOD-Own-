"""Minimal explicit common/private split after RoIAlign.

This ablation keeps the original RoI MLP as the private/main path and adds
only one copied 1024->embedding projection for the common path.  The shared
RoI MLP is evaluated once more for the common projection (the weights are
shared with the main path); no second MLP, group basis, or private readout is
introduced.
"""

import torch
from torch import nn

from mmdet.models.builder import HEADS

from .prototype_dual_output_head import PrototypeDualOutputBBoxHead


@HEADS.register_module()
class PrototypeSimpleCommonBBoxHead(PrototypeDualOutputBBoxHead):
    """One-head common projection with the original private detector path."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # The parent creates a copied common MLP.  Remove it from this
        # minimal variant: common and private share the original shared_fcs,
        # while only common_fc_cls remains as the extra trainable projection.
        self.common_shared_fcs = nn.ModuleList()

    def _encode_common(self, x):
        h = x.flatten(1)
        # Reuse the original/private RoI MLP.  This is deliberately a shared
        # feature transform, not a second encoder.
        for layer in self.shared_fcs:
            h = self.relu(layer(h))
        return self.common_fc_cls(h)

    def _begin(self, x, texts, training):
        self._prepare(texts)
        self._common = self._encode_common(x)
        # DoSL receives the common projection.  The input is not detached, so
        # its upstream gradient remains identical to the common projection's
        # ordinary visual path; the main fc_cls/private path is not in this
        # auxiliary graph.
        self._intraorth_common = self._common if training else None

    def loss(self, *args, **kwargs):
        result = super().loss(*args, **kwargs)
        result['simple_common_extra_params'] = self.common_fc_cls.weight.new_tensor(
            float(self.common_fc_cls.weight.numel() +
                  (0 if self.common_fc_cls.bias is None else
                   self.common_fc_cls.bias.numel())))
        return result

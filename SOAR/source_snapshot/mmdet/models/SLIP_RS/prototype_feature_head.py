"""Protect the prototype-orthogonal RoI feature, not classifier calibration."""
import torch
from torch.nn import functional as F

from mmdet.models.builder import HEADS
from .prototype_gradient_split import PrototypeGradientSplit
from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead


class PrototypeFeatureSplit(PrototypeGradientSplit):
    def forward(self, feature, weight, bias, detector_embedding):
        auxiliary = super().forward(feature, weight, bias, detector_embedding)
        _, residual = self.components(feature)
        # The first variant removed residual contributions from both the
        # feature and classifier gradients. Restore only the latter: the
        # classifier can calibrate full-feature detection, while auxiliary
        # gradients entering the shared RoI representation stay in span(U).
        with torch.autocast(device_type=feature.device.type, enabled=False):
            residual_embedding = F.linear(
                residual.detach(), weight.to(residual.dtype), None)
        return auxiliary + (residual_embedding - residual_embedding.detach()).to(
            detector_embedding.dtype)


@HEADS.register_module()
class PrototypeFeatureBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, *args, **kwargs):
        if not kwargs.get('dosl_prototype_gradient_split', False):
            raise ValueError('Feature head requires the explicit prototype split')
        super().__init__(*args, **kwargs)
        self.prototype_gradient_split = PrototypeFeatureSplit(self.fc_out_channels)

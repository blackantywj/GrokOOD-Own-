"""Prototype classification with a full, detection-only localization transform.

Classification uses P f_common + (I-P) f_private as before. Regression
uses the entire f_private, including its prototype-plane coordinates.
This prevents direct auxiliary-MLP updates from changing box features.
The shared backbone can still couple tasks; this is not global isolation.
"""
from mmdet.models.builder import HEADS
from .prototype_parameter_head import PrototypeParameterBBoxHead


@HEADS.register_module()
class PrototypeLocalizationBBoxHead(PrototypeParameterBBoxHead):
    def _regressor_input(self, module, inputs):
        if self._private_feature is None:
            return inputs
        return (self._private_feature,) + inputs[1:]

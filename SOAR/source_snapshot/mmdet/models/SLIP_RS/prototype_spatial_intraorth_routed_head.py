"""Opt-in spatial IntraOrth observation; legacy heads retain their loss route."""
from mmdet.models.builder import HEADS
from .prototype_spatial_intraorth_head import PrototypeSpatialORTBBoxHead


@HEADS.register_module()
class PrototypeSpatialIntraOrthRoutedBBoxHead(PrototypeSpatialORTBBoxHead):
    def _frozen_margin_intraorth_features(self, factual, intraorth):
        """Only the plain frozen-axis margin mode uses this observation."""
        if self.dosl_intraorth_mode != 'instance_topquality_frozenvisualaxis_margin':
            raise ValueError('Spatial IntraOrth routing requires the fixed margin mode')
        return intraorth

"""Remove duplicate detector updates, retaining factual CON/IntraOrth gradients.

Inference is exactly the anchored increment composition. The detector sees
the common increment as a fixed offset for its own backward; CON and IntraOrth
retain the predecessor's distinct, equal-valued differentiable observations.
The shared backbone is NOT isolated from auxiliary updates.
"""
import torch
from mmdet.models.builder import HEADS
from .prototype_anchored_increment_head import PrototypeAnchoredIncrementBBoxHead


@HEADS.register_module()
class PrototypeTaskSeparatedBBoxHead(PrototypeAnchoredIncrementBBoxHead):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._con_observation = None

    def _compose(self,module,inputs,private):
        factual = super()._compose(module,inputs,private)
        if factual is None or not self.training:
            return factual
        self._con_observation = factual
        with torch.autocast(device_type=private.device.type,enabled=False):
            increment = self._project(self._common.float()-self._anchor.float())
            residual = private.float()-self._project(private)
            correction = (residual@self.private_task_readout.float().T)@self.dual_basis.float().T
            detector = private.float()+increment.detach()+correction
        return detector.to(private.dtype)

    def forward(self,x,cls_text_embedding_list,rois,dosl_text_anchors=None,
                roi_domain_labels=None):
        try:
            result = list(super().forward(x,cls_text_embedding_list,rois,
                dosl_text_anchors,roi_domain_labels=roi_domain_labels))
            if self.training:
                assert self._con_observation is not None
                result[2] = [self._con_observation[rois[:,0] == i]
                             for i in rois[:,0].unique().tolist()]
            return tuple(result)
        finally:
            self._con_observation = None

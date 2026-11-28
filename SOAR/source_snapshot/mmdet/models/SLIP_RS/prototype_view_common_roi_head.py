"""Aligned view is training-only; inference retains the original extraction."""
from mmdet.models.builder import HEADS
from .prototype_box_aligned_roi_head import PrototypeBoxAlignedRoIHead
from .slip_rs_roi_head import SLIP_RS_RoIHead


@HEADS.register_module()
class PrototypeViewCommonRoIHead(PrototypeBoxAlignedRoIHead):
    def _provide_aligned_map(self,extractor,inputs,original):
        if not self.training:
            return None
        return super()._provide_aligned_map(extractor,inputs,original)

    def _bbox_forward_test(self,*args,**kwargs):
        # Bypass the aligned-view path even if a caller forgets eval().
        return SLIP_RS_RoIHead._bbox_forward_test(self,*args,**kwargs)

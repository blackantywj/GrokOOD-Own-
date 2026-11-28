"""Zero-initialized common/private interaction on the vehicle logit only.

The existing even readout, fused embedding, CON/IntraOrth and bbox regressor are
unchanged. This is a classifier extension, not a new cosine embedding or
an OOD gate. At zero initialization both outputs and encoder gradients match.
"""
import torch
from torch import nn
from torch.nn import functional as F
from mmdet.models.builder import HEADS
from .prototype_even_readout_head import PrototypeEvenReadoutBBoxHead


@HEADS.register_module()
class PrototypeBilinearReadoutBBoxHead(PrototypeEvenReadoutBBoxHead):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.bilinear_readout = nn.Parameter(torch.zeros(4,self.private_group_basis.shape[1]))
        self._bilinear_feature = None

    def _compose(self,module,inputs,private):
        result = super()._compose(module,inputs,private)
        self._bilinear_feature = result
        return result

    def _interaction(self,feature):
        with torch.autocast(device_type=feature.device.type,enabled=False):
            f = F.normalize(feature.float(),dim=-1,eps=1e-6)
            a = f@self.dual_basis.float()
            b = f@self.private_group_basis.float()
            return self.logit_scale.float().exp()*((a@self.bilinear_readout.float())*b).sum(-1)

    def _correct_scores(self,scores,feature):
        if scores.ndim!=2 or scores.shape!=(len(feature),2):
            raise ValueError('Requires vehicle/background logits aligned to RoIs')
        delta = self._interaction(feature)
        # Preserve the already-computed legacy logits exactly, but do not
        # erase small learned corrections through FP16 addition. Loss/NMS
        # already consume FP32 logits in the original detector.
        with torch.autocast(device_type=scores.device.type,enabled=False):
            result = scores.float().clone()
            result[:,0] = result[:,0]+delta.float()
        return result

    def forward(self,x,cls_text_embedding_list,rois,dosl_text_anchors=None,
                roi_domain_labels=None):
        try:
            result = list(super().forward(x,cls_text_embedding_list,rois,
                dosl_text_anchors,roi_domain_labels=roi_domain_labels))
            # result[2] remains the original raw fused embedding, not a
            # modified observation: CON/IntraOrth do not depend directly on M.
            result[0] = [self._correct_scores(s,f) for s,f in zip(result[0],result[2])]
            deltas = self._interaction(torch.cat(result[2]))
            self._dual_stats.update(
                proto_bilinear_weight_norm=self.bilinear_readout.detach().norm(),
                proto_bilinear_abs_logit_mean=deltas.detach().abs().mean(),
                proto_bilinear_abs_logit_max=deltas.detach().abs().max())
            return tuple(result)
        finally:
            self._bilinear_feature = None

    def forward_test(self,x,cls_text_embedding,rois,dosl_text_anchors=None):
        try:
            scores,boxes = super().forward_test(x,cls_text_embedding,rois,dosl_text_anchors)
            if self._bilinear_feature is None:
                raise RuntimeError('Missing fused RoI embedding')
            return self._correct_scores(scores,self._bilinear_feature),boxes
        finally:
            self._bilinear_feature = None

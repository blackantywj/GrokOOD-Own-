"""Common object-view prototype for auxiliaries; original detector retained.

a=phi(original RoI), b=phi(detached decoded-box RoI), c=(a+b)/2,
r=(a-b)/2. Original detection consumes a=c+r; CON/IntraOrth consume c.
The common/private decomposition is orthogonal in the STACKED view space
[(c,c), (r,-r)], not necessarily between c and r in embedding space.
View stability is not a proof of category invariance. No new parameters,
loss coefficients, gradient surrogates, or inference computation.
"""
import torch
from torch.nn import functional as F
from mmdet.models.builder import HEADS
from .prototype_box_aligned_head import PrototypeBoxAlignedBBoxHead
from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead


def paired_view_prototype(original, aligned):
    if original.ndim != 2 or original.shape != aligned.shape:
        raise ValueError('Matching ND embeddings required')
    with torch.autocast(device_type=original.device.type, enabled=False):
        dtype = torch.float64 if original.dtype == torch.float64 else torch.float32
        a, b = original.to(dtype), aligned.to(dtype)
        residual = (a-b)*.5
        common = a-residual
        energy = ((a.square().sum()+b.square().sum())*.5).clamp_min(1e-12)
        stats = dict(
            proto_view_common_energy=common.square().sum()/energy,
            proto_view_private_energy=residual.square().sum()/energy,
            proto_view_reconstruction_error=torch.maximum(
                (common+residual-a).norm(), (common-residual-b).norm())/energy.sqrt(),
            proto_view_relative_change=residual.norm()/a.norm().clamp_min(1e-12),
            proto_view_cosine=F.cosine_similarity(a,b,dim=-1).mean())
    return common.to(original.dtype), residual.to(original.dtype), {k:v.detach() for k,v in stats.items()}


@HEADS.register_module()
class PrototypeViewCommonBBoxHead(PrototypeBoxAlignedBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.dosl_gradient_scale != 1. or self.dosl_detach_input or
                self.dosl_detach_cls_for_dosl or self.dosl_feature_pcgrad or
                self.dosl_intraorth_mode != 'instance_topquality_frozenvisualaxis_margin'):
            raise ValueError('Requires the fixed factual CON/IntraOrth reference')
        self._view_stats = {}

    def _classifier_input(self, module, inputs):
        return inputs

    def forward(self, x, cls_text_embedding_list, rois,
                dosl_text_anchors=None, roi_domain_labels=None):
        aligned = self._aligned_map
        try:
            result = list(SLIP_RS_FCBBoxHead.forward(self, x,
                cls_text_embedding_list, rois, dosl_text_anchors,
                roi_domain_labels=roi_domain_labels))
            if not self.training:
                return tuple(result)
            if aligned is None or x.ndim != 4 or aligned.shape != x.shape:
                raise ValueError('Matching original/decoded-box RoIs required during training')
            value = aligned.flatten(1)
            for layer in self.shared_fcs:
                value = self.relu(layer(value))
            embedded = F.linear(value,self.fc_cls.weight,self.fc_cls.bias)
            # The original returned detector embedding is unnormalized. Keep
            # image-group ordering explicit rather than assuming contiguous RoIs.
            originals, others, sizes = [], [], []
            for image_id, factual in zip(rois[:,0].unique().tolist(),result[5]):
                other = embedded[rois[:,0] == image_id]
                if factual.shape != other.shape:
                    raise ValueError('Factual and aligned image-group rows differ')
                originals.append(factual)
                others.append(other)
                sizes.append(len(factual))
            common, _, self._view_stats = paired_view_prototype(
                torch.cat(originals),torch.cat(others))
            grouped = list(common.split(sizes,dim=0))
            result[2], result[3] = grouped, grouped
            # Scores, boxes, individual and legacy common logits stay factual.
            return tuple(result)
        finally:
            self.clear_aligned_map()

    def forward_test(self,x,cls_text_embedding,rois,dosl_text_anchors=None):
        try:
            return SLIP_RS_FCBBoxHead.forward_test(self,x,cls_text_embedding,rois,dosl_text_anchors)
        finally:
            self.clear_aligned_map()

    def loss(self,*args,**kwargs):
        result = super().loss(*args,**kwargs)
        result.update(self._view_stats)
        return result

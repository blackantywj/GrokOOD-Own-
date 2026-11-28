"""DMG task subnetworks with explicit IntraOrth and no extra classification loss.

This is a continuous, subtype-group adaptation, not a verbatim reproduction
of paper DMG. Training selects the labelled source subnetwork for positives;
unknown/background RoIs use the mean source mask. At inference every source
subnetwork votes equally, without a GT label, a confidence gate, or the
untrained unmasked vote that the previous ensemble silently included.
"""
import torch
import torch.nn.functional as F

from ..builder import HEADS
from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead


@HEADS.register_module()
class SLIP_RS_DMGTaskBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not (self.use_dosl and self.dosl_use_dmg_masks and
                self.dosl_lambda_intraorth > 0):
            raise ValueError('DMG task experiment requires explicitly enabled, positive IntraOrth')
        if self.dosl_intraorth_mode != 'dmg_balanced_topquality':
            raise ValueError('Use the mask-overlap mode with unchanged per-RoI CON')
        if self.dosl_dmg_inference_mode != 'ensemble_domains':
            raise ValueError('Explicit ensemble_domains inference is required')
        if (not self.dosl_on_cls_embedding or self.dosl_fusion_mode != 'none'
                or self.use_adaptive_vehicle or self.dosl_coordinate_adapter_rank
                or self.use_object_style_norm or self.use_object_style_aux):
            raise ValueError('This controlled task experiment does not mix legacy adapters/gates/styles')

    def forward(self, x, cls_text_embedding_list, rois,
                dosl_text_anchors=None, roi_domain_labels=None):
        if roi_domain_labels is None:
            raise ValueError('Training requires explicit GT-assigned domain labels (-1 for background)')
        # Reuse the validated detector, bbox and CON paths. Only replace the
        # main classification observations; discard auxiliary classification.
        result = list(super().forward(
            x, cls_text_embedding_list, rois, dosl_text_anchors, roi_domain_labels))
        if not result[9]:
            result[10] = None
            return tuple(result)
        masks = self._dmg_group_mask(roi_domain_labels, x.device, result[9][0].dtype)
        scores = []
        for index, image_id in enumerate(rois[:, 0].unique().tolist()):
            shared = result[9][index]
            own_mask = masks[rois[:, 0] == image_id]
            embedding = self.fc_cls(shared * own_mask)
            text = cls_text_embedding_list[int(image_id)]
            scores.append(self._mask_logits_from_embedding(embedding, text))
        result[0] = scores
        # CON embeddings (index 2) remain exactly unmasked; bbox is unchanged.
        result[10] = None
        return tuple(result)

    def forward_test(self, x, cls_text_embedding, rois, dosl_text_anchors=None):
        x, _ = self._object_style_normalize(x)
        x = x.flatten(1)
        for fc in self.shared_fcs:
            x = self.relu(fc(x))
        bbox_pred = self.fc_reg(x)
        masks = self._dmg_mask_probabilities(x.device, x.dtype)
        # Average only trained domain-subnetwork logits. No GT fine label or
        # learned score gate is needed at inference; coefficients are 1/K.
        text = F.normalize(cls_text_embedding, dim=-1, eps=1e-6)
        logits = [self.logit_scale.exp() * F.normalize(
            self.fc_cls(x * mask), dim=-1, eps=1e-6) @ text.t()
            for mask in masks]
        return torch.stack(logits).mean(0), bbox_pred

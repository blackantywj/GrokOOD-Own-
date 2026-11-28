"""Grouped sampling + reference normalization + equal major-query averaging.

No projection MLP in the auxiliary forward and no prototype references/updates.
"""
import torch
from torch.nn import functional as F
from mmdet.models.builder import DETECTORS
from intersep_ablation import InterSepModuleAblation


@DETECTORS.register_module()
class ThreeBalanceTransportSLIP(InterSepModuleAblation):
    def __init__(self, ablation='three_balance', **kwargs):
        assert ablation == 'three_balance'
        # Retain unused parameters/buffers to preserve detector initialization.
        super().__init__(ablation='no_projector', **kwargs)
        self.ablation = 'three_balance'

    def _ablation_embedding(self, branch, features, rois):
        f = branch.bbox_roi_extractor(
            features[:branch.bbox_roi_extractor.num_inputs], rois).flatten(1)
        for layer in branch.bbox_head.shared_fcs:
            f = branch.bbox_head.relu(layer(f))
        return branch.bbox_head.fc_cls(f)

    def _ablation_loss(self, x, rois, major, image, zero):
        if not len(rois):
            return dict(loss_roi_intersep_major_prototype=zero,
                        roi_intersep_major_prototype_raw=zero.detach(),
                        roi_intersep_major_prototype_active=zero.detach(),
                        roi_contrastive_rois=zero.detach())
        losses, active, diagnostics = [], 0, {}
        for branch_id, branch in enumerate(self.branches):
            embeddings = self._memory_bounded_embedding(branch, x, rois)
            anchors = major == branch_id
            allowed = image[anchors, None] != image[None, :]
            positive = (major[anchors, None] == major[None, :]) & allowed
            negative = (major[anchors, None] != major[None, :]) & allowed
            valid = positive.any(1) & negative.any(1)
            count = int(valid.sum());active += count
            if count:
                with torch.autocast(device_type=embeddings.device.type, enabled=False):
                    logits = F.normalize(embeddings[anchors][valid].float(), dim=-1) @ \
                        F.normalize(embeddings.float(), dim=-1).T
                    logits = logits / self.roi_contrastive_temperature
                    counts = (allowed[valid].to(logits.dtype) @ F.one_hot(
                        major, num_classes=3).to(logits.dtype)).clamp_min(1)
                    balanced = logits - self.roi_contrastive_balance_power * counts[:, major].log()
                    denominator = torch.logsumexp(balanced.masked_fill(~allowed[valid], -torch.inf),dim=1)
                    pos = positive[valid]
                    row_loss = -((logits-denominator[:,None]).masked_fill(~pos,0).sum(1)/pos.sum(1))
                losses.append(row_loss.mean())
            else:
                losses.append(embeddings.sum()*0)
            diagnostics[f'ablation_{branch_id}_active'] = zero.detach()+count
            diagnostics[f'ablation_{branch_id}_raw'] = losses[-1].detach()
            diagnostics[f'ablation_{branch_id}_sampled'] = zero.detach()+int(anchors.sum())
        raw = torch.stack(losses).mean()
        ramp = min((self.contrastive_step+1)/500.,1.)
        return dict(loss_roi_intersep_major_prototype=raw*self.roi_contrastive_weight*ramp,
                    roi_intersep_major_prototype_raw=raw.detach(),
                    roi_intersep_major_prototype_active=zero.detach()+active,
                    roi_contrastive_rois=zero.detach()+len(rois),**diagnostics)

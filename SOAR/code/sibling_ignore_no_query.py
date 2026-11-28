"""Grouped sampling + reference normalization + equal major-query averaging.

No projection MLP in the auxiliary forward and no prototype references/updates.
"""
import zlib
import torch
from mmdet.core import bbox2roi
from torch.nn import functional as F
from mmdet.models.builder import DETECTORS
from intersep_ablation import InterSepModuleAblation, sample_indices


@DETECTORS.register_module()
class SiblingIgnoreNoQueryTransportSLIP(InterSepModuleAblation):
    def __init__(self, ablation='three_balance', **kwargs):
        assert ablation in ('three_balance', 'sibling_ignore', 'no_query_balance', 'sibling_ignore_no_query_balance')
        # Retain unused parameters/buffers to preserve detector initialization.
        super().__init__(ablation='no_projector', **kwargs)
        self.ablation = ablation

    def _ablation_embedding(self, branch, features, rois):
        f = branch.bbox_roi_extractor(
            features[:branch.bbox_roi_extractor.num_inputs], rois).flatten(1)
        for layer in branch.bbox_head.shared_fcs:
            f = branch.bbox_head.relu(layer(f))
        return branch.bbox_head.fc_cls(f)

    def _contrastive_losses(self, x, metas, boxes, labels, domains):
        zero = x[0].float().sum() * 0
        assert domains is not None and len(domains) == len(labels)
        selected, majors, fines, images = [], [], [], []
        for b, lab, fine, meta in zip(boxes, labels, domains, metas):
            assert len(b) == len(lab) == len(fine)
            ids = sample_indices(lab, fine, 'full', cap=16)
            selected.append(b[ids]); majors.append(lab[ids]); fines.append(fine[ids])
            images.append(lab.new_full((len(ids),), zlib.crc32(str(meta['filename']).encode())))
        return self._ablation_loss(x, bbox2roi(selected), torch.cat(majors),
                                   torch.cat(images), zero, torch.cat(fines))

    def _ablation_loss(self, x, rois, major, image, zero, fine=None):
        if not len(rois):
            return dict(loss_roi_intersep_major_prototype=zero,
                        roi_intersep_major_prototype_raw=zero.detach(),
                        roi_intersep_major_prototype_active=zero.detach(),
                        roi_contrastive_rois=zero.detach())
        losses, active, diagnostics = [], 0, {}
        sums = []
        for branch_id, branch in enumerate(self.branches):
            embeddings = self._memory_bounded_embedding(branch, x, rois)
            anchors = major == branch_id
            allowed = image[anchors, None] != image[None, :]
            ignored = torch.zeros_like(allowed)
            if self.ablation in ('sibling_ignore', 'sibling_ignore_no_query_balance'):
                assert fine is not None
                known = (fine[anchors, None] >= 0) & (fine[None, :] >= 0)
                ignored = allowed & known & (major[anchors, None] == major[None, :]) & (fine[anchors, None] != fine[None, :])
                allowed = allowed & ~ignored
            diagnostics[f'ablation_{branch_id}_sibling_ignored'] = zero.detach() + int(ignored.sum())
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
                sums.append(row_loss.sum())
            else:
                losses.append(embeddings.sum()*0)
                sums.append(losses[-1])
            diagnostics[f'ablation_{branch_id}_active'] = zero.detach()+count
            diagnostics[f'ablation_{branch_id}_raw'] = losses[-1].detach()
            diagnostics[f'ablation_{branch_id}_sampled'] = zero.detach()+int(anchors.sum())
        raw = (torch.stack(sums).sum() / max(active, 1)
               if self.ablation in ('no_query_balance', 'sibling_ignore_no_query_balance') else torch.stack(losses).mean())
        ramp = min((self.contrastive_step+1)/500.,1.)
        return dict(loss_roi_intersep_major_prototype=raw*self.roi_contrastive_weight*ramp,
                    roi_intersep_major_prototype_raw=raw.detach(),
                    roi_intersep_major_prototype_active=zero.detach()+active,
                    roi_contrastive_rois=zero.detach()+len(rois),**diagnostics)

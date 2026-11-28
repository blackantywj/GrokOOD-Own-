"""Shared single-RoI-head variant of the original-label InterSep/IntraOrth run.

The three coarse transport classes share one detector head.  Detection still
uses the three coarse text prompts, while DoSL/IntraOrth receives one concatenated
fine-label vocabulary with global offsets (vehicle, ship, plane).
"""
import copy
import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F
from mmdet.models.builder import DETECTORS, HEADS
from mmdet.models.SLIP_RS.slip_rs import SLIP_RS
from mmdet.models.SLIP_RS.slip_rs_roi_head import SLIP_RS_RoIHead
from transport_migration.model import TransportSLIP, NAMES
from dual_domain_intersep import DualDomainInterSepTransportSLIP
from intersep_ablation import sample_indices
from mmdet.core import bbox2roi


@HEADS.register_module()
class SingleHeadRoIHead(SLIP_RS_RoIHead):
    """Format one shared head's four text outputs as three coarse outputs."""

    def simple_test(self, x, proposal_list, text_embeddings, img_metas,
                    rescale=False, dosl_text_anchors=None):
        rows = super().simple_test(
            x, proposal_list, text_embeddings, img_metas,
            rescale=rescale, dosl_text_anchors=dosl_text_anchors)
        assert len(text_embeddings) == len(NAMES) + 1
        for row in rows:
            assert len(row) == len(NAMES) + 1 and len(row[-1]) == 0
        return [row[:len(NAMES)] for row in rows]


@DETECTORS.register_module()
class SOAR(DualDomainInterSepTransportSLIP):
    """Shared-head SOAR detector with InterSep and IntraOrth training objectives."""

    _GLOBAL_OFFSETS = (0, 10, 58)
    _GLOBAL_DOMAIN_COUNT = 92

    def __init__(self, *args, **kwargs):
        # The config is required to carry an empty extra_roi_heads list.  Keep
        # an explicit guard here so an accidental second head fails early.
        super().__init__(*args, **kwargs)
        if len(self.branches) != 1:
            raise ValueError(
                f'single-head detector received {len(self.branches)} heads')
        self.roi_head.bbox_head.preserve_missing_domains = True

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # TransportSLIP's legacy loader synthesizes two extra heads.  That is
        # correct for the historical three-head detector, but would create
        # unexpected keys for this shared-head model.
        return super(TransportSLIP, self)._load_from_state_dict(
            state_dict, prefix, *args, **kwargs)

    @classmethod
    def _global_domains(cls, majors, domains):
        result = domains.clone()
        for major, offset in enumerate(cls._GLOBAL_OFFSETS):
            mask = majors == major
            known = mask & (result >= 0)
            result[known] += int(offset)
        return result

    def _single_head_contrastive_loss(self, x, rois, major, fine, image, zero):
        """InterSep sibling-ignore loss with one shared embedding function."""
        if not len(rois):
            return dict(loss_roi_intersep_major_prototype=zero,
                        roi_intersep_major_prototype_raw=zero.detach(),
                        roi_intersep_major_prototype_active=zero.detach(),
                        roi_contrastive_rois=zero.detach())

        branch = self.roi_head
        embeddings = self._memory_bounded_embedding(branch, x, rois)
        losses, sums, active = [], [], 0
        diagnostics = {}
        for major_id in range(len(NAMES)):
            anchors = major == major_id
            allowed = image[anchors, None] != image[None, :]
            ignored = torch.zeros_like(allowed)
            known = (fine[anchors, None] >= 0) & (fine[None, :] >= 0)
            ignored = (allowed & known &
                       (major[anchors, None] == major[None, :]) &
                       (fine[anchors, None] != fine[None, :]))
            allowed = allowed & ~ignored
            positive = ((major[anchors, None] == major[None, :]) & allowed)
            negative = ((major[anchors, None] != major[None, :]) & allowed)
            valid = positive.any(1) & negative.any(1)
            count = int(valid.sum())
            active += count
            diagnostics[f'ablation_{major_id}_sibling_ignored'] = zero.detach() + int(ignored.sum())
            diagnostics[f'ablation_{major_id}_active'] = zero.detach() + count
            diagnostics[f'ablation_{major_id}_sampled'] = zero.detach() + int(anchors.sum())
            if count:
                with torch.autocast(device_type=embeddings.device.type, enabled=False):
                    logits = (F.normalize(embeddings[anchors][valid].float(), dim=-1) @
                              F.normalize(embeddings.float(), dim=-1).T)
                    logits = logits / self.roi_contrastive_temperature
                    counts = (allowed[valid].to(logits.dtype) @
                              F.one_hot(major, num_classes=len(NAMES)).to(logits.dtype)).clamp_min(1)
                    balanced = logits - self.roi_contrastive_balance_power * counts[:, major].log()
                    denominator = torch.logsumexp(
                        balanced.masked_fill(~allowed[valid], -torch.inf), dim=1)
                    row_loss = -((logits - denominator[:, None]).masked_fill(~positive[valid], 0).sum(1) /
                                 positive[valid].sum(1))
                losses.append(row_loss.mean())
                sums.append(row_loss.sum())
            else:
                empty = embeddings.sum() * 0
                losses.append(empty)
                sums.append(empty)

        raw = torch.stack(sums).sum() / max(active, 1)
        ramp = min((self.contrastive_step + 1) / 500., 1.)
        return dict(
            loss_roi_intersep_major_prototype=raw * self.roi_contrastive_weight * ramp,
            roi_intersep_major_prototype_raw=raw.detach(),
            roi_intersep_major_prototype_active=zero.detach() + active,
            roi_contrastive_rois=zero.detach() + len(rois),
            **diagnostics)

    def _contrastive_losses(self, x, metas, boxes, labels, domains):
        zero = x[0].float().sum() * 0
        assert domains is not None and len(domains) == len(labels)
        selected, majors, fines, images = [], [], [], []
        for b, lab, fine, meta in zip(boxes, labels, domains, metas):
            assert len(b) == len(lab) == len(fine)
            ids = sample_indices(lab, fine, 'full', cap=16)
            selected.append(b[ids])
            majors.append(lab[ids])
            fines.append(fine[ids])
            import zlib
            images.append(lab.new_full((len(ids),), zlib.crc32(str(meta['filename']).encode())))
        if not selected:
            return self._single_head_contrastive_loss(
                x, bbox2roi([]), labels[0].new_empty(0), labels[0].new_empty(0),
                labels[0].new_empty(0), zero)
        return self._single_head_contrastive_loss(
            x, bbox2roi(selected), torch.cat(majors), torch.cat(fines),
            torch.cat(images), zero)

    def roi_head_loss(self, x, img_metas, proposal_list, gt_bboxes, gt_labels,
                      text_prompts, gt_bboxes_ignore, gt_domains=None, **kwargs):
        assert gt_domains is not None
        # Keep the InterSep side on the original local fine IDs, and give the
        # shared IntraOrth vocabulary disjoint global IDs for the three taxonomies.
        intraorth_domains = self.intraorth_domains_from_original(gt_labels, gt_domains)
        intraorth_domains = [self._global_domains(m, d)
                       for m, d in zip(gt_labels, intraorth_domains)]
        # A single tensor is replicated per image by the RoI head.  The
        # train-mode extractor would already return a list and would create
        # an unintended extra nesting level here.
        texts = self.extract_text_embedding(list(NAMES), x[0].device, False)
        losses = self.roi_head.forward_train(
            x, img_metas, proposal_list, gt_bboxes, gt_labels,
            [texts] * len(gt_bboxes), gt_bboxes_ignore,
            gt_domains=intraorth_domains,
            dosl_text_anchors=self.extract_dosl_text_anchors(x[0].device),
            **kwargs)
        # IntraOrth-only ablation: skip auxiliary sampling and contrastive forward.
        # Preserve model construction and detection RNG from the reference.
        if self.roi_contrastive_weight == 0:
            return losses
        devices = [x[0].device.index or 0] if x[0].device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(93407 + self.contrastive_step)
            losses.update(self._contrastive_losses(
                x, img_metas, gt_bboxes, gt_labels, gt_domains))
        return losses

    def simple_test(self, img, img_metas, rescale=False, text_prompts=None, **kwargs):
        x = self.extract_feat(img)
        proposals = self.rpn_head.simple_test_rpn(x, img_metas)
        texts = self.extract_text_embedding(list(NAMES), x[0].device, False)
        return self.roi_head.simple_test(
            x, proposals, texts, img_metas, rescale=rescale,
            dosl_text_anchors=self.extract_dosl_text_anchors(x[0].device))


@DETECTORS.register_module()
class SingleHeadDualDomainAuditHook(torch.nn.Module):
    """Marker to keep custom-import registration deterministic."""
    pass

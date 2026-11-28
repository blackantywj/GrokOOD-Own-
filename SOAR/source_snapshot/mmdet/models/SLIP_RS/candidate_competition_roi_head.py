"""Opt-in candidate competition; original detector/CON/IntraOrth code is inherited.

The detector is still fine-tuned by its original losses. The extra loss sees
detached inference-path features from raw RPN proposals (never injected GT).
It cannot differentiate into the detector. Dynamic AMP overflow remains a
shared optimizer concern and is explicitly checked by the smoke runner.
"""
from contextlib import contextmanager

import torch

from mmdet.core import bbox2roi
from mmdet.models.builder import HEADS
from . import slip_rs_fcbbox_head as bbox_module
from .candidate_competition import (CandidateCompetition, competition_loss,
                                    detection_targets, permute_scores)
from .slip_rs_roi_head import SLIP_RS_RoIHead


@contextmanager
def detector_eval(head):
    """Restore even mixed train/eval flags; preserve diagnostic caches."""
    flags = [(module, module.training) for module in head.modules()]
    stats = getattr(head, '_dual_stats', None)
    head.eval()
    try:
        yield
    finally:
        for module, flag in flags:
            module.training = flag
        if stats is not None:
            head._dual_stats = stats


@HEADS.register_module()
class CandidateCompetitionRoIHead(SLIP_RS_RoIHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Adding the branch must not advance the reference model/sampler RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(3407)
            self.competition = CandidateCompetition(
                channels=self.bbox_roi_extractor.out_channels)
        self.competition_observer = None
        self._competition_train_stats = {}
        self._competition_train_loss = None

    def _raw_candidates(self, x, proposal, text, meta, anchors):
        if proposal.ndim != 2 or proposal.size(1) != 5:
            raise ValueError('Competition requires unmodified Nx5 RPN proposals')
        if not len(proposal):
            channels = self.bbox_roi_extractor.out_channels
            return (proposal.new_empty((0, 4)), proposal.new_empty((0, 2)),
                    proposal.new_empty((0, channels, 7, 7)))
        rois = bbox2roi([proposal])
        with torch.no_grad(), detector_eval(self.bbox_head):
            result = self._bbox_forward_test(x, rois, text, anchors)
            boxes, scores = self.bbox_head.get_bboxes(
                rois, result['cls_score'], result['bbox_pred'],
                meta['img_shape'], meta['scale_factor'], rescale=False, cfg=None)
        if boxes.shape != (len(proposal), 4) or scores.shape != (len(proposal), 2):
            raise ValueError('Competition supports one vehicle class only')
        return boxes, scores, result['bbox_feats'].detach()

    def _compete(self, features, boxes, scores, proposal, meta, cfg):
        threshold = float(cfg.score_thr)
        eligible = scores[:, 0] > threshold
        # Train and test use exactly the same eligible candidate set.
        with torch.autocast(device_type=boxes.device.type, enabled=False):
            output = self.competition(
                features[eligible], boxes[eligible], scores[eligible, 0],
                proposal[eligible, 4], meta['img_shape'],
                float(cfg.nms.iou_threshold))
        ranked_scores = scores.clone()
        ranked_scores[eligible, 0] = permute_scores(
            scores[eligible, 0], output['ranking'], threshold)
        return eligible, output, ranked_scores

    def forward_train(self, x, img_metas, proposal_list, gt_bboxes, gt_labels,
                      batch_unique_texts_list, gt_bboxes_ignore=None,
                      gt_domains=None, dosl_text_anchors=None,
                      protection_teacher=None, **kwargs):
        # The reference sampling, bbox, CON and IntraOrth paths execute once, first.
        losses = super().forward_train(
            x, img_metas, proposal_list, gt_bboxes, gt_labels,
            batch_unique_texts_list, gt_bboxes_ignore,
            gt_domains=gt_domains, dosl_text_anchors=dosl_text_anchors,
            protection_teacher=protection_teacher, **kwargs)
        if gt_bboxes_ignore is not None and any(
                value is not None and value.numel() for value in gt_bboxes_ignore):
            raise ValueError('Competition does not yet implement ignored GT targets')
        terms, stats = [], []
        for i, (proposal, meta) in enumerate(zip(proposal_list, img_metas)):
            # This extra pass must not consume any reference dropout RNG.
            devices = [proposal.device.index] if proposal.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                boxes, scores, features = self._raw_candidates(
                    [v[i:i+1].detach() for v in x], proposal,
                    batch_unique_texts_list[i].detach(), meta, dosl_text_anchors)
            eligible, output, reordered = self._compete(
                features, boxes, scores, proposal, meta, self.test_cfg)
            targets = detection_targets(boxes[eligible], gt_bboxes[i])
            term = competition_loss(output, targets)
            terms.append(term)
            ref = scores.detach()
            state = targets['target']
            n = int(eligible.sum())
            row = dict(
                competition_candidate_count=ref.new_tensor(float(len(boxes))),
                competition_eligible_count=ref.new_tensor(float(n)),
                competition_matched_count=targets['matched'].float().sum(),
                competition_background_count=state[:, 3].sum(),
                competition_localization_mass=state[:, 1].sum(),
                competition_duplicate_count=state[:, 2].sum(),
                competition_accurate_mass=state[:, 0].sum(),
                competition_mean_iou=targets['best_iou'].sum() / max(n, 1),
                competition_pair_count=(output['neighbors'].sum() - n) / 2,
                competition_permuted_fraction=(reordered[:, 0] != scores[:, 0]).float().sum() / max(n, 1),
                competition_correction_rms=output['correction_rms'].detach())
            stats.append(row)
            if self.competition_observer is not None:
                self.competition_observer('train', meta, dict(
                    boxes=boxes, scores=scores, reordered_scores=reordered,
                    eligible=eligible, targets=targets['target'],
                    owner=targets['owner'], matched_iou=targets['matched_iou'],
                    logits=output['logits'], prototype_cosine=output['prototype_cosine']))
        losses['loss_candidate_competition'] = torch.stack(terms).mean()
        self._competition_train_stats = {
            key: torch.stack([s[key] for s in stats]).mean().detach()
            for key in stats[0]}
        losses.update(self._competition_train_stats)
        self._competition_train_loss = losses['loss_candidate_competition']
        return losses

    def simple_test_bboxes(self, x, img_metas, proposals, text_embeddings,
                           rcnn_test_cfg, rescale=False, dosl_text_anchors=None):
        if rcnn_test_cfg is None:
            return super().simple_test_bboxes(
                x, img_metas, proposals, text_embeddings, rcnn_test_cfg,
                rescale=rescale, dosl_text_anchors=dosl_text_anchors)
        detections, labels = [], []
        for i, (proposal, meta) in enumerate(zip(proposals, img_metas)):
            if proposal.numel() == 0:
                empty_box = proposal.new_zeros((0, 5))
                empty_label = proposal.new_zeros((0,), dtype=torch.long)
                detections.append(empty_box)
                labels.append(empty_label)
                continue
            boxes, scores, features = self._raw_candidates(
                [v[i:i+1] for v in x], proposal, text_embeddings,
                meta, dosl_text_anchors)
            eligible, output, reordered = self._compete(
                features, boxes, scores, proposal, meta, rcnn_test_cfg)
            if rescale and len(boxes):
                boxes = boxes / boxes.new_tensor(meta['scale_factor'])
            # Resolve at call time so the existing stage observer records the
            # actual NMS inputs/outputs, without replacing the NMS algorithm.
            detected, label = bbox_module.multiclass_nms(
                boxes, reordered, rcnn_test_cfg.score_thr,
                rcnn_test_cfg.nms, rcnn_test_cfg.max_per_img)
            detections.append(detected)
            labels.append(label)
            if self.competition_observer is not None:
                self.competition_observer('eval', meta, dict(
                    boxes=boxes, scores=scores, reordered_scores=reordered,
                    eligible=eligible, logits=output['logits'],
                    prototype_cosine=output['prototype_cosine']))
        return detections, labels

"""Same-GT decoded-quality ranking for the existing SLIP-RS RoI head.

The ranking term is deliberately a thin training-only adapter.  It consumes
the sampled positive prefix produced by :class:`SLIP_RS_RoIHead`, while the
base class remains responsible for assignment, sampling, detector losses, and
all CON/IntraOrth terms.  Decoded geometry and quality targets are detached; only
the existing foreground logit receives the ranking gradient.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch.nn import functional as F

from mmdet.core import bbox_overlaps
from mmdet.models.builder import HEADS

from .slip_rs_roi_head import SLIP_RS_RoIHead


_QUALITY_THRESHOLDS = torch.arange(50, 100, 5, dtype=torch.float32) / 100.0
_RANK_STAT_KEYS = (
    'rank_edge_count',
    'rank_reversed_edge_count',
    'rank_active_edge_count',
    'rank_eligible_gt_count',
    'rank_positive_roi_count',
    'rank_gt_injected_edge_count',
    'rank_rpn_only_edge_count',
    'rank_mixed_injected_rpn_edge_count',
    'rank_zero_image_fraction',
)


def _empty_rank_stats(reference: torch.Tensor,
                      positive_roi_count: int = 0) -> Dict[str, torch.Tensor]:
    """Create detached, device-local zero statistics for one image."""

    zero = reference.detach().new_zeros(())
    stats = {key: zero.clone() for key in _RANK_STAT_KEYS}
    stats['rank_positive_roi_count'] = zero + float(positive_roi_count)
    stats['rank_zero_image_fraction'] = zero + 1.0
    return stats


def _rank_edge_data(logits: torch.Tensor,
                    decoded_boxes: torch.Tensor,
                    assigned_gt_boxes: torch.Tensor,
                    assigned_gt_inds: torch.Tensor,
                    nms_iou_threshold: float):
    """Build detached quality and directed edge tensors for one image.

    The returned ``high``/``low`` indices orient every edge from larger q to
    smaller q.  Pair enumeration is upper-triangular, so each unordered pair
    contributes at most one edge.  The helper intentionally keeps all tensors
    on the caller's device; Python only branches on static tensor sizes.
    """

    if logits.ndim != 1:
        raise ValueError('logits must be a one-dimensional vector')
    if decoded_boxes.ndim != 2 or decoded_boxes.size(-1) != 4:
        raise ValueError('decoded_boxes must have shape (N, 4)')
    if assigned_gt_inds.ndim != 1:
        assigned_gt_inds = assigned_gt_inds.reshape(-1)

    n = int(logits.numel())
    if decoded_boxes.size(0) != n or assigned_gt_inds.numel() != n:
        raise ValueError('rank inputs must have the same first dimension')
    if assigned_gt_boxes.ndim != 2 or assigned_gt_boxes.size(-1) != 4:
        raise ValueError('assigned_gt_boxes must have shape (N, 4)')
    if assigned_gt_boxes.size(0) != n:
        raise ValueError('assigned_gt_boxes must align with positive rows')
    if not bool((assigned_gt_inds >= 0).all()):
        raise ValueError('assigned_gt_inds must be non-negative positives')
    if n == 0:
        empty = assigned_gt_inds.new_empty((0,), dtype=torch.long)
        return (logits, logits.new_empty((0,)), empty, empty, empty,
                empty, empty)

    # ``pos_gt_bboxes`` is already aligned with the sampler's positive
    # prefix; no proposal-pool or compact-GT indexing is valid here.
    target_boxes = assigned_gt_boxes

    # Keep all geometry and q computation out of the autograd graph and out of
    # autocast.  The caller's logits are cast to FP32 below, preserving their
    # gradient path while giving the hinge a stable dtype.
    with torch.no_grad(), torch.autocast(
            device_type=logits.device.type, enabled=False):
        decoded = decoded_boxes.detach().float()
        targets = target_boxes.detach().float()
        assigned_iou = bbox_overlaps(decoded, targets, is_aligned=True)
        thresholds = _QUALITY_THRESHOLDS.to(device=assigned_iou.device)
        quality = (assigned_iou[:, None] >= thresholds[None, :]).float().mean(1)
        mutual_iou = bbox_overlaps(decoded, decoded)

        pair_mask = torch.triu(
            torch.ones((n, n), dtype=torch.bool, device=decoded.device),
            diagonal=1)
        pair_mask &= assigned_gt_inds[:, None] == assigned_gt_inds[None, :]
        pair_mask &= mutual_iou > float(nms_iou_threshold)
        q_delta = quality[:, None] - quality[None, :]
        pair_mask &= q_delta != 0
        first, second = torch.where(pair_mask)
        first_is_high = quality[first] > quality[second]
        high = torch.where(first_is_high, first, second)
        low = torch.where(first_is_high, second, first)
        edge_gt = assigned_gt_inds[high]
        edge_q_delta = (quality[high] - quality[low]).detach()

    return (logits, quality, high, low, edge_gt, edge_q_delta,
            assigned_gt_inds)


def _loss_and_stats_from_edges(logits: torch.Tensor,
                               quality: torch.Tensor,
                               high: torch.Tensor,
                               low: torch.Tensor,
                               edge_gt: torch.Tensor,
                               edge_q_delta: torch.Tensor):
    """Reduce directed edge hinges by GT, returning detached diagnostics."""

    with torch.autocast(device_type=logits.device.type, enabled=False):
        logits = logits.float()
        zero = logits.sum() * 0.0
        positive_count = logits.new_tensor(float(logits.numel())).detach()
        if high.numel() == 0:
            stats = _empty_rank_stats(logits, int(logits.numel()))
            stats['rank_positive_roi_count'] = positive_count
            return zero, stats

        logit_delta = logits[high] - logits[low]
        edge_loss = F.relu(edge_q_delta.float() - logit_delta)
        unique_gt, inverse = torch.unique(
            edge_gt, sorted=False, return_inverse=True)
        gt_sums = logits.new_zeros(unique_gt.numel())
        gt_sums.scatter_add_(0, inverse, edge_loss)
        gt_counts = torch.bincount(inverse, minlength=unique_gt.numel())
        gt_means = gt_sums / gt_counts.to(dtype=logits.dtype).clamp_min(1.0)
        loss = gt_means.mean()

        # Equality is deliberately not a reversal: a tie violates the
        # desired strict ordering only through its positive hinge, while this
        # diagnostic isolates genuinely lower-scored high-quality boxes.
        reversed_edges = (logit_delta < 0).sum()
        active_edges = (edge_loss > 0).sum()
        stats = _empty_rank_stats(logits, int(logits.numel()))
        stats['rank_edge_count'] = high.new_tensor(
            float(high.numel()), dtype=torch.float32).detach()
        stats['rank_reversed_edge_count'] = reversed_edges.to(
            dtype=torch.float32).detach()
        stats['rank_active_edge_count'] = active_edges.to(
            dtype=torch.float32).detach()
        stats['rank_eligible_gt_count'] = unique_gt.new_tensor(
            float(unique_gt.numel()), dtype=torch.float32).detach()
        stats['rank_positive_roi_count'] = positive_count
        stats['rank_zero_image_fraction'] = logits.new_zeros(()).detach()
        return loss, stats


def same_gt_quality_rank_loss(
        logits: torch.Tensor,
        decoded_boxes: torch.Tensor,
        assigned_gt_boxes: torch.Tensor,
        assigned_gt_inds: torch.Tensor,
        nms_iou_threshold: float) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Return C2-A same-GT quality ranking loss for one image.

    ``logits`` and all box/index tensors are the *actual positive prefix* of
    the sampled RoIs.  A pair is eligible only when its rows have the same
    assigned GT, decoded mutual IoU is strictly greater than
    ``nms_iou_threshold``, and their fixed quality targets differ.  Quality is
    the mean of the ten detached indicators IoU >= ``.50:.05:.95``.  The
    hinge is ``relu((q_high-q_low) - (z_high-z_low))``.  Edge losses are first
    averaged per GT with at least one edge, then those GT means are averaged;
    an image with no eligible GT contributes a graph-connected zero.

    The function is intentionally image-local.  The RoI-head adapter averages
    its returned image losses over *all* batch images, including zero-edge
    images.  Returned diagnostics are detached scalar tensors; the loss alone
    remains connected to ``logits``.
    """

    if not torch.is_tensor(logits):
        logits = torch.as_tensor(logits)
    if logits.ndim != 1:
        logits = logits.reshape(-1)
    device = logits.device
    decoded_boxes = torch.as_tensor(decoded_boxes, device=device)
    assigned_gt_boxes = torch.as_tensor(assigned_gt_boxes, device=device)
    assigned_gt_inds = torch.as_tensor(
        assigned_gt_inds, device=device, dtype=torch.long).reshape(-1)
    logits_fp32 = logits.float()
    (valid_logits, quality, high, low, edge_gt,
     edge_q_delta, _) = _rank_edge_data(
         logits_fp32, decoded_boxes, assigned_gt_boxes, assigned_gt_inds,
         nms_iou_threshold)
    return _loss_and_stats_from_edges(
        valid_logits, quality, high, low, edge_gt, edge_q_delta)


def _nms_iou_threshold(test_cfg) -> float:
    """Read the unchanged RCNN NMS IoU threshold from a config object."""

    nms_cfg = (test_cfg.get('nms') if isinstance(test_cfg, dict)
               else getattr(test_cfg, 'nms', None))
    if nms_cfg is None:
        raise ValueError('PrototypeQualityRankRoIHead requires test_cfg.nms')
    threshold = (nms_cfg.get('iou_threshold')
                 if isinstance(nms_cfg, dict) else
                 getattr(nms_cfg, 'iou_threshold', None))
    if threshold is None:
        raise ValueError('test_cfg.nms.iou_threshold is required')
    return float(threshold)


def _foreground_logit_slice(scores: torch.Tensor, sampling_result,
                            positive_count: int):
    """Select each positive's foreground logit using its actual GT label."""

    scores = scores[:positive_count]
    if scores.ndim != 2:
        raise ValueError('classification scores must be an N-by-C matrix')
    if scores.size(1) == 0:
        raise ValueError('classification scores have no foreground column')

    labels = getattr(sampling_result, 'pos_gt_labels', None)
    if labels is None:
        raise ValueError('pos_gt_labels are required for rank-logit selection')
    labels = torch.as_tensor(
        labels, device=scores.device, dtype=torch.long).reshape(-1)
    if labels.numel() != positive_count:
        raise ValueError('pos_gt_labels must align with the positive prefix')

    # SLIP-RS uses the final prompt as background when more than one prompt is
    # present.  A one-column score has no separate background column.
    foreground_limit = scores.size(1) if scores.size(1) == 1 else scores.size(1) - 1
    valid = (labels >= 0) & (labels < foreground_limit)
    if not bool(valid.all()):
        raise ValueError('positive labels must index foreground logits')
    selected = scores.gather(1, labels[:, None]).squeeze(1)
    return selected, valid


@HEADS.register_module()
class PrototypeQualityRankRoIHead(SLIP_RS_RoIHead):
    """Existing SLIP-RS RoI head plus the authorized C2-A rank term."""

    def _bbox_forward_train(self, x, sampling_results, gt_bboxes, gt_labels,
                            batch_unique_texts_list, gt_domains,
                            gt_nuisance_domains, dosl_text_anchors,
                            protection_teacher, img_metas):
        # Keep the reference training path intact and invoke it exactly once.
        bbox_results = super()._bbox_forward_train(
            x, sampling_results, gt_bboxes, gt_labels,
            batch_unique_texts_list, gt_domains, gt_nuisance_domains,
            dosl_text_anchors, protection_teacher, img_metas)

        rank_loss, rank_stats = self._quality_rank_batch(
            bbox_results, sampling_results, img_metas, gt_bboxes)
        bbox_results['loss_bbox']['loss_roi_quality_rank'] = rank_loss
        bbox_results['loss_bbox'].update(rank_stats)
        return bbox_results

    def _quality_rank_batch(self, bbox_results, sampling_results, img_metas, gt_bboxes):
        """Build rank rows from sampled prefixes and reduce a batch.

        ``rank_*_count`` diagnostics are sums over every batch image,
        including zero-edge images; ``rank_zero_image_fraction`` is the mean
        zero-edge indicator over that same all-image denominator.  The loss is
        the mean of one image loss per batch image.
        """

        if not len(sampling_results) == len(img_metas) == len(gt_bboxes):
            raise ValueError('sampling_results, image metadata and GT batch must align')
        bbox_pred = bbox_results.get('bbox_pred')
        score_list = bbox_results.get('img_cls_score_list')
        if bbox_pred is None or not torch.is_tensor(bbox_pred):
            raise ValueError('C2-A requires a tensor bbox_pred')
        if bbox_pred.ndim < 2 or bbox_pred.shape[-1] != 4:
            raise AssertionError(
                'C2-A requires the reference class-agnostic 4-column bbox_pred')
        if score_list is None:
            raise ValueError('C2-A requires image classification scores')

        row_counts = [int(result.bboxes.size(0)) for result in sampling_results]
        if int(bbox_pred.reshape(-1, 4).size(0)) != sum(row_counts):
            raise ValueError('bbox_pred does not align with sampled RoIs')
        bbox_pred_list = list(bbox_pred.reshape(-1, 4).split(row_counts, dim=0))
        threshold = _nms_iou_threshold(self.test_cfg)

        # ``_bbox_forward`` groups only image IDs present in ``rois``.  Walk
        # the sampling results and consume one score tensor only for a
        # non-empty sampled image, preserving all zero images in the reducer.
        score_index = 0
        image_losses = []
        image_stats = []
        for image_id, (result, pred, meta) in enumerate(
                zip(sampling_results, bbox_pred_list, img_metas)):
            row_count = row_counts[image_id]
            if row_count > 0:
                if score_index >= len(score_list):
                    raise ValueError('classification scores miss a sampled image')
                image_scores = score_list[score_index]
                score_index += 1
                if image_scores.size(0) != row_count:
                    raise ValueError('classification scores do not align with sampled RoIs')
            else:
                image_scores = None

            positive_count = int(result.pos_bboxes.size(0))
            if positive_count > 0:
                logits, valid_fg = _foreground_logit_slice(
                    image_scores, result, positive_count)
                with torch.no_grad(), torch.autocast(
                        device_type=pred.device.type, enabled=False):
                    decoded = self.bbox_head.bbox_coder.decode(
                        result.pos_bboxes.detach().float(),
                        pred[:positive_count].detach().float(),
                        max_shape=meta['img_shape'])
                    decoded = decoded.detach().float()
                    targets = result.pos_gt_bboxes.detach().float()
                    assigned = torch.as_tensor(
                        result.pos_assigned_gt_inds, device=pred.device,
                        dtype=torch.long).reshape(-1)
                    image_gt = gt_bboxes[image_id]
                    if image_gt.ndim != 2 or image_gt.shape[1] != 4:
                        raise ValueError('Each image GT must be an Nx4 tensor')
                    if assigned.numel() != positive_count or not bool(
                            ((assigned >= 0) & (assigned < len(image_gt))).all()):
                        raise ValueError('Positive assigned GT index is out of image GT range')
                    pos_is_gt = torch.as_tensor(
                        getattr(result, 'pos_is_gt', torch.zeros(
                            (positive_count,), dtype=torch.bool,
                            device=pred.device)),
                        device=pred.device, dtype=torch.bool).reshape(-1)
                if valid_fg.numel() != positive_count:
                    raise ValueError('foreground mask does not align with positives')
                logits = logits.float()
                decoded = decoded[valid_fg]
                targets = targets[valid_fg]
                assigned = assigned[valid_fg]
                pos_is_gt = pos_is_gt[valid_fg]
            else:
                # A negative-only image still has classifier outputs.  Slice
                # an empty view from that tensor so the graph-connected zero
                # returned by the pure loss retains the classifier path.
                if image_scores is not None:
                    logits = image_scores[:0, 0]
                    reference = image_scores
                else:
                    reference = pred if pred.numel() else bbox_pred
                    logits = reference.reshape(-1)[:0]
                logits = logits.float()
                decoded = reference.new_empty((0, 4), dtype=torch.float32)
                targets = reference.new_empty((0, 4), dtype=torch.float32)
                assigned = torch.empty(
                    (0,), dtype=torch.long, device=reference.device)
                pos_is_gt = torch.empty(
                    (0,), dtype=torch.bool, device=reference.device)

            loss_i, stats_i = same_gt_quality_rank_loss(
                logits, decoded, targets, assigned, threshold)
            # Compute the two endpoint-homogeneous partitions for diagnostics
            # only.  Mixed injected/RPN edges are intentionally in neither
            # count, matching the sampler audit convention.
            if logits.numel() > 0:
                injected = pos_is_gt
                with torch.no_grad():
                    _, injected_stats = same_gt_quality_rank_loss(
                        logits[injected], decoded[injected], targets[injected],
                        assigned[injected], threshold)
                    _, rpn_stats = same_gt_quality_rank_loss(
                        logits[~injected], decoded[~injected], targets[~injected],
                        assigned[~injected], threshold)
                stats_i['rank_gt_injected_edge_count'] = injected_stats[
                    'rank_edge_count']
                stats_i['rank_rpn_only_edge_count'] = rpn_stats[
                    'rank_edge_count']
                stats_i['rank_mixed_injected_rpn_edge_count'] = (
                    stats_i['rank_edge_count'] - stats_i['rank_gt_injected_edge_count']
                    - stats_i['rank_rpn_only_edge_count']).detach()
            image_losses.append(loss_i)
            image_stats.append(stats_i)

        if score_index != len(score_list):
            raise ValueError('classification scores contain an unexpected image')
        if not image_losses:
            reference = bbox_pred.reshape(-1, 4)
            zero = reference.sum() * 0.0
            return zero.float(), {
                key: zero.detach() for key in _RANK_STAT_KEYS
            }

        rank_loss = torch.stack([loss.float() for loss in image_losses]).mean()
        rank_stats = {}
        for key in _RANK_STAT_KEYS:
            values = [stats[key].detach().float() for stats in image_stats]
            reduced = torch.stack(values)
            # Counts are batch totals (the smoke/audit reports 489 edges and
            # 203 positive RoIs for the first batch).  Only the zero-image
            # indicator is a fraction over all batch images.
            rank_stats[key] = (reduced.mean() if key ==
                               'rank_zero_image_fraction' else
                               reduced.sum()).detach()
        return rank_loss, rank_stats


__all__ = [
    'PrototypeQualityRankRoIHead',
    'same_gt_quality_rank_loss',
]

import argparse
import json
import os
from collections import defaultdict

import mmcv
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import CLIP.clip as clip
from mmcv import Config
from mmcv.runner import load_checkpoint

from mmdet.core import bbox2roi, bbox_overlaps
from mmdet.models import build_detector


def parse_args():
    parser = argparse.ArgumentParser(
        description='Build a frozen visual vehicle/hard-background task axis.')
    parser.add_argument('config')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-images', type=int, default=-1)
    parser.add_argument('--hard-background-per-image', type=int, default=16)
    parser.add_argument('--bg-iou-thr', type=float, default=0.0)
    parser.add_argument(
        '--score-mode',
        choices=('margin', 'vehicle', 'visual-prototype', 'visual-probe',
                 'visual-probe-matched-consensus', 'visual-probe-miner',
                 'visual-negative-margin', 'visual-probe-worstgroup-miner',
                 'rpn-objectness'),
        default='margin',
        help='Rank background proposals by vehicle-background margin or by '
        'raw vehicle logit. visual-prototype ranks by cosine similarity to '
        'a group-balanced positive visual prototype. visual-probe fits a '
        'group/image-balanced visual vehicle-vs-negative linear probe. '
        'visual-probe-matched-consensus uses geometry-matched sampled RoIs '
        'and a leave-one-group-out probe consensus. visual-probe-miner uses '
        'a precomputed matched-consensus probe only to rank hard background; '
        'the saved IntraOrth axis remains pos_proto minus neg_proto. '
        'visual-negative-margin ranks with the vehicle text direction minus '
        'a text-free visual background seed. visual-probe-worstgroup-miner '
        'requires agreement of every LOSO probe, selecting only cross-group '
        'vehicle-like background. rpn-objectness ranks IoU-zero proposals '
        'by frozen RPN objectness without any text or RoI semantic score.')
    parser.add_argument('--positive-prototype', default=None,
                        help='Axis payload containing pos_proto for visual mining.')
    parser.add_argument('--mining-probe-axis', default=None,
                        help='Matched-consensus visual-probe payload used only '
                        'to rank hard background in visual-probe-miner mode.')
    parser.add_argument('--negative-prototype', default=None,
                        help='Text-free axis payload containing neg_proto for '
                        'visual-negative-margin mining.')
    parser.add_argument('--probe-negative-per-image', type=int, default=16,
                        help='Number of IoU-zero RPN proposals per image used '
                        'as real negatives for visual-probe.')
    parser.add_argument('--probe-matched-pairs-per-image', type=int, default=16,
                        help='Maximum sampled positive/geometry-matched '
                        'negative RoI pairs per image for matched consensus.')
    parser.add_argument('--probe-steps', type=int, default=200,
                        help='Full-batch optimizer steps for visual-probe.')
    parser.add_argument('--probe-lr', type=float, default=0.05)
    parser.add_argument('--probe-weight-decay', type=float, default=1e-4)
    parser.add_argument(
        '--fisher-axis', action='store_true',
        help='Replace the prototype-difference direction with an OAS-shrunk '
        'Fisher direction estimated from the same group/image-balanced RoIs.')
    return parser.parse_args()


def load_coco_boxes(ann_file):
    with open(ann_file, 'r') as f:
        coco = json.load(f)
    anns_by_image = defaultdict(list)
    for ann in coco.get('annotations', []):
        if ann.get('iscrowd', 0):
            continue
        x, y, w, h = ann['bbox']
        if w <= 1 or h <= 1:
            continue
        anns_by_image[int(ann['image_id'])].append(
            (float(x), float(y), float(x + w), float(y + h),
             int(ann.get('domain_id', -1))))
    images = sorted(coco.get('images', []), key=lambda item: int(item['id']))
    return images, anns_by_image


def resize_norm_pad(img, cfg):
    img_scale = None
    for step in cfg.data.train.pipeline:
        if step.get('type') == 'Resize':
            img_scale = tuple(step.get('img_scale', (1024, 1024)))
            break
    if img_scale is None:
        img_scale = (1024, 1024)
    resized, scale = mmcv.imrescale(img, img_scale, return_scale=True)
    norm = cfg.img_norm_cfg
    resized = mmcv.imnormalize(
        resized,
        np.array(norm['mean'], dtype=np.float32),
        np.array(norm['std'], dtype=np.float32),
        to_rgb=bool(norm.get('to_rgb', True)))
    padded = mmcv.impad_to_multiple(resized, 32)
    tensor = torch.from_numpy(padded.transpose(2, 0, 1)).float().unsqueeze(0)
    return tensor, float(scale), resized.shape[:2], padded.shape[:2]


def roi_embeddings(model, feats, boxes, device):
    if boxes.numel() == 0:
        return None
    rois = bbox2roi([boxes[:, :4]]).to(device)
    extractor = model.roi_head.bbox_roi_extractor
    head = model.roi_head.bbox_head
    roi_feats = extractor(feats[:extractor.num_inputs], rois)
    roi_feats, _ = head._object_style_normalize(roi_feats)
    x = roi_feats.flatten(1)
    for fc in head.shared_fcs:
        x = head.relu(fc(x))
    emb = head.fc_cls(x)
    return F.normalize(emb.float(), dim=-1, eps=1e-6)


def proposal_scores(model, feats, boxes, text_embeddings, device):
    if boxes.numel() == 0:
        return None
    rois = bbox2roi([boxes[:, :4]]).to(device)
    extractor = model.roi_head.bbox_roi_extractor
    roi_feats = extractor(feats[:extractor.num_inputs], rois)
    logits, _ = model.roi_head.bbox_head.forward_test(
        roi_feats, text_embeddings, rois, dosl_text_anchors=None)
    return logits.float()


def select_hard_background(model, feats, img_meta, gt_boxes, text_embeddings,
                           args, device, positive_proto=None,
                           mining_probe_axis=None, vehicle_text_proto=None,
                           mining_negative_proto=None,
                           mining_probe_axes=None):
    proposals = model.rpn_head.simple_test_rpn(feats, [img_meta])[0]
    if proposals.numel() == 0:
        return proposals.new_zeros((0, 4)), proposals.new_zeros((0,))
    boxes = proposals[:, :4]
    proposal_objectness = (proposals[:, 4]
                            if proposals.size(1) > 4 else
                            torch.arange(
                                proposals.size(0), 0, -1,
                                device=proposals.device,
                                dtype=proposals.dtype))
    if gt_boxes.numel() > 0:
        max_iou = bbox_overlaps(boxes, gt_boxes).max(dim=1).values
        keep = max_iou <= args.bg_iou_thr
        boxes = boxes[keep]
        proposal_objectness = proposal_objectness[keep]
    if boxes.numel() == 0:
        return boxes.new_zeros((0, 4)), boxes.new_zeros((0,))
    if args.score_mode == 'rpn-objectness':
        score = proposal_objectness
    elif args.score_mode in ('visual-prototype', 'visual-probe-miner',
                           'visual-negative-margin',
                           'visual-probe-worstgroup-miner'):
        if args.score_mode == 'visual-prototype':
            reference_axis = positive_proto
            error_message = (
                'positive_proto is required for visual-prototype mining')
        elif args.score_mode == 'visual-probe-miner':
            reference_axis = mining_probe_axis
            error_message = (
                'mining_probe_axis is required for visual-probe-miner mining')
        elif args.score_mode == 'visual-negative-margin':
            reference_axis = None
            error_message = (
                'vehicle_text_proto and mining_negative_proto are required '
                'for visual-negative-margin mining')
        else:
            reference_axis = None
            error_message = (
                'mining_probe_axes are required for '
                'visual-probe-worstgroup-miner mining')
        if (args.score_mode not in (
                'visual-negative-margin', 'visual-probe-worstgroup-miner') and
                reference_axis is None):
            raise ValueError(error_message)
        candidate_embeddings = roi_embeddings(model, feats, boxes, device)
        if candidate_embeddings is None or candidate_embeddings.numel() == 0:
            return boxes.new_zeros((0, 4)), boxes.new_zeros((0,))
        if args.score_mode == 'visual-negative-margin':
            if vehicle_text_proto is None or mining_negative_proto is None:
                raise ValueError(error_message)
            vehicle_score = candidate_embeddings @ vehicle_text_proto.to(
                device=candidate_embeddings.device,
                dtype=candidate_embeddings.dtype)
            background_score = candidate_embeddings @ mining_negative_proto.to(
                device=candidate_embeddings.device,
                dtype=candidate_embeddings.dtype)
            score = vehicle_score - background_score
        elif args.score_mode == 'visual-probe-worstgroup-miner':
            if mining_probe_axes is None or mining_probe_axes.numel() == 0:
                raise ValueError(error_message)
            group_scores = candidate_embeddings @ mining_probe_axes.to(
                device=candidate_embeddings.device,
                dtype=candidate_embeddings.dtype).t()
            # A hard background must be vehicle-like along every
            # leave-one-group-out probe, not merely in an averaged direction.
            # The minimum is parameter free and prevents a car-only shortcut
            # from entering a cross-group common-background prototype.
            score = group_scores.min(dim=1).values
        else:
            score = candidate_embeddings @ reference_axis.to(
                device=candidate_embeddings.device,
                dtype=candidate_embeddings.dtype)
    else:
        logits = proposal_scores(model, feats, boxes, text_embeddings, device)
        if logits is None or logits.numel() == 0:
            return boxes.new_zeros((0, 4)), boxes.new_zeros((0,))
        if args.score_mode == 'margin' and logits.size(1) >= 2:
            score = logits[:, 0] - logits[:, -1]
        else:
            score = logits[:, 0]
    k = min(int(args.hard_background_per_image), int(boxes.size(0)))
    if k <= 0:
        return boxes.new_zeros((0, 4)), boxes.new_zeros((0,))
    top_score, top_idx = torch.topk(score, k=k, largest=True)
    return boxes[top_idx], top_score


def select_real_negative(model, feats, img_meta, gt_boxes, max_count,
                         bg_iou_thr, device):
    """Return deterministic RPN proposals with zero overlap to any GT.

    ``simple_test_rpn`` returns proposals in its normal objectness order.  We
    retain the first ``max_count`` valid proposals, without text or a learned
    positive prototype.  These are the actual negative RoIs used by the
    visual linear probe.
    """
    proposals = model.rpn_head.simple_test_rpn(feats, [img_meta])[0]
    if proposals.numel() == 0:
        return proposals.new_zeros((0, 4))
    boxes = proposals[:, :4]
    if gt_boxes.numel() > 0:
        max_iou = bbox_overlaps(boxes, gt_boxes).max(dim=1).values
        boxes = boxes[max_iou <= float(bg_iou_thr)]
    if boxes.numel() == 0 or max_count <= 0:
        return boxes.new_zeros((0, 4))
    return boxes[:min(int(max_count), int(boxes.size(0)))]


def _roi_fpn_levels(boxes, num_levels, finest_scale):
    if boxes.numel() == 0:
        return boxes.new_zeros((0,), dtype=torch.long)
    width = (boxes[:, 2] - boxes[:, 0]).clamp_min(1.0)
    height = (boxes[:, 3] - boxes[:, 1]).clamp_min(1.0)
    scale = torch.sqrt(width * height)
    levels = torch.floor(torch.log2(scale / float(finest_scale) + 1e-6))
    return levels.clamp(min=0, max=int(num_levels) - 1).long()


def sample_geometry_matched_rois(model, feats, proposals, gt_boxes, domains,
                                 max_pairs, seed):
    """Sample training RoIs and match each positive to a geometric negative.

    The detector's configured MaxIoUAssigner and RandomSampler are reused.
    Matching is within an image and FPN level, without negative reuse, using
    log-area and log-aspect distance.  Non-GT positive proposals are preferred
    over the GT boxes added by the sampler so the probe cannot solve the task
    by recognizing exact GT crop geometry.
    """
    if proposals.numel() == 0 or gt_boxes.numel() == 0 or max_pairs <= 0:
        empty = gt_boxes.new_zeros((0, 4))
        return empty, empty, [], 0, 0
    gt_labels = gt_boxes.new_zeros((gt_boxes.size(0),), dtype=torch.long)
    torch.manual_seed(int(seed))
    assign_result = model.roi_head.bbox_assigner.assign(
        proposals, gt_boxes, None, gt_labels)
    sampling = model.roi_head.bbox_sampler.sample(
        assign_result, proposals, gt_boxes, gt_labels,
        feats=[level_feat for level_feat in feats])
    pos_boxes = sampling.pos_bboxes[:, :4]
    neg_boxes = sampling.neg_bboxes[:, :4]
    if pos_boxes.numel() == 0 or neg_boxes.numel() == 0:
        empty = gt_boxes.new_zeros((0, 4))
        return empty, empty, [], 0, 0

    extractor = model.roi_head.bbox_roi_extractor
    num_levels = int(extractor.num_inputs)
    finest_scale = float(getattr(extractor, 'finest_scale', 56))
    pos_level = _roi_fpn_levels(pos_boxes, num_levels, finest_scale)
    neg_level = _roi_fpn_levels(neg_boxes, num_levels, finest_scale)
    pos_w = (pos_boxes[:, 2] - pos_boxes[:, 0]).clamp_min(1.0)
    pos_h = (pos_boxes[:, 3] - pos_boxes[:, 1]).clamp_min(1.0)
    neg_w = (neg_boxes[:, 2] - neg_boxes[:, 0]).clamp_min(1.0)
    neg_h = (neg_boxes[:, 3] - neg_boxes[:, 1]).clamp_min(1.0)
    pos_log_area = torch.log(pos_w * pos_h)
    neg_log_area = torch.log(neg_w * neg_h)
    pos_log_aspect = torch.log(pos_w / pos_h)
    neg_log_aspect = torch.log(neg_w / neg_h)

    is_gt = sampling.pos_is_gt.bool()
    # Prefer genuine sampled proposals; GT-added positives are fallback only.
    order = torch.cat((
        torch.nonzero(~is_gt, as_tuple=False).squeeze(1),
        torch.nonzero(is_gt, as_tuple=False).squeeze(1)))
    available = torch.ones(neg_boxes.size(0), dtype=torch.bool,
                           device=neg_boxes.device)
    selected_pos = []
    selected_neg = []
    for pos_idx in order.tolist():
        candidates = torch.nonzero(
            available & (neg_level == pos_level[pos_idx]),
            as_tuple=False).squeeze(1)
        if candidates.numel() == 0:
            continue
        distance = (
            (neg_log_area[candidates] - pos_log_area[pos_idx]).square() +
            (neg_log_aspect[candidates] - pos_log_aspect[pos_idx]).square())
        neg_idx = candidates[distance.argmin()]
        selected_pos.append(int(pos_idx))
        selected_neg.append(int(neg_idx))
        available[neg_idx] = False
        if len(selected_pos) >= int(max_pairs):
            break
    if not selected_pos:
        empty = gt_boxes.new_zeros((0, 4))
        return empty, empty, [], 0, 0
    pos_index = torch.tensor(selected_pos, device=pos_boxes.device,
                             dtype=torch.long)
    neg_index = torch.tensor(selected_neg, device=neg_boxes.device,
                             dtype=torch.long)
    assigned_gt = sampling.pos_assigned_gt_inds[pos_index]
    matched_domains = [int(domains[int(idx)])
                       for idx in assigned_gt.tolist()]
    selected_gt = int(is_gt[pos_index].sum().item())
    return (pos_boxes[pos_index], neg_boxes[neg_index], matched_domains,
            selected_gt, len(selected_pos))


def _balanced_sample_weights(groups, image_ids):
    """Equalize image contribution, then group contribution within images."""
    if not groups:
        return torch.empty(0, dtype=torch.float32)
    weights = torch.zeros(len(groups), dtype=torch.float32)
    image_to_indices = defaultdict(list)
    for idx, image_id in enumerate(image_ids):
        image_to_indices[int(image_id)].append(idx)
    image_count = float(len(image_to_indices))
    for image_id, indices in image_to_indices.items():
        group_to_indices = defaultdict(list)
        for idx in indices:
            group_to_indices[int(groups[idx])].append(idx)
        group_count = float(len(group_to_indices))
        for group_indices in group_to_indices.values():
            value = 1.0 / (image_count * group_count * len(group_indices))
            weights[group_indices] = value
    return weights


def _image_balanced_negative_weights(image_ids):
    if not image_ids:
        return torch.empty(0, dtype=torch.float32)
    weights = torch.zeros(len(image_ids), dtype=torch.float32)
    image_to_indices = defaultdict(list)
    for idx, image_id in enumerate(image_ids):
        image_to_indices[int(image_id)].append(idx)
    image_count = float(len(image_to_indices))
    for indices in image_to_indices.values():
        weights[indices] = 1.0 / (image_count * len(indices))
    return weights


def fit_visual_probe(pos_chunks, pos_groups, pos_images, neg_chunks,
                     neg_images, device, steps=200, lr=0.05,
                     weight_decay=1e-4):
    """Fit a frozen-feature, weighted logistic vehicle/background probe."""
    if not pos_chunks or not neg_chunks:
        raise RuntimeError('visual-probe requires positive and negative RoIs')
    pos_x = torch.cat(pos_chunks, dim=0).float()
    neg_x = torch.cat(neg_chunks, dim=0).float()
    if pos_x.size(1) != neg_x.size(1):
        raise RuntimeError('positive and negative probe dimensions differ')
    pos_w = _balanced_sample_weights(pos_groups, pos_images)
    neg_w = _image_balanced_negative_weights(neg_images)
    pos_w = pos_w / pos_w.sum().clamp_min(1e-12)
    neg_w = neg_w / neg_w.sum().clamp_min(1e-12)

    # The probe is the only trainable object.  Full-batch optimization avoids
    # introducing another sampling RNG and makes image/group balancing exact.
    torch.manual_seed(3407)
    probe = nn.Linear(pos_x.size(1), 1, bias=True).to(device)
    optimizer = torch.optim.Adam(
        probe.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    # Compute the diagnostic negative prototype on CPU before transferring
    # features to CUDA; this avoids one host/device synchronization per RoI.
    image_sum = defaultdict(lambda: torch.zeros(pos_x.size(1)))
    image_count = defaultdict(int)
    for idx, image_id in enumerate(neg_images):
        image_sum[int(image_id)] += neg_x[idx]
        image_count[int(image_id)] += 1
    image_means = [image_sum[key] / float(image_count[key])
                   for key in sorted(image_sum)]
    neg_proto = F.normalize(torch.stack(image_means).mean(dim=0), dim=0,
                            eps=1e-6)

    pos_x = pos_x.to(device)
    neg_x = neg_x.to(device)
    pos_w = pos_w.to(device)
    neg_w = neg_w.to(device)

    def objective():
        pos_logits = probe(pos_x).squeeze(1)
        neg_logits = probe(neg_x).squeeze(1)
        pos_loss = (pos_w * F.softplus(-pos_logits)).sum()
        neg_loss = (neg_w * F.softplus(neg_logits)).sum()
        return 0.5 * (pos_loss + neg_loss)

    with torch.no_grad():
        initial_loss = float(objective().cpu())
    probe.train()
    for _ in range(max(int(steps), 1)):
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        optimizer.step()
    probe.eval()
    with torch.no_grad():
        pos_logits = probe(pos_x).squeeze(1)
        neg_logits = probe(neg_x).squeeze(1)
        final_loss = float(objective().cpu())
        balanced_acc = 0.5 * (
            float((pos_w * (pos_logits >= 0).float()).sum().cpu()) +
            float((neg_w * (neg_logits < 0).float()).sum().cpu()))
    raw_weight = probe.weight.detach().float().squeeze(0).cpu()
    raw_norm = raw_weight.norm().clamp_min(1e-12)
    axis = raw_weight / raw_norm

    # A negative prototype is retained for diagnostics only; it is not used
    # to define the axis.  It uses equal image contribution, matching the
    # weighting used by the probe objective.
    neg_proto = neg_proto.detach().cpu()
    return axis, dict(
        probe_weight=raw_weight,
        probe_bias=probe.bias.detach().float().view(()).cpu(),
        probe_weight_norm=raw_norm.cpu(),
        probe_initial_loss=torch.tensor(initial_loss),
        probe_final_loss=torch.tensor(final_loss),
        probe_balanced_accuracy=torch.tensor(balanced_acc),
        probe_positive_count=int(pos_x.size(0)),
        probe_negative_count=int(neg_x.size(0)),
        probe_positive_image_count=len(set(int(x) for x in pos_images)),
        probe_negative_image_count=len(set(int(x) for x in neg_images)),
        probe_group_count=len(set(int(x) for x in pos_groups)),
        neg_proto=neg_proto)


def fit_matched_probe_consensus(pos_chunks, pos_groups, pos_images,
                                neg_chunks, neg_images, device, steps=200,
                                lr=0.05, weight_decay=1e-4):
    """Fit leave-one-group-out probes and retain their shared direction."""
    if not pos_chunks or not neg_chunks:
        raise RuntimeError('matched probe requires positive/negative pairs')
    pos_cpu = torch.cat(pos_chunks, dim=0).float()
    neg_cpu = torch.cat(neg_chunks, dim=0).float()
    if pos_cpu.size(0) != neg_cpu.size(0):
        raise RuntimeError('matched probe expects one negative per positive')
    groups_present = sorted(set(int(x) for x in pos_groups))
    if len(groups_present) < 2:
        raise RuntimeError('matched consensus requires at least two groups')

    neg_w = _image_balanced_negative_weights(neg_images)
    neg_w = (neg_w / neg_w.sum().clamp_min(1e-12)).to(device)
    pos_x = pos_cpu.to(device)
    neg_x = neg_cpu.to(device)

    axes = []
    biases = []
    initial_losses = []
    final_losses = []
    balanced_accuracies = []
    train_positive_counts = []
    for heldout in groups_present:
        keep_cpu = torch.tensor(
            [int(group) != heldout for group in pos_groups],
            dtype=torch.bool)
        kept_groups = [group for group, keep in zip(pos_groups, keep_cpu)
                       if bool(keep)]
        kept_images = [image for image, keep in zip(pos_images, keep_cpu)
                       if bool(keep)]
        pos_w = _balanced_sample_weights(kept_groups, kept_images)
        pos_w = (pos_w / pos_w.sum().clamp_min(1e-12)).to(device)
        keep = keep_cpu.to(device)

        torch.manual_seed(3407)
        probe = nn.Linear(pos_x.size(1), 1, bias=True).to(device)
        optimizer = torch.optim.Adam(
            probe.parameters(), lr=float(lr),
            weight_decay=float(weight_decay))

        def objective():
            pos_logits = probe(pos_x[keep]).squeeze(1)
            neg_logits = probe(neg_x).squeeze(1)
            pos_loss = (pos_w * F.softplus(-pos_logits)).sum()
            neg_loss = (neg_w * F.softplus(neg_logits)).sum()
            return 0.5 * (pos_loss + neg_loss)

        with torch.no_grad():
            initial_losses.append(float(objective().cpu()))
        for _ in range(max(int(steps), 1)):
            optimizer.zero_grad(set_to_none=True)
            loss = objective()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            pos_logits = probe(pos_x[keep]).squeeze(1)
            neg_logits = probe(neg_x).squeeze(1)
            final_losses.append(float(objective().cpu()))
            balanced_accuracies.append(0.5 * (
                float((pos_w * (pos_logits >= 0).float()).sum().cpu()) +
                float((neg_w * (neg_logits < 0).float()).sum().cpu())))
        weight = probe.weight.detach().float().squeeze(0).cpu()
        axes.append(F.normalize(weight, dim=0, eps=1e-6))
        biases.append(probe.bias.detach().float().view(()).cpu())
        train_positive_counts.append(int(keep.sum().item()))

    axes_tensor = torch.stack(axes)
    # Label orientation already fixes the sign of every probe.  The SVD sign
    # is arbitrary, so align its first right singular vector to their mean.
    _, singular_values, vh = torch.linalg.svd(
        axes_tensor, full_matrices=False)
    mean_axis = F.normalize(axes_tensor.mean(dim=0), dim=0, eps=1e-6)
    consensus = vh[0]
    if float((consensus * mean_axis).sum()) < 0:
        consensus = -consensus
    consensus = F.normalize(consensus, dim=0, eps=1e-6)

    pairwise = axes_tensor @ axes_tensor.t()
    upper = pairwise[torch.triu(
        torch.ones_like(pairwise, dtype=torch.bool), diagonal=1)]
    stable_energy = singular_values[0].square() / singular_values.square().sum(
    ).clamp_min(1e-12)

    # Diagnostic class prototypes preserve equal image contribution for the
    # matched negatives, but neither prototype defines the probe axis.
    neg_image_sum = defaultdict(lambda: torch.zeros(neg_cpu.size(1)))
    neg_image_count = defaultdict(int)
    for idx, image_id in enumerate(neg_images):
        neg_image_sum[int(image_id)] += neg_cpu[idx]
        neg_image_count[int(image_id)] += 1
    neg_means = [neg_image_sum[key] / float(neg_image_count[key])
                 for key in sorted(neg_image_sum)]
    neg_proto = F.normalize(torch.stack(neg_means).mean(dim=0), dim=0,
                            eps=1e-6)

    return consensus, dict(
        probe_weight=consensus.clone(),
        probe_bias=torch.stack(biases).mean(),
        probe_weight_norm=torch.ones(()),
        probe_initial_loss=torch.tensor(initial_losses).mean(),
        probe_final_loss=torch.tensor(final_losses).mean(),
        probe_balanced_accuracy=torch.tensor(balanced_accuracies).mean(),
        probe_positive_count=int(pos_cpu.size(0)),
        probe_negative_count=int(neg_cpu.size(0)),
        probe_positive_image_count=len(set(int(x) for x in pos_images)),
        probe_negative_image_count=len(set(int(x) for x in neg_images)),
        probe_group_count=len(groups_present),
        probe_loso_heldout_groups=torch.tensor(groups_present),
        probe_loso_axes=axes_tensor,
        probe_loso_biases=torch.stack(biases),
        probe_loso_train_positive_counts=torch.tensor(train_positive_counts),
        probe_loso_final_losses=torch.tensor(final_losses),
        probe_loso_balanced_accuracies=torch.tensor(balanced_accuracies),
        probe_loso_pairwise_cos_mean=(
            upper.mean() if upper.numel() else torch.ones(())),
        probe_loso_pairwise_cos_min=(
            upper.min() if upper.numel() else torch.ones(())),
        probe_loso_consensus_energy=stable_energy,
        neg_proto=neg_proto)


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if 'pretrained' in cfg.model:
        cfg.model.pretrained = None
    model = build_detector(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    ann_file = cfg.data.train.ann_file
    img_prefix = cfg.data.train.img_prefix
    images, anns_by_image = load_coco_boxes(ann_file)
    if args.max_images > 0:
        images = images[:args.max_images]

    group_map = cfg.model.roi_head.bbox_head.get(
        'dosl_domain_group_map', [0, 0, 1, 2, 3])
    pos_group_sum = {}
    pos_group_count = defaultdict(int)
    pos_group_second_sum = {}
    hard_bg_image_sum = None
    hard_bg_raw_image_sum = None
    hard_bg_image_second_sum = None
    hard_bg_image_count = 0
    hard_bg_total = 0
    hard_bg_score_sum = 0.0
    pos_total = 0
    probe_pos_chunks = []
    probe_pos_groups = []
    probe_pos_images = []
    probe_neg_chunks = []
    probe_neg_images = []
    probe_matched_gt_count = 0
    probe_matched_pair_count = 0

    mining_positive_proto = None
    if args.score_mode == 'visual-prototype':
        if not args.positive_prototype:
            raise ValueError(
                '--positive-prototype is required for visual-prototype mode')
        prototype_payload = torch.load(
            args.positive_prototype, map_location='cpu')
        mining_positive_proto = F.normalize(
            prototype_payload['pos_proto'].float().view(-1), dim=0, eps=1e-6)

    mining_probe_axis = None
    mining_probe_axes = None
    mining_probe_payload = None
    if args.score_mode in ('visual-probe-miner',
                           'visual-probe-worstgroup-miner'):
        if not args.mining_probe_axis:
            raise ValueError(
                '--mining-probe-axis is required for visual-probe-miner mode')
        mining_probe_payload = torch.load(
            args.mining_probe_axis, map_location='cpu')
        if 'axis' not in mining_probe_payload:
            raise KeyError(
                'mining probe payload must contain an axis tensor')
        mining_probe_axis = F.normalize(
            mining_probe_payload['axis'].float().view(-1), dim=0, eps=1e-6)
        if args.score_mode == 'visual-probe-worstgroup-miner':
            if 'probe_loso_axes' not in mining_probe_payload:
                raise KeyError(
                    'worstgroup miner requires probe_loso_axes in its '
                    'matched-consensus payload')
            mining_probe_axes = F.normalize(
                mining_probe_payload['probe_loso_axes'].float(), dim=1,
                eps=1e-6)

    mining_negative_proto = None
    mining_negative_payload = None
    vehicle_text_proto = None
    if args.score_mode == 'visual-negative-margin':
        if not args.negative_prototype:
            raise ValueError(
                '--negative-prototype is required for visual-negative-margin mode')
        mining_negative_payload = torch.load(
            args.negative_prototype, map_location='cpu')
        if 'neg_proto' not in mining_negative_payload:
            raise KeyError(
                'negative prototype payload must contain a neg_proto tensor')
        mining_negative_proto = F.normalize(
            mining_negative_payload['neg_proto'].float().view(-1),
            dim=0, eps=1e-6)
        # Do not call ``extract_text_embedding`` here: it always appends a
        # background prompt.  This mode intentionally encodes only vehicle;
        # the background reference is exclusively the visual seed above.
        with torch.no_grad():
            vehicle_tokens = clip.tokenize(['vehicle']).to(device)
            vehicle_text_proto = F.normalize(
                model.text_encoder(vehicle_tokens).float()[0], dim=0,
                eps=1e-6).cpu()

    with torch.no_grad():
        text_embeddings = None
        if args.score_mode not in (
                'visual-prototype', 'visual-probe',
                'visual-probe-matched-consensus', 'visual-probe-miner',
                'visual-negative-margin', 'visual-probe-worstgroup-miner',
                'rpn-objectness'):
            text_embeddings = model.extract_text_embedding(
                ['vehicle'], device=device, train_mode=False)
        for image_index, info in enumerate(images, 1):
            anns = anns_by_image.get(int(info['id']), [])
            if not anns:
                continue
            img_path = os.path.join(img_prefix, info['file_name'])
            img = mmcv.imread(img_path)
            if img is None:
                raise FileNotFoundError(img_path)
            img_tensor, scale, (valid_h, valid_w), (pad_h, pad_w) = (
                resize_norm_pad(img, cfg))
            img_tensor = img_tensor.to(device)
            boxes = torch.tensor(
                [[x1 * scale, y1 * scale, x2 * scale, y2 * scale]
                 for x1, y1, x2, y2, _ in anns],
                dtype=torch.float32,
                device=device)
            domains = [domain for *_, domain in anns]
            img_meta = dict(
                ori_shape=img.shape,
                img_shape=(valid_h, valid_w, 3),
                pad_shape=(pad_h, pad_w, 3),
                scale_factor=np.array([scale, scale, scale, scale],
                                      dtype=np.float32),
                flip=False)
            feats = model.extract_feat(img_tensor)

            pos_emb = roi_embeddings(model, feats, boxes, device)
            if pos_emb is not None:
                probe_pos_embs = []
                probe_pos_group_ids = []
                for emb, domain in zip(pos_emb, domains):
                    if domain < 0 or domain >= len(group_map):
                        continue
                    group = int(group_map[domain])
                    emb_cpu = emb.detach().cpu()
                    if group not in pos_group_sum:
                        pos_group_sum[group] = torch.zeros_like(emb_cpu)
                        pos_group_second_sum[group] = torch.zeros(
                            emb_cpu.numel(), emb_cpu.numel(), dtype=torch.float32)
                    pos_group_sum[group] += emb_cpu
                    pos_group_second_sum[group] += torch.outer(emb_cpu, emb_cpu)
                    pos_group_count[group] += 1
                    pos_total += 1
                    if args.score_mode == 'visual-probe':
                        probe_pos_embs.append(emb_cpu)
                        probe_pos_group_ids.append(group)
                if args.score_mode == 'visual-probe' and probe_pos_embs:
                    probe_pos_chunks.append(torch.stack(probe_pos_embs))
                    probe_pos_groups.extend(probe_pos_group_ids)
                    probe_pos_images.extend(
                        [image_index] * len(probe_pos_embs))

            if args.score_mode == 'visual-probe':
                neg_boxes = select_real_negative(
                    model, feats, img_meta, boxes,
                    args.probe_negative_per_image, args.bg_iou_thr, device)
                neg_emb = roi_embeddings(model, feats, neg_boxes, device)
                if neg_emb is not None and neg_emb.numel() > 0:
                    neg_cpu = neg_emb.detach().cpu()
                    probe_neg_chunks.append(neg_cpu)
                    probe_neg_images.extend(
                        [image_index] * int(neg_cpu.size(0)))
                    hard_bg_image_count += 1
                    hard_bg_total += int(neg_cpu.size(0))
            elif args.score_mode == 'visual-probe-matched-consensus':
                proposals = model.rpn_head.simple_test_rpn(
                    feats, [img_meta])[0]
                matched_pos_boxes, matched_neg_boxes, matched_domains, \
                    selected_gt, selected_count = sample_geometry_matched_rois(
                        model, feats, proposals, boxes, domains,
                        args.probe_matched_pairs_per_image,
                        seed=3407 + int(info['id']))
                matched_pos_emb = roi_embeddings(
                    model, feats, matched_pos_boxes, device)
                matched_neg_emb = roi_embeddings(
                    model, feats, matched_neg_boxes, device)
                if (matched_pos_emb is not None and
                        matched_neg_emb is not None and
                        matched_pos_emb.size(0) == matched_neg_emb.size(0) and
                        matched_pos_emb.numel() > 0):
                    valid_indices = []
                    matched_groups = []
                    for idx, domain in enumerate(matched_domains):
                        if 0 <= domain < len(group_map):
                            valid_indices.append(idx)
                            matched_groups.append(int(group_map[domain]))
                    if valid_indices:
                        valid_index = torch.tensor(
                            valid_indices, device=matched_pos_emb.device,
                            dtype=torch.long)
                        pos_cpu = matched_pos_emb[valid_index].detach().cpu()
                        neg_cpu = matched_neg_emb[valid_index].detach().cpu()
                        probe_pos_chunks.append(pos_cpu)
                        probe_neg_chunks.append(neg_cpu)
                        probe_pos_groups.extend(matched_groups)
                        probe_pos_images.extend(
                            [image_index] * int(pos_cpu.size(0)))
                        probe_neg_images.extend(
                            [image_index] * int(neg_cpu.size(0)))
                        hard_bg_image_count += 1
                        hard_bg_total += int(neg_cpu.size(0))
                        probe_matched_pair_count += int(pos_cpu.size(0))
                        # Invalid-domain rows are absent in this dataset; use
                        # the exact selected fraction when all rows survive.
                        if len(valid_indices) == int(selected_count):
                            probe_matched_gt_count += int(selected_gt)
            else:
                hard_bg_boxes, hard_bg_scores = select_hard_background(
                    model, feats, img_meta, boxes, text_embeddings, args,
                    device, positive_proto=mining_positive_proto,
                    mining_probe_axis=mining_probe_axis,
                    vehicle_text_proto=vehicle_text_proto,
                    mining_negative_proto=mining_negative_proto,
                    mining_probe_axes=mining_probe_axes)
                hard_bg_emb = roi_embeddings(model, feats, hard_bg_boxes, device)
                if hard_bg_emb is not None and hard_bg_emb.numel() > 0:
                    hard_bg_cpu = hard_bg_emb.detach().cpu().float()
                    hard_bg_raw_mean = hard_bg_cpu.mean(dim=0)
                    hard_bg_second = (
                        hard_bg_cpu.t().matmul(hard_bg_cpu) /
                        float(hard_bg_cpu.size(0)))
                    hard_bg_mean = F.normalize(
                        hard_bg_emb.mean(dim=0), dim=0, eps=1e-6).detach().cpu()
                    hard_bg_image_sum = (
                        hard_bg_mean if hard_bg_image_sum is None
                        else hard_bg_image_sum + hard_bg_mean)
                    hard_bg_raw_image_sum = (
                        hard_bg_raw_mean if hard_bg_raw_image_sum is None
                        else hard_bg_raw_image_sum + hard_bg_raw_mean)
                    hard_bg_image_second_sum = (
                        hard_bg_second if hard_bg_image_second_sum is None
                        else hard_bg_image_second_sum + hard_bg_second)
                    hard_bg_image_count += 1
                    hard_bg_total += int(hard_bg_emb.size(0))
                    hard_bg_score_sum += float(
                        hard_bg_scores.detach().sum().cpu())

            if image_index % 250 == 0 or image_index == len(images):
                avg_score = (hard_bg_score_sum / hard_bg_total
                             if hard_bg_total > 0 else 0.0)
                print(
                    f'processed {image_index}/{len(images)} images, '
                    f'pos={pos_total}, hard_bg_rois={hard_bg_total}, '
                    f'hard_bg_images={hard_bg_image_count}, '
                    f'avg_hard_bg_score={avg_score:.4f}',
                    flush=True)

    if not pos_group_sum:
        raise RuntimeError('no positive vehicle embeddings collected')
    if (args.score_mode not in (
            'visual-probe', 'visual-probe-matched-consensus') and
            (hard_bg_image_sum is None or hard_bg_image_count <= 0)):
        raise RuntimeError('no hard background embeddings collected')

    group_means = []
    for group in sorted(pos_group_sum):
        group_mean = pos_group_sum[group] / float(pos_group_count[group])
        group_means.append(F.normalize(group_mean, dim=0, eps=1e-6))
    pos_proto = F.normalize(torch.stack(group_means).mean(dim=0), dim=0,
                            eps=1e-6)
    probe_payload = {}
    if args.score_mode == 'visual-probe':
        axis, probe_payload = fit_visual_probe(
            probe_pos_chunks, probe_pos_groups, probe_pos_images,
            probe_neg_chunks, probe_neg_images, device,
            steps=args.probe_steps, lr=args.probe_lr,
            weight_decay=args.probe_weight_decay)
        neg_proto = probe_payload.pop('neg_proto')
        raw_axis = probe_payload['probe_weight']
    elif args.score_mode == 'visual-probe-matched-consensus':
        axis, probe_payload = fit_matched_probe_consensus(
            probe_pos_chunks, probe_pos_groups, probe_pos_images,
            probe_neg_chunks, probe_neg_images, device,
            steps=args.probe_steps, lr=args.probe_lr,
            weight_decay=args.probe_weight_decay)
        neg_proto = probe_payload.pop('neg_proto')
        raw_axis = probe_payload['probe_weight']
        probe_payload['probe_matched_pair_count'] = int(
            probe_matched_pair_count)
        probe_payload['probe_matched_gt_positive_count'] = int(
            probe_matched_gt_count)
        probe_payload['probe_matched_gt_positive_fraction'] = torch.tensor(
            float(probe_matched_gt_count) /
            max(float(probe_matched_pair_count), 1.0))
    else:
        neg_proto = F.normalize(
            hard_bg_image_sum / float(hard_bg_image_count), dim=0, eps=1e-6)
        raw_axis = pos_proto - neg_proto
        axis = F.normalize(raw_axis, dim=0, eps=1e-6)

    fisher_shrinkage = torch.tensor(0.0)
    fisher_condition = torch.tensor(0.0)
    if args.fisher_axis:
        if hard_bg_image_second_sum is None or hard_bg_raw_image_sum is None:
            raise RuntimeError('Fisher axis requires visual hard backgrounds')
        pos_covariances = []
        for group in sorted(pos_group_sum):
            count = float(pos_group_count[group])
            mean = pos_group_sum[group] / count
            second = pos_group_second_sum[group] / count
            pos_covariances.append(second - torch.outer(mean, mean))
        pos_cov = torch.stack(pos_covariances).mean(dim=0)
        neg_mean = hard_bg_raw_image_sum / float(hard_bg_image_count)
        neg_second = hard_bg_image_second_sum / float(hard_bg_image_count)
        neg_cov = neg_second - torch.outer(neg_mean, neg_mean)
        covariance = 0.5 * (pos_cov + neg_cov)
        covariance = 0.5 * (covariance + covariance.t())
        dim = covariance.size(0)
        trace = covariance.trace()
        trace_square = covariance.square().sum()
        effective_count = float(
            sum(pos_group_count.values()) + hard_bg_total)
        numerator = ((1.0 - 2.0 / dim) * trace_square + trace.square())
        denominator = ((effective_count + 1.0 - 2.0 / dim) *
                       (trace_square - trace.square() / dim)).clamp_min(1e-12)
        shrinkage = (numerator / denominator).clamp(0.0, 1.0)
        mean_variance = trace / float(dim)
        shrunk = ((1.0 - shrinkage) * covariance +
                  shrinkage * mean_variance * torch.eye(dim))
        # A machine-epsilon ridge only guarantees a solvable numerical
        # system; OAS supplies the statistical regularization.
        shrunk = shrunk + torch.eye(dim) * torch.finfo(shrunk.dtype).eps
        fisher_raw = torch.linalg.solve(shrunk, pos_proto - neg_proto)
        raw_axis = fisher_raw
        axis = F.normalize(fisher_raw, dim=0, eps=1e-6)
        fisher_shrinkage = shrinkage.detach().cpu()
        fisher_condition = torch.linalg.cond(shrunk).detach().cpu()

    score_semantics = {
        'visual-probe-matched-consensus':
            'loso_consensus_geometry_matched_visual_probe',
        'visual-probe':
            'group_image_balanced_linear_probe_vehicle_vs_real_negative',
        'visual-probe-miner':
            'loso_matched_visual_probe_vehicle_likeness',
        'visual-probe-worstgroup-miner':
            'minimum_loso_group_visual_vehicle_likeness',
        'visual-negative-margin':
            'vehicle_text_minus_textfree_visual_background_seed',
        'rpn-objectness':
            'frozen_rpn_objectness_iou_zero',
        'visual-prototype':
            'cosine_to_group_balanced_positive_visual_prototype',
    }.get(args.score_mode, args.score_mode)

    payload = dict(
        axis=axis.cpu(),
        pos_proto=pos_proto.cpu(),
        neg_proto=neg_proto.cpu(),
        raw_axis=raw_axis.cpu(),
        raw_axis_norm=torch.tensor(float(raw_axis.norm())),
        pos_neg_cos=torch.tensor(float((pos_proto * neg_proto).sum())),
        pos_group_count=dict(pos_group_count),
        hard_background_image_count=int(hard_bg_image_count),
        hard_background_roi_count=int(hard_bg_total),
        hard_background_avg_score=torch.tensor(
            float(hard_bg_score_sum / max(hard_bg_total, 1))),
        hard_background_score_semantics=score_semantics,
        mining_positive_proto_cos=(
            torch.tensor(float((pos_proto * mining_positive_proto).sum()))
            if mining_positive_proto is not None else torch.tensor(0.0)),
        mining_probe_axis_path=(
            args.mining_probe_axis if mining_probe_axis is not None else ''),
        mining_probe_axis_pos_proto_cos=(
            torch.tensor(float((pos_proto * mining_probe_axis).sum()))
            if mining_probe_axis is not None else torch.tensor(0.0)),
        mining_probe_loso_pairwise_cos_mean=(
            mining_probe_payload.get('probe_loso_pairwise_cos_mean',
                                     torch.tensor(0.0))
            if mining_probe_payload is not None else torch.tensor(0.0)),
        mining_probe_loso_consensus_energy=(
            mining_probe_payload.get('probe_loso_consensus_energy',
                                     torch.tensor(0.0))
            if mining_probe_payload is not None else torch.tensor(0.0)),
        mining_probe_group_count=(
            int(mining_probe_axes.size(0))
            if mining_probe_axes is not None else 0),
        mining_negative_prototype_path=(
            args.negative_prototype
            if mining_negative_proto is not None else ''),
        mining_negative_proto_vehicle_cos=(
            torch.tensor(float((mining_negative_proto * vehicle_text_proto).sum()))
            if mining_negative_proto is not None else torch.tensor(0.0)),
        mining_final_negative_seed_cos=(
            torch.tensor(float((neg_proto * mining_negative_proto).sum()))
            if mining_negative_proto is not None else torch.tensor(0.0)),
        annotation_file=ann_file,
        checkpoint=args.checkpoint,
        config=args.config,
        hard_background_per_image=int(args.hard_background_per_image),
        bg_iou_thr=float(args.bg_iou_thr),
        score_mode=args.score_mode,
        fisher_axis=bool(args.fisher_axis),
        fisher_shrinkage=fisher_shrinkage,
        fisher_condition=fisher_condition,
        **probe_payload)
    mmcv.mkdir_or_exist(os.path.dirname(os.path.abspath(args.output)))
    torch.save(payload, args.output)
    print('saved', args.output)
    print('raw_axis_norm', float(payload['raw_axis_norm']))
    print('pos_neg_cos', float(payload['pos_neg_cos']))
    print('pos_group_count', dict(pos_group_count))
    print('hard_background_image_count', hard_bg_image_count)
    print('hard_background_roi_count', hard_bg_total)
    print('hard_background_avg_score', float(payload['hard_background_avg_score']))


if __name__ == '__main__':
    main()

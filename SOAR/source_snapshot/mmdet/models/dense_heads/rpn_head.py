# Copyright (c) OpenMMLab. All rights reserved.
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import ConvModule
from mmcv.ops import batched_nms
from mmcv.runner import force_fp32

from mmdet.core import anchor_inside_flags, images_to_levels
from ..builder import HEADS
from .anchor_head import AnchorHead


def group_balanced_positive_mean(anchor_losses,
                                 gt_indices,
                                 gt_groups,
                                 num_total_pos=None):
    """Reduce positive-anchor losses with one vote per GT and per group.

    ``anchor_losses`` is a scalar loss for each positive anchor.  ``gt_indices``
    must identify the GT instance for every anchor (indices may be global to a
    batch), while ``gt_groups`` gives the mapped group for each anchor.  The
    reduction first averages anchors belonging to the same GT and then averages
    those GT means within each group.  The caller multiplies this mean by the
    legacy positive-sample denominator before combining it with negatives.

    The helper deliberately has no learnable or tunable weighting and returns a
    graph-connected zero when there are no valid positives.
    """
    if anchor_losses.ndim != 1:
        anchor_losses = anchor_losses.reshape(-1)
    gt_indices = gt_indices.reshape(-1).to(device=anchor_losses.device,
                                            dtype=torch.long)
    gt_groups = gt_groups.reshape(-1).to(device=anchor_losses.device,
                                          dtype=torch.long)
    if (anchor_losses.numel() != gt_indices.numel() or
            anchor_losses.numel() != gt_groups.numel()):
        raise ValueError('positive loss and assignment lengths must match')

    valid = torch.isfinite(anchor_losses) & (gt_indices >= 0) & (gt_groups >= 0)
    if not valid.any():
        zero = anchor_losses.sum() * 0.0
        return zero, dict(gt_count=0, group_count=0, pos_anchor_count=0)

    losses = anchor_losses[valid]
    indices = gt_indices[valid]
    groups = gt_groups[valid]
    gt_means = []
    gt_group_values = []
    for gt_id in torch.unique(indices, sorted=True).tolist():
        gt_mask = indices == int(gt_id)
        gt_means.append(losses[gt_mask].mean())
        # An assigned GT has exactly one domain/group.  Taking the first value
        # keeps the helper robust to malformed callers without changing the
        # normal path.
        gt_group_values.append(groups[gt_mask][0])

    gt_means = torch.stack(gt_means)
    gt_group_values = torch.stack(gt_group_values)
    group_means = []
    for group_id in torch.unique(gt_group_values, sorted=True).tolist():
        group_means.append(
            gt_means[gt_group_values == int(group_id)].mean())
    reduced = torch.stack(group_means).mean()
    stats = dict(
        gt_count=int(gt_means.numel()),
        group_count=int(len(group_means)),
        pos_anchor_count=int(losses.numel()))
    return reduced, stats


@HEADS.register_module()
class RPNHead(AnchorHead):
    """RPN head.

    Args:
        in_channels (int): Number of channels in the input feature map.
        init_cfg (dict or list[dict], optional): Initialization config dict.
        num_convs (int): Number of convolution layers in the head. Default 1.
    """  # noqa: W605

    def __init__(self,
                 in_channels,
                 init_cfg=dict(type='Normal', layer='Conv2d', std=0.01),
                 num_convs=1,
                 rpn_group_balanced_positive=False,
                 rpn_domain_group_map=None,
                 **kwargs):
        self.num_convs = num_convs
        self.rpn_group_balanced_positive = bool(
            rpn_group_balanced_positive)
        if rpn_domain_group_map is None:
            rpn_domain_group_map = [0, 0, 1, 2, 3]
        self.rpn_domain_group_map = tuple(int(x)
                                          for x in rpn_domain_group_map)
        super(RPNHead, self).__init__(
            1, in_channels, init_cfg=init_cfg, **kwargs)

    def _init_layers(self):
        """Initialize layers of the head."""
        if self.num_convs > 1:
            rpn_convs = []
            for i in range(self.num_convs):
                if i == 0:
                    in_channels = self.in_channels
                else:
                    in_channels = self.feat_channels
                # use ``inplace=False`` to avoid error: one of the variables
                # needed for gradient computation has been modified by an
                # inplace operation.
                rpn_convs.append(
                    ConvModule(
                        in_channels,
                        self.feat_channels,
                        3,
                        padding=1,
                        inplace=False))
            self.rpn_conv = nn.Sequential(*rpn_convs)
        else:
            self.rpn_conv = nn.Conv2d(
                self.in_channels, self.feat_channels, 3, padding=1)
        self.rpn_cls = nn.Conv2d(self.feat_channels,
                                 self.num_base_priors * self.cls_out_channels,
                                 1)
        self.rpn_reg = nn.Conv2d(self.feat_channels, self.num_base_priors * 4,
                                 1)

    def forward_single(self, x):
        """Forward feature map of a single scale level."""
        x = self.rpn_conv(x)
        x = F.relu(x, inplace=False)
        rpn_cls_score = self.rpn_cls(x)
        rpn_bbox_pred = self.rpn_reg(x)
        return rpn_cls_score, rpn_bbox_pred

    def forward_train(self,
                      x,
                      img_metas,
                      gt_bboxes,
                      gt_labels=None,
                      gt_bboxes_ignore=None,
                      proposal_cfg=None,
                      gt_domains=None,
                      **kwargs):
        """Forward RPN training while preserving optional domain metadata.

        ``BaseDenseHead.forward_train`` accepts arbitrary keyword arguments but
        historically drops them before calling ``loss``.  The RPN override
        keeps that API behavior for ordinary callers and forwards only the
        optional ``gt_domains`` used by the group-balanced reduction.
        """
        outs = self(x)
        losses = self.loss(*outs,
                           gt_bboxes,
                           img_metas,
                           gt_bboxes_ignore=gt_bboxes_ignore,
                           gt_domains=gt_domains)
        if proposal_cfg is None:
            return losses
        proposal_list = self.get_bboxes(*outs,
                                        img_metas=img_metas,
                                        cfg=proposal_cfg)
        return losses, proposal_list

    def _diagnostic_tensors(self, device, *, active=0, gt_count=0,
                            group_count=0, pos_anchor_count=0,
                            fallback=0):
        """Return non-loss RPN coverage diagnostics on ``device``."""
        return dict(
            rpn_cov_active=torch.tensor(float(active), device=device),
            rpn_cov_gt_count=torch.tensor(float(gt_count), device=device),
            rpn_cov_group_count=torch.tensor(float(group_count), device=device),
            rpn_cov_pos_anchor_count=torch.tensor(
                float(pos_anchor_count), device=device),
            rpn_cov_fallback=torch.tensor(float(fallback), device=device))

    def _legacy_loss_with_diagnostics(self, cls_scores, bbox_preds, gt_bboxes,
                                      img_metas, gt_bboxes_ignore, gt_domains,
                                      fallback=1):
        losses = super(RPNHead, self).loss(
            cls_scores,
            bbox_preds,
            gt_bboxes,
            None,
            img_metas,
            gt_bboxes_ignore=gt_bboxes_ignore)
        device = cls_scores[0].device
        losses.update(self._diagnostic_tensors(device, fallback=fallback))
        return dict(loss_rpn_cls=losses['loss_cls'],
                    loss_rpn_bbox=losses['loss_bbox'],
                    **{k: v for k, v in losses.items() if k.startswith('rpn_cov_')})

    def _group_balanced_loss(self, cls_scores, bbox_preds, gt_bboxes,
                             img_metas, gt_bboxes_ignore, gt_domains):
        """Compute RPN losses with group-balanced positive reductions."""
        featmap_sizes = [featmap.size()[-2:] for featmap in cls_scores]
        device = cls_scores[0].device
        anchor_list, valid_flag_list = self.get_anchors(
            featmap_sizes, img_metas, device=device)
        label_channels = self.cls_out_channels if self.use_sigmoid_cls else 1
        targets = self.get_targets(
            anchor_list,
            valid_flag_list,
            gt_bboxes,
            img_metas,
            gt_bboxes_ignore_list=gt_bboxes_ignore,
            gt_labels_list=None,
            label_channels=label_channels,
            return_sampling_results=True)
        if targets is None:
            return None
        (labels_list, label_weights_list, bbox_targets_list,
         bbox_weights_list, num_total_pos, num_total_neg,
         sampling_results_list) = targets
        num_total_samples = (num_total_pos + num_total_neg
                             if self.sampling else num_total_pos)

        num_level_anchors = [anchors.size(0) for anchors in anchor_list[0]]
        concat_anchor_list = [torch.cat(anchors) for anchors in anchor_list]
        all_anchor_list = images_to_levels(concat_anchor_list,
                                           num_level_anchors)

        # Reconstruct assignment indices in the original (unmapped) anchor
        # layout.  ``sampling_result.pos_inds`` indexes valid anchors, while
        # the target tensors returned above are mapped back to all anchors.
        gt_index_images = []
        for image_id, (anchors, flags, sampling_result, meta) in enumerate(
                zip(anchor_list, valid_flag_list, sampling_results_list,
                    img_metas)):
            flat_anchors = torch.cat(anchors)
            flat_flags = torch.cat(flags)
            inside = anchor_inside_flags(flat_anchors, flat_flags,
                                         meta['img_shape'][:2],
                                         self.train_cfg.allowed_border)
            mapped = torch.full((flat_anchors.size(0), ), -1,
                                dtype=torch.long, device=device)
            if sampling_result is not None and sampling_result.pos_inds.numel():
                valid_positions = torch.nonzero(inside, as_tuple=False).reshape(-1)
                original_positions = valid_positions[sampling_result.pos_inds]
                mapped[original_positions] = sampling_result.pos_assigned_gt_inds
            gt_index_images.append(mapped)
        gt_index_levels = images_to_levels(gt_index_images, num_level_anchors)

        # Validate domains before constructing group ids.  Invalid metadata
        # must use the exact legacy reduction instead of silently dropping a
        # positive anchor.
        if (gt_domains is None or len(gt_domains) != len(gt_bboxes) or
                len(self.rpn_domain_group_map) == 0):
            return 'fallback'
        domain_group_images = []
        for image_id, (domains, gt_boxes, gt_indices) in enumerate(
                zip(gt_domains, gt_bboxes, gt_index_images)):
            domains = torch.as_tensor(domains, device=device, dtype=torch.long)
            if domains.numel() != gt_boxes.size(0):
                return 'fallback'
            if domains.numel() and ((domains < 0).any() or
                                    (domains >= len(self.rpn_domain_group_map)).any()):
                return 'fallback'
            mapped_domains = torch.as_tensor(
                self.rpn_domain_group_map, device=device,
                dtype=torch.long)[domains] if domains.numel() else domains
            group_ids = torch.full_like(gt_indices, -1)
            valid = ((gt_indices >= 0) &
                     (gt_indices < mapped_domains.numel()))
            if valid.any():
                group_ids[valid] = mapped_domains[gt_indices[valid]]
            domain_group_images.append(group_ids)
        domain_group_levels = images_to_levels(domain_group_images,
                                               num_level_anchors)

        # Flatten levels in the same order used by AnchorHead.loss_single.
        cls_flat, labels_flat, label_weights_flat = [], [], []
        bbox_flat, bbox_targets_flat, bbox_weights_flat = [], [], []
        gt_flat, group_flat, image_flat = [], [], []
        for level_id in range(len(cls_scores)):
            batch_size = cls_scores[level_id].size(0)
            count = num_level_anchors[level_id]
            cls_flat.append(cls_scores[level_id].permute(0, 2, 3, 1).reshape(
                -1, self.cls_out_channels))
            labels_flat.append(labels_list[level_id].reshape(-1))
            label_weights_flat.append(label_weights_list[level_id].reshape(-1))
            bbox_flat.append(bbox_preds[level_id].permute(0, 2, 3, 1).reshape(
                -1, 4))
            bbox_targets_flat.append(bbox_targets_list[level_id].reshape(-1, 4))
            bbox_weights_flat.append(bbox_weights_list[level_id].reshape(-1, 4))
            gt_flat.append(gt_index_levels[level_id].reshape(-1))
            group_flat.append(domain_group_levels[level_id].reshape(-1))
            image_flat.append(torch.arange(batch_size, device=device).view(
                batch_size, 1).expand(batch_size, count).reshape(-1))

        cls_flat = torch.cat(cls_flat)
        labels_flat = torch.cat(labels_flat)
        label_weights_flat = torch.cat(label_weights_flat)
        bbox_flat = torch.cat(bbox_flat)
        bbox_targets_flat = torch.cat(bbox_targets_flat)
        bbox_weights_flat = torch.cat(bbox_weights_flat)
        gt_flat = torch.cat(gt_flat)
        group_flat = torch.cat(group_flat)
        image_flat = torch.cat(image_flat)

        # Elementwise losses retain the configured loss implementation and
        # weights; only the final positive reduction is changed.
        cls_element = self.loss_cls(
            cls_flat, labels_flat, label_weights_flat,
            reduction_override='none').reshape(cls_flat.size(0), -1).sum(1)
        bbox_for_loss = bbox_flat
        if self.reg_decoded_bbox:
            bbox_for_loss = self.bbox_coder.decode(
                torch.cat([anchors.reshape(-1, 4) for anchors in all_anchor_list]),
                bbox_for_loss)
        bbox_element = self.loss_bbox(
            bbox_for_loss, bbox_targets_flat, bbox_weights_flat,
            reduction_override='none').reshape(bbox_flat.size(0), -1).sum(1)

        raw_pos_mask = ((labels_flat >= 0) &
                        (labels_flat < self.num_classes) &
                        (label_weights_flat > 0))
        # Every positive anchor must be traceable to a GT/domain.  Silently
        # dropping an unmapped anchor would alter the positive loss scale, so
        # use the exact legacy reduction for malformed assignment metadata.
        if (raw_pos_mask & ((gt_flat < 0) | (group_flat < 0))).any():
            return 'fallback'
        pos_mask = raw_pos_mask
        if not pos_mask.any():
            return 'fallback'
        # Use per-image GT offsets so that equal GT indices in different images
        # remain distinct while keeping the pure helper simple.
        offsets = []
        running = 0
        for boxes in gt_bboxes:
            offsets.append(running)
            running += boxes.size(0)
        offset_tensor = torch.as_tensor(offsets, device=device, dtype=torch.long)
        pos_gt = offset_tensor[image_flat[pos_mask]] + gt_flat[pos_mask]
        pos_groups = group_flat[pos_mask]
        pos_cls, cls_stats = group_balanced_positive_mean(
            cls_element[pos_mask], pos_gt, pos_groups, num_total_pos)
        pos_bbox_mask = pos_mask & (bbox_weights_flat.sum(dim=1) > 0)
        if pos_bbox_mask.any():
            pos_bbox, bbox_stats = group_balanced_positive_mean(
                bbox_element[pos_bbox_mask],
                offset_tensor[image_flat[pos_bbox_mask]] + gt_flat[pos_bbox_mask],
                group_flat[pos_bbox_mask], num_total_pos)
        else:
            pos_bbox = bbox_element.sum() * 0.0
            bbox_stats = cls_stats

        valid_cls = label_weights_flat > 0
        neg_cls = cls_element[valid_cls & ~pos_mask].sum()
        denominator = float(max(num_total_samples, 1))
        # ``pos_*`` are means.  Multiplying by the actual positive count gives
        # them exactly the same mass as the legacy sum over positive anchors,
        # while preserving the original denominator (including sampler
        # behavior and the max(inds, 1) convention for empty images).
        actual_pos_count = int(pos_mask.sum().item())
        loss_cls = (neg_cls + pos_cls * float(actual_pos_count)) / (
            denominator + torch.finfo(cls_flat.dtype).eps)
        loss_bbox = pos_bbox * float(actual_pos_count) / (
            denominator + torch.finfo(bbox_flat.dtype).eps)
        stats = self._diagnostic_tensors(
            device,
            active=1,
            gt_count=cls_stats['gt_count'],
            group_count=cls_stats['group_count'],
            pos_anchor_count=cls_stats['pos_anchor_count'],
            fallback=0)
        return dict(loss_rpn_cls=loss_cls,
                    loss_rpn_bbox=loss_bbox,
                    **stats)

    @force_fp32(apply_to=('cls_scores', 'bbox_preds'))
    def loss(self,
             cls_scores,
             bbox_preds,
             gt_bboxes,
             img_metas,
             gt_bboxes_ignore=None,
             gt_domains=None):
        """Compute losses of the head.

        Args:
            cls_scores (list[Tensor]): Box scores for each scale level
                Has shape (N, num_anchors * num_classes, H, W)
            bbox_preds (list[Tensor]): Box energies / deltas for each scale
                level with shape (N, num_anchors * 4, H, W)
            gt_bboxes (list[Tensor]): Ground truth bboxes for each image with
                shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
            img_metas (list[dict]): Meta information of each image, e.g.,
                image size, scaling factor, etc.
            gt_bboxes_ignore (None | list[Tensor]): specify which bounding
                boxes can be ignored when computing the loss.

        Returns:
            dict[str, Tensor]: A dictionary of loss components.
        """
        if not self.rpn_group_balanced_positive:
            losses = super(RPNHead, self).loss(
                cls_scores,
                bbox_preds,
                gt_bboxes,
                None,
                img_metas,
                gt_bboxes_ignore=gt_bboxes_ignore)
            return dict(
                loss_rpn_cls=losses['loss_cls'], loss_rpn_bbox=losses['loss_bbox'])

        if gt_domains is None:
            return self._legacy_loss_with_diagnostics(
                cls_scores, bbox_preds, gt_bboxes, img_metas,
                gt_bboxes_ignore, gt_domains, fallback=1)
        losses = self._group_balanced_loss(
            cls_scores, bbox_preds, gt_bboxes, img_metas, gt_bboxes_ignore,
            gt_domains)
        if ((isinstance(losses, str) and losses == 'fallback') or
                losses is None):
            return self._legacy_loss_with_diagnostics(
                cls_scores, bbox_preds, gt_bboxes, img_metas,
                gt_bboxes_ignore, gt_domains, fallback=1)
        return losses

    def _get_bboxes_single(self,
                           cls_score_list,
                           bbox_pred_list,
                           score_factor_list,
                           mlvl_anchors,
                           img_meta,
                           cfg,
                           rescale=False,
                           with_nms=True,
                           **kwargs):
        """Transform outputs of a single image into bbox predictions.

        Args:
            cls_score_list (list[Tensor]): Box scores from all scale
                levels of a single image, each item has shape
                (num_anchors * num_classes, H, W).
            bbox_pred_list (list[Tensor]): Box energies / deltas from
                all scale levels of a single image, each item has
                shape (num_anchors * 4, H, W).
            score_factor_list (list[Tensor]): Score factor from all scale
                levels of a single image. RPN head does not need this value.
            mlvl_anchors (list[Tensor]): Anchors of all scale level
                each item has shape (num_anchors, 4).
            img_meta (dict): Image meta info.
            cfg (mmcv.Config): Test / postprocessing configuration,
                if None, test_cfg would be used.
            rescale (bool): If True, return boxes in original image space.
                Default: False.
            with_nms (bool): If True, do nms before return boxes.
                Default: True.

        Returns:
            Tensor: Labeled boxes in shape (n, 5), where the first 4 columns
                are bounding box positions (tl_x, tl_y, br_x, br_y) and the
                5-th column is a score between 0 and 1.
        """
        cfg = self.test_cfg if cfg is None else cfg
        cfg = copy.deepcopy(cfg)
        img_shape = img_meta['img_shape']

        # bboxes from different level should be independent during NMS,
        # level_ids are used as labels for batched NMS to separate them
        level_ids = []
        mlvl_scores = []
        mlvl_bbox_preds = []
        mlvl_valid_anchors = []
        nms_pre = cfg.get('nms_pre', -1)
        for level_idx in range(len(cls_score_list)):
            rpn_cls_score = cls_score_list[level_idx]
            rpn_bbox_pred = bbox_pred_list[level_idx]
            assert rpn_cls_score.size()[-2:] == rpn_bbox_pred.size()[-2:]
            rpn_cls_score = rpn_cls_score.permute(1, 2, 0)
            if self.use_sigmoid_cls:
                rpn_cls_score = rpn_cls_score.reshape(-1)
                scores = rpn_cls_score.sigmoid()
            else:
                rpn_cls_score = rpn_cls_score.reshape(-1, 2)
                # We set FG labels to [0, num_class-1] and BG label to
                # num_class in RPN head since mmdet v2.5, which is unified to
                # be consistent with other head since mmdet v2.0. In mmdet v2.0
                # to v2.4 we keep BG label as 0 and FG label as 1 in rpn head.
                scores = rpn_cls_score.softmax(dim=1)[:, 0]
            rpn_bbox_pred = rpn_bbox_pred.permute(1, 2, 0).reshape(-1, 4)

            anchors = mlvl_anchors[level_idx]
            if 0 < nms_pre < scores.shape[0]:
                # sort is faster than topk
                # _, topk_inds = scores.topk(cfg.nms_pre)
                ranked_scores, rank_inds = scores.sort(descending=True)
                topk_inds = rank_inds[:nms_pre]
                scores = ranked_scores[:nms_pre]
                rpn_bbox_pred = rpn_bbox_pred[topk_inds, :]
                anchors = anchors[topk_inds, :]

            mlvl_scores.append(scores)
            mlvl_bbox_preds.append(rpn_bbox_pred)
            mlvl_valid_anchors.append(anchors)
            level_ids.append(
                scores.new_full((scores.size(0), ),
                                level_idx,
                                dtype=torch.long))

        return self._bbox_post_process(mlvl_scores, mlvl_bbox_preds,
                                       mlvl_valid_anchors, level_ids, cfg,
                                       img_shape)

    def _bbox_post_process(self, mlvl_scores, mlvl_bboxes, mlvl_valid_anchors,
                           level_ids, cfg, img_shape, **kwargs):
        """bbox post-processing method.

        Do the nms operation for bboxes in same level.

        Args:
            mlvl_scores (list[Tensor]): Box scores from all scale
                levels of a single image, each item has shape
                (num_bboxes, ).
            mlvl_bboxes (list[Tensor]): Decoded bboxes from all scale
                levels of a single image, each item has shape (num_bboxes, 4).
            mlvl_valid_anchors (list[Tensor]): Anchors of all scale level
                each item has shape (num_bboxes, 4).
            level_ids (list[Tensor]): Indexes from all scale levels of a
                single image, each item has shape (num_bboxes, ).
            cfg (mmcv.Config): Test / postprocessing configuration,
                if None, `self.test_cfg` would be used.
            img_shape (tuple(int)): The shape of model's input image.

        Returns:
            Tensor: Labeled boxes in shape (n, 5), where the first 4 columns
                are bounding box positions (tl_x, tl_y, br_x, br_y) and the
                5-th column is a score between 0 and 1.
        """
        scores = torch.cat(mlvl_scores)
        anchors = torch.cat(mlvl_valid_anchors)
        rpn_bbox_pred = torch.cat(mlvl_bboxes)
        proposals = self.bbox_coder.decode(
            anchors, rpn_bbox_pred, max_shape=img_shape)
        ids = torch.cat(level_ids)

        if cfg.min_bbox_size >= 0:
            w = proposals[:, 2] - proposals[:, 0]
            h = proposals[:, 3] - proposals[:, 1]
            valid_mask = (w > cfg.min_bbox_size) & (h > cfg.min_bbox_size)
            if not valid_mask.all():
                proposals = proposals[valid_mask]
                scores = scores[valid_mask]
                ids = ids[valid_mask]

        if proposals.numel() > 0:
            dets, _ = batched_nms(proposals, scores, ids, cfg.nms)
        else:
            return proposals.new_zeros(0, 5)

        return dets[:cfg.max_per_img]

    def onnx_export(self, x, img_metas):
        """Test without augmentation.

        Args:
            x (tuple[Tensor]): Features from the upstream network, each is
                a 4D-tensor.
            img_metas (list[dict]): Meta info of each image.
        Returns:
            Tensor: dets of shape [N, num_det, 5].
        """
        cls_scores, bbox_preds = self(x)

        assert len(cls_scores) == len(bbox_preds)

        batch_bboxes, batch_scores = super(RPNHead, self).onnx_export(
            cls_scores, bbox_preds, img_metas=img_metas, with_nms=False)
        # Use ONNX::NonMaxSuppression in deployment
        from mmdet.core.export import add_dummy_nms_for_onnx
        cfg = copy.deepcopy(self.test_cfg)
        score_threshold = cfg.nms.get('score_thr', 0.0)
        nms_pre = cfg.get('deploy_nms_pre', -1)
        # Different from the normal forward doing NMS level by level,
        # we do NMS across all levels when exporting ONNX.
        dets, _ = add_dummy_nms_for_onnx(batch_bboxes, batch_scores,
                                         cfg.max_per_img,
                                         cfg.nms.iou_threshold,
                                         score_threshold, nms_pre,
                                         cfg.max_per_img)
        return dets

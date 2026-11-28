# Copyright (c) OpenMMLab. All rights reserved.
import os
import xml.etree.ElementTree as ET

import torch

from mmdet.core import bbox2result, bbox2roi, build_assigner, build_sampler
from mmdet.models.builder import HEADS, build_head, build_roi_extractor
from mmcv.runner import BaseModule


@HEADS.register_module()
class SLIP_RS_RoIHead(BaseModule):
    def __init__(self,
                 bbox_roi_extractor=None,
                 bbox_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 domain_balanced_max_pos_per_group=0,
                 domain_group_map=None,
                 nuisance_domain_xml_dir=None,
                 nuisance_domain_xml_field='UAVangle',
                 init_cfg=None):
        super(SLIP_RS_RoIHead, self).__init__(init_cfg)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.domain_balanced_max_pos_per_group = int(
            domain_balanced_max_pos_per_group)
        self.domain_group_map = list(domain_group_map or [])
        # Acquisition metadata is a training-only nuisance label.  It must
        # remain separate from ``gt_domains``: the latter is the vehicle fine
        # group used by the sampler and the CON construction.
        self.nuisance_domain_xml_dir = nuisance_domain_xml_dir
        self.nuisance_domain_xml_field = str(nuisance_domain_xml_field)
        self._nuisance_domain_cache = {}
        if self.domain_balanced_max_pos_per_group > 0 and not self.domain_group_map:
            raise ValueError('domain_group_map is required when positive RoIs '
                             'are capped by domain')

        if bbox_head is not None:
            self.init_bbox_head(bbox_roi_extractor, bbox_head)

        self.init_assigner_sampler()

    def _nuisance_domains_from_img_metas(self, img_metas, gt_bboxes):
        """Return one acquisition-domain id for each GT box.

        ATR-UMOD stores per-image acquisition information in the original
        XML labels, while the fine vehicle labels live in the COCO file.  A
        single aerial angle applies to every object in an image.  Missing or
        malformed XML is intentionally represented as -1 and excluded by the
        IntraOrth term, rather than silently becoming a learned pseudo-domain.
        """
        if not self.nuisance_domain_xml_dir:
            return None
        domains = []
        for image_id, meta in enumerate(img_metas):
            boxes = gt_bboxes[image_id]
            count = 0 if boxes is None else int(boxes.size(0))
            device = (boxes.device if boxes is not None else 'cpu')
            filename = meta.get('filename', meta.get('ori_filename', ''))
            stem = os.path.splitext(os.path.basename(filename))[0]
            value = self._nuisance_domain_cache.get(stem, None)
            if value is None and stem not in self._nuisance_domain_cache:
                xml_path = os.path.join(self.nuisance_domain_xml_dir,
                                        stem + '.xml')
                try:
                    root = ET.parse(xml_path).getroot()
                    raw = root.findtext(self.nuisance_domain_xml_field)
                    value = int(float(raw)) if raw is not None else -1
                except (OSError, ET.ParseError, TypeError, ValueError):
                    value = -1
                self._nuisance_domain_cache[stem] = value
            if value is None:
                value = -1
            domains.append(torch.full((count,), int(value), device=device,
                                      dtype=torch.long))
        return domains

    def set_epoch(self, epoch):
        if hasattr(self.bbox_head, 'epoch'):
            self.bbox_head.epoch = epoch

    def init_assigner_sampler(self):
        """Initialize assigner and sampler."""
        self.bbox_assigner = None
        self.bbox_sampler = None
        if self.train_cfg:
            self.bbox_assigner = build_assigner(self.train_cfg.assigner)
            self.bbox_sampler = build_sampler(
                self.train_cfg.sampler, context=self)

    def init_bbox_head(self, bbox_roi_extractor, bbox_head):
        """Initialize ``bbox_head``"""
        self.bbox_roi_extractor = build_roi_extractor(bbox_roi_extractor)
        self.bbox_head = build_head(bbox_head)

    def _cap_positive_rois_by_domain(self, sampling_results, gt_domains):
        """Cap each fine group across a batch before detector losses.

        This cap is deliberately applied to the ordinary RCNN sampling
        results, rather than only to CON/IntraOrth.  Hence RPN/RoI detector updates
        in every ablation see the same bounded group imbalance.  The sampler
        already gives each group one source image per batch; the cap prevents
        a dense car image from still contributing hundreds of positive RoIs.
        """
        cap = self.domain_balanced_max_pos_per_group
        self._last_domain_positive_counts = None
        if cap <= 0 or gt_domains is None:
            return
        candidates = {}
        for image_id, result in enumerate(sampling_results):
            if image_id >= len(gt_domains):
                continue
            domains = torch.as_tensor(gt_domains[image_id],
                                      device=result.pos_bboxes.device,
                                      dtype=torch.long).view(-1)
            assigned = result.pos_assigned_gt_inds.to(domains.device)
            for local_index, gt_index in enumerate(assigned.tolist()):
                if gt_index < 0 or gt_index >= domains.numel():
                    continue
                domain = int(domains[gt_index])
                if domain < 0 or domain >= len(self.domain_group_map):
                    continue
                group = int(self.domain_group_map[domain])
                candidates.setdefault(group, []).append((image_id, local_index))

        keep = [torch.ones(result.pos_bboxes.size(0), dtype=torch.bool,
                           device=result.pos_bboxes.device)
                for result in sampling_results]
        for group, entries in candidates.items():
            if len(entries) <= cap:
                continue
            # Select evenly across the proposal order.  This is deterministic
            # and avoids consuming a separate RNG stream in one ablation.
            selected_positions = {
                min((index * len(entries)) // cap, len(entries) - 1)
                for index in range(cap)
            }
            for entry_index, (image_id, local_index) in enumerate(entries):
                if entry_index not in selected_positions:
                    keep[image_id][local_index] = False

        for result, mask in zip(sampling_results, keep):
            if bool(mask.all()):
                continue
            result.pos_inds = result.pos_inds[mask]
            result.pos_bboxes = result.pos_bboxes[mask]
            result.pos_is_gt = result.pos_is_gt[mask]
            result.pos_assigned_gt_inds = result.pos_assigned_gt_inds[mask]
            result.pos_gt_bboxes = result.pos_gt_bboxes[mask]
            if result.pos_gt_labels is not None:
                result.pos_gt_labels = result.pos_gt_labels[mask]

        num_groups = max(self.domain_group_map) + 1
        counts = [0 for _ in range(num_groups)]
        for image_id, result in enumerate(sampling_results):
            if image_id >= len(gt_domains):
                continue
            domains = torch.as_tensor(gt_domains[image_id],
                                      device=result.pos_bboxes.device,
                                      dtype=torch.long).view(-1)
            for gt_index in result.pos_assigned_gt_inds.tolist():
                if 0 <= gt_index < domains.numel():
                    domain = int(domains[gt_index])
                    if 0 <= domain < len(self.domain_group_map):
                        counts[self.domain_group_map[domain]] += 1
        self._last_domain_positive_counts = counts

    def forward_train(self,
                      x,
                      img_metas,
                      proposal_list,
                      gt_bboxes,
                      gt_labels,
                      batch_unique_texts_list,
                      gt_bboxes_ignore=None,
                      gt_domains=None,
                      dosl_text_anchors=None,
                      protection_teacher=None,
                      **kwargs):
        # assign gts and sample proposals
        num_imgs = len(img_metas)
        if gt_bboxes_ignore is None:
            gt_bboxes_ignore = [None for _ in range(num_imgs)]
        sampling_results = []
        for i in range(num_imgs):
            assign_result = self.bbox_assigner.assign(
                proposal_list[i], gt_bboxes[i], gt_bboxes_ignore[i],
                gt_labels[i])
            sampling_result = self.bbox_sampler.sample(
                assign_result,
                proposal_list[i],
                gt_bboxes[i],
                gt_labels[i],
                feats=[lvl_feat[i][None] for lvl_feat in x])
            sampling_results.append(sampling_result)

        self._cap_positive_rois_by_domain(sampling_results, gt_domains)
        gt_nuisance_domains = self._nuisance_domains_from_img_metas(
            img_metas, gt_bboxes)

        losses = dict()
        # bbox head forward and loss
        bbox_results = self._bbox_forward_train(x, sampling_results,
                                                gt_bboxes, gt_labels,
                                                batch_unique_texts_list,
                                                gt_domains,
                                                gt_nuisance_domains,
                                                dosl_text_anchors,
                                                protection_teacher,
                                                img_metas)
        losses.update(bbox_results['loss_bbox'])
        if self._last_domain_positive_counts is not None:
            reference = next(iter(losses.values()))
            for group, count in enumerate(self._last_domain_positive_counts):
                losses[f'roi_pos_group_{group}'] = reference.new_tensor(
                    float(count))

        return losses
    
    def _bbox_forward_train(self, x, sampling_results, gt_bboxes, gt_labels,
                            batch_unique_texts_list,
                            gt_domains, gt_nuisance_domains,
                            dosl_text_anchors, protection_teacher,
                            img_metas):
        """Run forward function and calculate loss for box head in training."""
        rois = bbox2roi([res.bboxes for res in sampling_results])
        # Labels are attached only to matched positive RoIs.  The object-style
        # normalizer itself never receives these labels; they are consumed by
        # a training-only cross-fine-class commonality loss.
        roi_domain_labels = []
        for img_id, res in enumerate(sampling_results):
            domains = res.bboxes.new_full((res.bboxes.size(0),), -1,
                                           dtype=torch.long)
            if gt_domains is not None and img_id < len(gt_domains):
                gt_domain = torch.as_tensor(gt_domains[img_id],
                                            device=domains.device,
                                            dtype=torch.long).view(-1)
                assigned = torch.as_tensor(res.pos_assigned_gt_inds,
                                           device=domains.device,
                                           dtype=torch.long).view(-1)
                npos = min(int(res.pos_bboxes.size(0)), int(assigned.numel()))
                if npos > 0 and gt_domain.numel() > 0:
                    domains[:npos] = gt_domain[assigned[:npos].clamp(
                        min=0, max=gt_domain.numel() - 1)]
            roi_domain_labels.append(domains)
        roi_domain_labels = torch.cat(roi_domain_labels, dim=0)
        bbox_results = self._bbox_forward(
            x, rois, batch_unique_texts_list, dosl_text_anchors,
            roi_domain_labels=roi_domain_labels)
        teacher_cls_score_list = None
        teacher_logit_scale = None
        teacher_dosl_embedding_list = None
        if protection_teacher is not None:
            with torch.no_grad():
                teacher_features = protection_teacher['features']
                teacher_extractor = protection_teacher['bbox_roi_extractor']
                teacher_head = protection_teacher['bbox_head']
                # The frozen teacher is evaluated inside the student's AMP
                # context, but its copied RoI extractor may not carry the
                # runner's fp16 flag.  RoIAlign requires feature maps and RoIs
                # to use the same scalar type.
                teacher_rois = rois.to(dtype=teacher_features[0].dtype)
                teacher_bbox_feats = teacher_extractor(
                    teacher_features[:teacher_extractor.num_inputs],
                    teacher_rois)
                teacher_forward = teacher_head(
                    teacher_bbox_feats, batch_unique_texts_list, teacher_rois,
                    dosl_text_anchors, roi_domain_labels=roi_domain_labels)
                teacher_cls_score_list = teacher_forward[0]
                # The frozen teacher is used by the teacher-pair IntraOrth mode
                # solely to choose the cross-group mutual-nearest graph.  It
                # is detached here: the student remains the only network
                # optimized by the detector and IntraOrth objectives.
                teacher_dosl_embedding_list = teacher_forward[2]
                teacher_logit_scale = teacher_head.logit_scale.exp().detach()


        bbox_targets = self.bbox_head.get_targets(sampling_results, batch_unique_texts_list, self.train_cfg)
        loss_bbox = self.bbox_head.loss(
            bbox_results['img_cls_score_list'], bbox_results['bbox_pred'],
            bbox_targets[0], bbox_targets[1], bbox_targets[2],
            bbox_targets[3], bbox_targets[4], pos_iou_list=bbox_targets[5],
            common_cls_score_list=bbox_results.get(
                'img_common_cls_score_list'),
            dmg_mask_cls_score_list=bbox_results.get(
                'dmg_mask_cls_score_list'),
            dmg_mask_domain_labels=bbox_results.get(
                'dmg_mask_domain_labels'),
            vehicle_quality_score_list=bbox_results.get(
                'img_vehicle_quality_score_list'),
            vehicle_objectness_score_list=bbox_results.get(
                'img_vehicle_objectness_score_list'))
        if dosl_text_anchors is not None:
            common_cls_loss = loss_bbox.get('loss_dosl_common_cls', None)
            if self.bbox_head.dosl_use_gt_rois:
                # Exact annotation boxes remove proposal jitter, background
                # ratio and FPN-level ambiguity from the representation on
                # which vehicle commonality is defined.  This is an
                # auxiliary training loss only; proposal-based detection and
                # inference are unchanged.
                gt_rois = bbox2roi(gt_bboxes)
                gt_bbox_feats = self.bbox_roi_extractor(
                    x[:self.bbox_roi_extractor.num_inputs], gt_rois)
                gt_forward = self.bbox_head(
                    gt_bbox_feats, batch_unique_texts_list, gt_rois,
                    dosl_text_anchors)
                if self.bbox_head.use_visual_three_branch:
                    # Visual CON/IntraOrth is defined over empirical vehicle
                    # groups, hence it must see the corresponding main and
                    # fine projections of the *same exact GT RoI*.  The
                    # regular RCNN detector loss above remains proposal
                    # based; this is an auxiliary statistic only.
                    loss_dosl = self.bbox_head.loss_visual_three_branch_gt(
                        gt_forward[2], gt_forward[12], gt_domains, gt_bboxes,
                        gt_intraorth_embedding_list=gt_forward[3],
                        gt_nuisance_domains=gt_nuisance_domains)
                else:
                    loss_dosl = self.bbox_head.loss_dosl_gt(
                        gt_forward[2], gt_domains, dosl_text_anchors)
            else:
                loss_dosl = self.bbox_head.loss_dosl(
                    bbox_results.get('img_dosl_vis_embedding_list'),
                    bbox_results.get('img_cls_score_list'),
                    bbox_targets[0],
                    bbox_targets[2],
                    gt_domains,
                    dosl_text_anchors,
                    bbox_results.get('img_ood_prob_list'),
                bbox_results.get('img_individual_embedding_list'),
                bbox_targets[5],
                teacher_cls_score_list=teacher_cls_score_list,
                teacher_logit_scale=teacher_logit_scale,
                teacher_dosl_embedding_list=teacher_dosl_embedding_list,
                intraorth_embedding_list=bbox_results.get(
                    'img_intraorth_vis_embedding_list'),
                style_embedding_list=bbox_results.get(
                    'img_style_dosl_embedding_list'),
                roi_feature_map_list=bbox_results.get(
                    'img_roi_feature_map_list'),
                shared_embedding_list=bbox_results.get(
                    'img_shared_embedding_list'),
                vehicle_embedding_list=bbox_results.get(
                    'img_vehicle_embedding_list'),
                fine_embedding_list=bbox_results.get(
                    'img_fine_embedding_list'),
                gt_nuisance_domains=gt_nuisance_domains,
                pos_gt_bboxes_list=[
                    result.pos_gt_bboxes for result in sampling_results])
            loss_bbox.update(loss_dosl)
            if self.bbox_head.dosl_intraorth_mode in (
                    self.bbox_head._LOSO_QUERYPCGRAD_MODE,
                    self.bbox_head._LOSO_QUERY_ACCEPT_MODE):
                loss_bbox.update(
                    self.bbox_head.pareto_query_detection_terms(
                        bbox_results.get('img_cls_score_list'),
                        bbox_results.get('bbox_pred'),
                        bbox_targets[0], bbox_targets[1], bbox_targets[2],
                        bbox_targets[3], bbox_targets[4], gt_domains,
                        dosl_text_anchors))
            if (self.bbox_head.dosl_intraorth_mode ==
                    self.bbox_head._GROUPWISE_CONE_MODE):
                loss_bbox.update(
                    self.bbox_head.groupwise_cone_detection_terms(
                        bbox_results.get('img_cls_score_list'),
                        bbox_results.get('bbox_pred'),
                        bbox_targets[0], bbox_targets[1], bbox_targets[2],
                        bbox_targets[3], bbox_targets[4], gt_domains,
                        dosl_text_anchors))
            # loss_dosl historically emits a zero placeholder under this key;
            # retain the independently supervised fc_dosl classification loss
            # computed above instead of silently overwriting it.
            if common_cls_loss is not None and bbox_results.get(
                    'img_common_cls_score_list') is not None:
                loss_bbox['loss_dosl_common_cls'] = common_cls_loss
        loss_bbox.update(self.bbox_head.loss_object_style_common(
            bbox_results.get('object_style_vectors'), roi_domain_labels))

        # Target-level style statistics can be computed from exact GT RoIs
        # during training.  This avoids proposal jitter and proposal
        # background contamination, while keeping the detector path and
        # inference completely proposal-based.  The GT branch supplies only
        # the existing object-style commonality auxiliary loss.
        if (getattr(self.bbox_head, 'use_gt_object_style_loss', False) and
                gt_domains is not None and any(
                    b is not None and b.numel() > 0 for b in gt_bboxes)):
            gt_rois = bbox2roi(gt_bboxes)
            gt_feats = self.bbox_roi_extractor(
                x[:self.bbox_roi_extractor.num_inputs], gt_rois)
            _, gt_style_vectors = self.bbox_head._object_style_normalize(
                gt_feats, apply=False)
            gt_style_labels = []
            for image_id, boxes in enumerate(gt_bboxes):
                if boxes is None or boxes.numel() == 0:
                    continue
                if image_id < len(gt_domains):
                    labels_i = torch.as_tensor(
                        gt_domains[image_id], device=gt_feats.device,
                        dtype=torch.long).view(-1)
                    gt_style_labels.append(labels_i[:boxes.size(0)])
            if gt_style_labels:
                gt_style_labels = torch.cat(gt_style_labels, dim=0)
                loss_bbox.update(self.bbox_head.loss_object_style_common(
                    gt_style_vectors, gt_style_labels, enabled=True))

        bbox_results.update(loss_bbox=loss_bbox)
        return bbox_results

    def _bbox_forward(self, x, rois, batch_unique_texts_list,
                      dosl_text_anchors=None, roi_domain_labels=None):
        """Box head forward function used in both training and testing."""
        # TODO: a more flexible way to decide which feature maps to use
        bbox_feats = self.bbox_roi_extractor(
            x[:self.bbox_roi_extractor.num_inputs], rois)

        # Build the target-level StyleNorm reference before the forward pass.
        # Only positive RoIs carry a non-negative fine-grained domain id;
        # negatives/background are excluded from the accumulated statistics.
        # The update is detached and affects the next/current auxiliary DoSL
        # view only, while the detector path remains unchanged.
        if (self.training and roi_domain_labels is not None and
                hasattr(self.bbox_head, 'update_object_style_batch_stats')):
            self.bbox_head.update_object_style_batch_stats(
                bbox_feats, roi_domain_labels)

        (img_cls_score_list, bbox_pred, img_dosl_vis_embedding_list,
         img_intraorth_vis_embedding_list,
         img_ood_prob_list, img_individual_embedding_list,
         object_style_vectors, img_style_dosl_embedding_list,
         img_common_cls_score_list, img_shared_embedding_list,
         dmg_mask_cls_score_list, img_vehicle_embedding_list,
         img_fine_embedding_list, img_vehicle_quality_score_list,
         img_vehicle_objectness_score_list) = self.bbox_head(
            bbox_feats, batch_unique_texts_list, rois, dosl_text_anchors,
            roi_domain_labels=roi_domain_labels)

        bbox_results = dict(
            img_cls_score_list=img_cls_score_list, bbox_pred=bbox_pred,
            img_common_cls_score_list=img_common_cls_score_list,
            dmg_mask_cls_score_list=dmg_mask_cls_score_list,
            dmg_mask_domain_labels=[
                roi_domain_labels[rois[:, 0] == img_id]
                for img_id in rois[:, 0].unique().tolist()],
            img_dosl_vis_embedding_list=img_dosl_vis_embedding_list,
            img_intraorth_vis_embedding_list=img_intraorth_vis_embedding_list,
            img_ood_prob_list=img_ood_prob_list,
            img_individual_embedding_list=img_individual_embedding_list,
            img_style_dosl_embedding_list=img_style_dosl_embedding_list,
            object_style_vectors=object_style_vectors,
            img_shared_embedding_list=img_shared_embedding_list,
            img_vehicle_embedding_list=img_vehicle_embedding_list,
            img_fine_embedding_list=img_fine_embedding_list,
            img_vehicle_quality_score_list=img_vehicle_quality_score_list,
            img_vehicle_objectness_score_list=img_vehicle_objectness_score_list,
            # Keep the exact proposal-aligned feature maps grouped in the
            # same image order as the embedding lists.  The counterfactual
            # IntraOrth uses these only during training to synthesize an object
            # style intervention; the ordinary detector forward path and
            # test-time representation remain untouched.
            img_roi_feature_map_list=[
                bbox_feats[rois[:, 0] == img_id]
                for img_id in rois[:, 0].unique().tolist()],
            bbox_feats=bbox_feats)
        return bbox_results

    def simple_test(self,
                    x,
                    proposal_list,
                    text_embeddings,
                    img_metas,
                    rescale=False,
                    dosl_text_anchors=None):
        det_bboxes, det_labels = self.simple_test_bboxes(
            x, img_metas, proposal_list, text_embeddings, self.test_cfg,
            rescale=rescale, dosl_text_anchors=dosl_text_anchors)

        bbox_results = [
            bbox2result(det_bboxes[i], det_labels[i],
                        len(text_embeddings))
            for i in range(len(det_bboxes))
        ]

        return bbox_results
    
    def simple_test_bboxes(self,
                           x,
                           img_metas,
                           proposals,
                           text_embeddings,
                           rcnn_test_cfg,
                           rescale=False,
                           dosl_text_anchors=None):
        rois = bbox2roi(proposals)

        if rois.shape[0] == 0:
            batch_size = len(proposals)
            det_bbox = rois.new_zeros(0, 5)
            det_label = rois.new_zeros((0, ), dtype=torch.long)
            if rcnn_test_cfg is None:
                det_bbox = det_bbox[:, :4]
                det_label = rois.new_zeros(
                    (0, self.bbox_head.fc_cls.out_features))
            # There is no proposal in the whole batch
            return [det_bbox] * batch_size, [det_label] * batch_size

        bbox_results = self._bbox_forward_test(
            x, rois, text_embeddings, dosl_text_anchors)
        img_shapes = tuple(meta['img_shape'] for meta in img_metas)
        scale_factors = tuple(meta['scale_factor'] for meta in img_metas)

        # split batch bbox prediction back to each image
        cls_score = bbox_results['cls_score']
        bbox_pred = bbox_results['bbox_pred']
        num_proposals_per_img = tuple(len(p) for p in proposals)
        rois = rois.split(num_proposals_per_img, 0)
        cls_score = cls_score.split(num_proposals_per_img, 0)

        # some detector with_reg is False, bbox_pred will be None
        if bbox_pred is not None:
            # TODO move this to a sabl_roi_head
            # the bbox prediction of some detectors like SABL is not Tensor
            if isinstance(bbox_pred, torch.Tensor):
                bbox_pred = bbox_pred.split(num_proposals_per_img, 0)
            else:
                bbox_pred = self.bbox_head.bbox_pred_split(
                    bbox_pred, num_proposals_per_img)
        else:
            bbox_pred = (None, ) * len(proposals)

        # apply bbox post-processing to each image individually
        det_bboxes = []
        det_labels = []
        for i in range(len(proposals)):
            if rois[i].shape[0] == 0:
                # There is no proposal in the single image
                det_bbox = rois[i].new_zeros(0, 5)
                det_label = rois[i].new_zeros((0, ), dtype=torch.long)
                if rcnn_test_cfg is None:
                    det_bbox = det_bbox[:, :4]
                    det_label = rois[i].new_zeros(
                        (0, self.bbox_head.fc_cls.out_features))

            else:
                det_bbox, det_label = self.bbox_head.get_bboxes(
                    rois[i],
                    cls_score[i],
                    bbox_pred[i],
                    img_shapes[i],
                    scale_factors[i],
                    rescale=rescale,
                    cfg=rcnn_test_cfg)
            det_bboxes.append(det_bbox)
            det_labels.append(det_label)
        return det_bboxes, det_labels
    
    def _bbox_forward_test(self, x, rois, text_embeddings,
                           dosl_text_anchors=None):
        """Box head forward function used in both training and testing."""
        # TODO: a more flexible way to decide which feature maps to use
        bbox_feats = self.bbox_roi_extractor(
            x[:self.bbox_roi_extractor.num_inputs], rois)

        cls_score, bbox_pred = self.bbox_head.forward_test(
            bbox_feats, text_embeddings, rois, dosl_text_anchors)

        bbox_results = dict(
            cls_score=cls_score, bbox_pred=bbox_pred, bbox_feats=bbox_feats)
        return bbox_results

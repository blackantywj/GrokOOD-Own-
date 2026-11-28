"""Final-box validity supervision; semantic CON/IntraOrth remain untouched."""
import torch
from torch import nn
from torch.nn import functional as F
from mmcv.runner import force_fp32
from mmdet.core import bbox_overlaps
from mmdet.models.builder import HEADS
from .prototype_even_readout_head import PrototypeEvenReadoutBBoxHead
from .slip_rs_roi_head import SLIP_RS_RoIHead


@torch.no_grad()
def threshold_validity(decoded, assigned_gt):
    """Detached assigned-positive AP-threshold target, in FP32 coordinates."""
    if decoded.shape != assigned_gt.shape or decoded.shape[-1] != 4:
        raise ValueError('Decoded and assigned boxes must have the same Nx4 shape')
    if not torch.isfinite(decoded).all() or not torch.isfinite(assigned_gt).all():
        raise ValueError('Nonfinite boxes cannot define quality targets')
    iou = bbox_overlaps(decoded.float(), assigned_gt.float(), is_aligned=True)
    thresholds = torch.arange(50, 100, 5, device=iou.device).float() / 100
    return (iou[:, None] >= thresholds).float().mean(-1), iou


def add_quality_residual(scores, hidden, weight, bias):
    """Only the final foreground logit changes; new path cannot train hidden."""
    with torch.autocast(device_type=scores.device.type, enabled=False):
        delta = F.linear(hidden.detach().float(), weight.float(), bias.float())
        return torch.cat((scores.float()[:, :1] + delta, scores.float()[:, 1:]), 1)


def validity_classification(loss_fn, scores, labels, weights, targets,
                            reduction_override=None):
    """Preserve legacy positive-only vehicle / two-logit negative BCE."""
    avg_factor = max(float((weights > 0).sum()), 1.)
    pos = labels == 0
    neg = ~pos
    pos_loss = loss_fn(scores[pos, :1], targets[pos, None], weights[pos, None],
                        avg_factor=avg_factor, reduction_override=reduction_override)
    negative_targets = F.one_hot(labels[neg], num_classes=2).to(scores.dtype)
    neg_loss = loss_fn(scores[neg], negative_targets, weights[neg, None],
                        avg_factor=avg_factor, reduction_override=reduction_override)
    return pos_loss + neg_loss


@HEADS.register_module()
class PrototypeDetectionQualityBBoxHead(PrototypeEvenReadoutBBoxHead):
    def __init__(self, *args, **kwargs):
        validity_replace_cls = bool(kwargs.pop('validity_replace_cls', True))
        validity_detach_scores = bool(kwargs.pop('validity_detach_scores', False))
        if validity_detach_scores and validity_replace_cls:
            raise ValueError('Isolated quality requires retaining the main classification loss')
        super().__init__(*args, **kwargs)
        if (not self.dosl_legacy_cls_loss or self.use_iou_aware_vehicle_cls or
                self.fc_vehicle_quality is not None or self.vehicle_focal_cls or
                self.vehicle_hard_negative_cls or self.dosl_use_gt_rois):
            raise ValueError('Requires the unchanged best28 legacy detection protocol')
        # Parameters rather than Linear initialization: consumes no RNG draws.
        self.validity_weight = nn.Parameter(torch.zeros(1, self.fc_reg.in_features))
        self.validity_bias = nn.Parameter(torch.zeros(1))
        self.validity_replace_cls = validity_replace_cls
        self.validity_detach_scores = validity_detach_scores
        self._validity_hidden = None
        self._validity_context = None
        self.fc_reg.register_forward_pre_hook(self._capture_regression_input)

    def _capture_regression_input(self, module, inputs):
        self._validity_hidden = inputs[0].detach()

    @force_fp32(apply_to=('cls_score_list', 'bbox_pred'))
    def loss(self, cls_score_list, bbox_pred, labels, label_weights_list,
             pos_assigned_gt_inds_list, bbox_targets, bbox_weights,
             reduction_override=None, **kwargs):
        # Super sees ORIGINAL semantic scores: all non-classification terms,
        # including bbox and inherited auxiliary paths, are unchanged.
        result = super().loss(cls_score_list, bbox_pred, labels, label_weights_list,
            pos_assigned_gt_inds_list, bbox_targets, bbox_weights,
            reduction_override=reduction_override, **kwargs)
        if self._validity_context is None or self._validity_hidden is None:
            raise RuntimeError('Quality loss requires training-only sampled-GT context')
        sampling_results, img_metas = self._validity_context
        counts = [len(v) for v in labels]
        assert len(sampling_results) == len(counts) == len(cls_score_list)
        assert sum(counts) == len(bbox_pred) == len(self._validity_hidden)
        predictions = bbox_pred.detach().float().reshape(-1, 4).split(counts)
        hidden = self._validity_hidden.split(counts)
        losses, targets, ious, corrections = [], [], [], []
        for i, (raw_scores, res, meta, pred, h) in enumerate(zip(
                cls_score_list, sampling_results, img_metas, predictions, hidden)):
            lab = torch.as_tensor(labels[i], device=pred.device, dtype=torch.long)
            weight = torch.as_tensor(label_weights_list[i], device=pred.device,
                                     dtype=torch.float32)
            npos = len(res.pos_bboxes)
            assert len(res.bboxes) == len(lab) and raw_scores.shape == (len(lab), 2)
            assert bool((lab[:npos] == 0).all()) and bool((lab[npos:] == 1).all())
            assert torch.equal(torch.as_tensor(pos_assigned_gt_inds_list[i],
                device=pred.device), res.pos_assigned_gt_inds)
            with torch.no_grad(), torch.autocast(device_type=pred.device.type, enabled=False):
                decoded = self.bbox_coder.decode(res.pos_bboxes.float(),
                    pred[:npos], max_shape=meta['img_shape'])
                q, iou = threshold_validity(decoded, res.pos_gt_bboxes)
                target = pred.new_zeros(len(lab))
                target[:npos] = q
            quality_scores = raw_scores.detach() if self.validity_detach_scores else raw_scores
            corrected = add_quality_residual(quality_scores, h,
                self.validity_weight, self.validity_bias)
            losses.append(validity_classification(self.loss_cls, corrected, lab,
                weight, target, reduction_override))
            targets.append(q)
            ious.append(iou)
            corrections.append((corrected[:, 0] - raw_scores[:, 0]).detach())
        quality_loss = torch.stack(losses).mean()
        if self.validity_replace_cls:
            # Retain the direct replacement as an explicit ablation.  It is
            # not the recommended fair comparison because it changes the
            # semantic vehicle target seen by the main detector.
            result['loss_cls'] = quality_loss
        else:
            # Keep the hard vehicle/background BCE. Only the explicit
            # detach-scores mode isolates this auxiliary term from the detector.
            result['loss_validity_quality'] = quality_loss
        all_q, all_iou = torch.cat(targets), torch.cat(ious)
        zero = bbox_pred.detach().new_zeros(())
        result.update(validity_positive_count=zero + all_q.numel(),
            validity_target_mean=all_q.mean() if all_q.numel() else zero,
            validity_decoded_iou=all_iou.mean() if all_iou.numel() else zero,
            validity_zero_positive_fraction=(all_q == 0).float().mean() if all_q.numel() else zero,
            validity_residual_abs=torch.cat(corrections).abs().mean(),
            validity_weight_norm=self.validity_weight.detach().norm())
        self._validity_hidden = None
        return result

    def forward_test(self, x, cls_text_embedding, rois, dosl_text_anchors=None):
        try:
            scores, boxes = super().forward_test(x, cls_text_embedding, rois, dosl_text_anchors)
            return add_quality_residual(scores, self._validity_hidden,
                self.validity_weight, self.validity_bias), boxes
        finally:
            self._validity_hidden = None


@HEADS.register_module()
class PrototypeDetectionQualityRoIHead(SLIP_RS_RoIHead):
    def _bbox_forward_train(self, x, sampling_results, gt_bboxes, gt_labels,
                            batch_unique_texts_list, gt_domains, gt_nuisance_domains,
                            dosl_text_anchors, protection_teacher, img_metas):
        head = self.bbox_head
        if not isinstance(head, PrototypeDetectionQualityBBoxHead):
            raise TypeError('Quality RoI adapter requires the matching bbox head')
        head._validity_context = (sampling_results, img_metas)
        try:
            return super()._bbox_forward_train(x, sampling_results, gt_bboxes,
                gt_labels, batch_unique_texts_list, gt_domains, gt_nuisance_domains,
                dosl_text_anchors, protection_teacher, img_metas)
        finally:
            head._validity_context = None
            head._validity_hidden = None

"""Three-parameter additive prototype-mixture readout; factual CON/IntraOrth intact."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from mmcv.runner import force_fp32
from mmdet.models.builder import HEADS
from .prototype_even_readout_head import PrototypeEvenReadoutBBoxHead
from .slip_rs_roi_head import SLIP_RS_RoIHead


def balanced_log_partition(logits, groups):
    labels = groups.unique(sorted=True)
    if not len(labels):
        raise ValueError('No mixture prototype after exclusion')
    logs, means = [], []
    for group in labels:
        a = logits[:, groups == group]
        logs.append(torch.logsumexp(a, 1) - a.new_tensor(a.shape[1]).log())
        means.append(a.mean(1))
    return (torch.logsumexp(torch.stack(logs, 1), 1) - logits.new_tensor(len(labels)).log(),
            torch.stack(means, 1).mean(1))


@torch.no_grad()
def private_mixture_features(private, basis, fg, fg_ids, fg_groups, bg, bg_ids, concentration, image_id=None):
    with torch.autocast(device_type=private.device.type, enabled=False):
        p = private.detach().float(); u = basis.float()
        r = F.normalize(p - (p @ u) @ u.T, dim=1, eps=1e-12)
        fk = torch.ones_like(fg_ids, dtype=torch.bool) if image_id is None else fg_ids != image_id
        bk = torch.ones_like(bg_ids, dtype=torch.bool) if image_id is None else bg_ids != image_id
        if not fk.any() or not bk.any():
            raise ValueError('Empty prototype side after own-image exclusion')
        lp, mp = balanced_log_partition(concentration.float() * (r @ fg[fk].float().T), fg_groups[fk])
        ln, mn = balanced_log_partition(concentration.float() * (r @ bg[bk].float().T), torch.zeros_like(bg_ids[bk]))
        result = torch.stack((mp - mn, (lp - mp) - (ln - mn)), 1)
        if not torch.isfinite(result).all():
            raise ValueError('Nonfinite mixture features')
        return result


def corrected_scores(scores, evidence, weight, bias):
    with torch.autocast(device_type=scores.device.type, enabled=False):
        delta = F.linear(evidence.detach().float(), weight.float(), bias.float())
        return torch.cat((scores.float()[:, :1] + delta, scores.float()[:, 1:]), 1)


def legacy_vehicle_loss(loss_fn, scores, labels, weights, reduction_override=None):
    avg = max(float((weights > 0).sum()), 1.)
    pos, neg = labels == 0, labels != 0
    a = loss_fn(scores[pos, :1], torch.ones_like(scores[pos, :1]), weights[pos, None],
                avg_factor=avg, reduction_override=reduction_override)
    b = loss_fn(scores[neg], F.one_hot(labels[neg], 2).to(scores.dtype), weights[neg, None],
                avg_factor=avg, reduction_override=reduction_override)
    return a + b


@HEADS.register_module()
class PrototypeMixtureReadoutBBoxHead(PrototypeEvenReadoutBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (not self.dosl_legacy_cls_loss or self.use_iou_aware_vehicle_cls or
                self.vehicle_focal_cls or self.vehicle_hard_negative_cls or self.dosl_use_gt_rois):
            raise ValueError('Requires unchanged reference legacy classification')
        self.mixture_weight = nn.Parameter(torch.zeros(1, 2))
        self.mixture_bias = nn.Parameter(torch.zeros(1))
        for name in ('mixture_fg', 'mixture_bg'):
            self.register_buffer(name, torch.zeros(0, self.fc_cls.out_features))
        for name in ('mixture_fg_ids', 'mixture_fg_groups', 'mixture_bg_ids'):
            self.register_buffer(name, torch.zeros(0, dtype=torch.long))
        self.register_buffer('mixture_revision', torch.zeros((), dtype=torch.long))
        self._mixture_private = None
        self._mixture_ids = None
        self._mixture_bypass = False
        self._mixture_image_lookup = {}
        self.fc_cls.register_forward_hook(self._capture_private)

    @torch.no_grad()
    def _capture_private(self, module, inputs, output):
        self._mixture_private = F.linear(inputs[0].detach(), module.weight.detach(),
            None if module.bias is None else module.bias.detach()).detach()

    def _evidence(self, private, image_id=None):
        if not int(self.mixture_revision):
            raise RuntimeError('Prototype bank has not been installed')
        return private_mixture_features(private, self.dual_basis,
            self.mixture_fg, self.mixture_fg_ids, self.mixture_fg_groups,
            self.mixture_bg, self.mixture_bg_ids, self.logit_scale.detach().exp(), image_id)

    @force_fp32(apply_to=('cls_score_list', 'bbox_pred'))
    def loss(self, cls_score_list, bbox_pred, labels, label_weights_list,
             pos_assigned_gt_inds_list, bbox_targets, bbox_weights,
             reduction_override=None, **kwargs):
        # All auxiliary terms receive factual scores/embeddings exactly as before.
        result = super().loss(cls_score_list, bbox_pred, labels, label_weights_list,
            pos_assigned_gt_inds_list, bbox_targets, bbox_weights,
            reduction_override=reduction_override, **kwargs)
        if self._mixture_private is None or self._mixture_ids is None:
            raise RuntimeError('Missing training private features or image identity')
        counts = [len(v) for v in labels]
        assert sum(counts) == len(self._mixture_private)
        losses, corrections, observed = [], [], []
        for scores, private, lab, weights, image_id in zip(cls_score_list,
                self._mixture_private.split(counts), labels, label_weights_list, self._mixture_ids):
            evidence = self._evidence(private, image_id)
            corrected = corrected_scores(scores, evidence, self.mixture_weight, self.mixture_bias)
            lab = torch.as_tensor(lab, device=scores.device, dtype=torch.long)
            weights = torch.as_tensor(weights, device=scores.device, dtype=torch.float32)
            losses.append(legacy_vehicle_loss(self.loss_cls, corrected, lab, weights, reduction_override))
            corrections.append((corrected[:, 0] - scores[:, 0]).detach())
            observed.append(evidence)
        result['loss_cls'] = torch.stack(losses).mean()
        e = torch.cat(observed)
        result.update(mixture_residual_abs=torch.cat(corrections).abs().mean(),
            mixture_mean_abs=e[:, 0].abs().mean(), mixture_jensen_abs=e[:, 1].abs().mean(),
            mixture_weight_norm=self.mixture_weight.detach().norm(),
            mixture_fg_count=e.new_tensor(len(self.mixture_fg)),
            mixture_bg_count=e.new_tensor(len(self.mixture_bg)),
            mixture_revision=self.mixture_revision.detach().float())
        self._mixture_private = None
        return result

    def forward_test(self, x, cls_text_embedding, rois, dosl_text_anchors=None):
        try:
            scores, boxes = super().forward_test(x, cls_text_embedding, rois, dosl_text_anchors)
            if self._mixture_bypass:
                return scores, boxes
            return corrected_scores(scores, self._evidence(self._mixture_private),
                                    self.mixture_weight, self.mixture_bias), boxes
        finally:
            self._mixture_private = None


@HEADS.register_module()
class PrototypeMixtureReadoutRoIHead(SLIP_RS_RoIHead):
    def _bbox_forward_train(self, x, sampling_results, gt_bboxes, gt_labels,
                            batch_unique_texts_list, gt_domains, gt_nuisance_domains,
                            dosl_text_anchors, protection_teacher, img_metas):
        head = self.bbox_head
        head._mixture_ids = [head._mixture_image_lookup[str(Path(m['filename']).resolve())] for m in img_metas]
        try:
            return super()._bbox_forward_train(x, sampling_results, gt_bboxes, gt_labels,
                batch_unique_texts_list, gt_domains, gt_nuisance_domains,
                dosl_text_anchors, protection_teacher, img_metas)
        finally:
            head._mixture_ids = head._mixture_private = None

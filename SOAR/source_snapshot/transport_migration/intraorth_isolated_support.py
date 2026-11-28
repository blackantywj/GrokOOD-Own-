"""Preserve reference IntraOrth; add separately weighted, fresh historical support."""
import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from mmcv import Config
from mmcv.runner import HOOKS
from mmdet.models.builder import HEADS
from mmdet.models.SLIP_RS.slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead
from transport_migration.full_train_axes import (
    FullTrainingPairedAxisHook, digest, atomic_json, NAMES)


class FreshClassQueue(nn.Module):
    def __init__(self, groups, dim, capacity=64, quota=4, support_groups=2,
                 max_age=256):
        super().__init__()
        self.capacity, self.quota = int(capacity), int(quota)
        self.support_groups, self.max_age = int(support_groups), int(max_age)
        self.register_buffer('features', torch.zeros(groups, capacity, dim), persistent=False)
        self.register_buffer('steps', torch.full((groups, capacity), -1, dtype=torch.long), persistent=False)
        self.register_buffer('cursor', torch.zeros(groups, dtype=torch.long), persistent=False)
        self.register_buffer('rotation', torch.zeros((), dtype=torch.long), persistent=False)
        for name in ('current_votes', 'target_votes', 'paired_source_votes'):
            self.register_buffer(name, torch.zeros(groups, dtype=torch.long), persistent=False)

    @torch.no_grad()
    def clear(self):
        self.features.zero_()
        self.steps.fill_(-1)
        self.cursor.zero_()
        self.rotation.zero_()

    @torch.no_grad()
    def read(self, current_groups, step):
        age = int(step) - self.steps
        fresh = (self.steps >= 0) & (age > 0) & (age <= self.max_age)
        excluded = set(current_groups.tolist())
        available = [k for k in range(len(self.steps))
                     if k not in excluded and bool(fresh[k].any())]
        if not available:
            return (self.features.new_empty((0, self.features.shape[-1])),
                    self.steps.new_empty((0,)), self.steps.new_empty((0,)))
        start = int(self.rotation.item()) % len(available)
        chosen = [available[(start + i) % len(available)]
                  for i in range(min(self.support_groups, len(available)))]
        self.rotation.add_(len(chosen))
        values, labels, ages = [], [], []
        for k in chosen:
            idx = torch.nonzero(fresh[k], as_tuple=False).flatten()
            idx = idx[torch.argsort(self.steps[k, idx], descending=True, stable=True)[:self.quota]]
            values.append(self.features[k, idx].detach().float().clone())
            labels.append(torch.full_like(idx, k))
            ages.append(age[k, idx])
            self.target_votes[k].add_(len(idx))
        return torch.cat(values), torch.cat(labels), torch.cat(ages)

    @torch.no_grad()
    def push(self, features, groups, step):
        for k in groups.unique(sorted=True).tolist():
            incoming = F.normalize(features[groups == k].detach().float(), dim=-1)
            self.current_votes[k].add_(len(incoming))
            for value in incoming:
                slot = int(self.cursor[k].item())
                self.features[k, slot].copy_(value)
                self.steps[k, slot] = int(step)
                self.cursor[k] = (slot + 1) % self.capacity

    def diagnostics(self, step):
        age = int(step) - self.steps
        valid = (self.steps >= 0) & (age <= self.max_age)
        return dict(fresh_count=valid.sum(1).cpu().tolist(),
                    current_votes=self.current_votes.cpu().tolist(),
                    target_votes=self.target_votes.cpu().tolist(),
                    paired_source_votes=self.paired_source_votes.cpu().tolist())


def mutual_history(current, current_groups, historical, historical_groups):
    """Separate graph; never removes an edge from the reference current graph."""
    if len(current) == 0 or len(historical) == 0:
        empty = current_groups.new_empty((0,))
        return empty, empty
    allowed = current_groups[:, None] != historical_groups[None, :]
    score = (current.detach() @ historical.detach().T).masked_fill(~allowed, -float('inf'))
    targets = score.argmax(1)
    sources = score.argmax(0)
    index = torch.arange(len(current), device=current.device)
    keep = allowed.any(1) & allowed.any(0)[targets] & (sources[targets] == index)
    return index[keep], targets[keep]


@HEADS.register_module()
class IsolatedSupportBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, *args, support_reference_scale, support_weight=0.01,
                 support_start=500, support_ramp=500, support_max_age=256,
                 support_capacity=64, support_quota=4, support_groups=2, **kwargs):
        super().__init__(*args, **kwargs)
        assert self.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert not self.dosl_intraorth_use_class_prototypes
        assert self.dosl_on_cls_embedding and not self.dosl_detach_input
        self.support_reference_scale = float(support_reference_scale)
        assert self.support_reference_scale >= 1e-3
        self.support_weight = float(support_weight)
        self.support_start, self.support_ramp = int(support_start), int(support_ramp)
        self.support_step = 0
        groups = len(self.dosl_group_prompts or self.dosl_domain_prompts)
        self.fresh_support = FreshClassQueue(groups, self.fc_cls.out_features,
            support_capacity, support_quota, support_groups, support_max_age)
        self.lock_support_scale()

    @torch.no_grad()
    def lock_support_scale(self):
        self.intraorth_support_margin_scale.fill_(self.support_reference_scale)
        self.intraorth_support_margin_scale_updates.fill_(self.dosl_margin_scale_calibration_batches)
        self.intraorth_support_margin_scale_ready.fill_(True)

    def _support_objects(self, embeddings, scores, labels, assigned, domains, quality, anchors):
        values, groups, qualities, logits = [], [], [], []
        if domains is None or quality is None:
            return None
        mapping = anchors.get('domain_group_map')
        for image_id, (emb, score, lab) in enumerate(zip(embeddings, scores, labels)):
            pos = torch.nonzero(lab != score.shape[-1] - 1, as_tuple=False).flatten()
            if not len(pos):
                continue
            ids = torch.as_tensor(assigned[image_id], device=emb.device).long()[:len(pos)]
            dom = torch.as_tensor(domains[image_id], device=emb.device).long()
            q = torch.as_tensor(quality[image_id], device=emb.device).float()[:len(pos)]
            assert len(ids) == len(pos) == len(q)
            for instance in ids.unique(sorted=True).tolist():
                if instance < 0 or instance >= len(dom) or dom[instance] < 0:
                    continue
                group = int(dom[instance].item())
                if mapping is not None:
                    if group >= len(mapping):
                        continue
                    group = int(mapping[group])
                if group < 0 or group >= len(self.fresh_support.steps):
                    continue
                members = torch.nonzero(ids == instance, as_tuple=False).flatten()
                best = members[q[members].argmax()]
                values.append(emb[pos[best]].float())
                logits.append(score[pos[best]].float())
                groups.append(group)
                qualities.append(q[best])
        if not values:
            return None
        z = F.normalize(torch.stack(values), dim=-1, eps=1e-6)
        group = torch.tensor(groups, device=z.device, dtype=torch.long)
        q, score = torch.stack(qualities), torch.stack(logits)
        chosen = []
        for k in group.unique(sorted=True).tolist():
            idx = torch.nonzero(group == k, as_tuple=False).flatten()
            chosen.append(idx[torch.argsort(q[idx], descending=True, stable=True)[:self.fresh_support.quota]])
        chosen = torch.cat(chosen)
        return z[chosen], group[chosen], score[chosen]

    def loss_dosl(self, dosl_vis_embedding_list, cls_score_list, labels,
                  pos_assigned_gt_inds_list, gt_domains, dosl_text_anchors,
                  ood_prob_list=None, individual_embedding_list=None,
                  pos_iou_list=None, **kwargs):
        # Reference pairing, reduction, gradients and loss key stay untouched.
        result = super().loss_dosl(dosl_vis_embedding_list, cls_score_list, labels,
            pos_assigned_gt_inds_list, gt_domains, dosl_text_anchors,
            ood_prob_list, individual_embedding_list, pos_iou_list, **kwargs)
        if not self.use_dosl or dosl_vis_embedding_list is None:
            return result
        zero = sum(x.float().sum() for x in dosl_vis_embedding_list) * 0.0
        raw = zero
        for key in ('support_pairs', 'support_current_objects', 'support_history_objects',
                    'support_history_groups', 'support_age_mean', 'support_age_max',
                    'support_margin_gap', 'support_similarity', 'support_task_grad_cos'):
            result[key] = zero.detach()
        step = self.support_step
        ramp = min(max((step - self.support_start) / max(self.support_ramp, 1), 0.0), 1.0)
        result['support_weight'] = zero.detach().new_tensor(self.support_weight * ramp)
        if step > self.support_start and self.support_weight > 0:
            objects = self._support_objects(dosl_vis_embedding_list, cls_score_list,
                labels, pos_assigned_gt_inds_list, gt_domains, pos_iou_list, dosl_text_anchors)
            if objects is not None:
                z, groups, logits = objects
                history, history_groups, ages = self.fresh_support.read(groups.unique(), step)
                left, right = mutual_history(z, groups, history, history_groups)
                result['support_current_objects'] = zero.detach().new_tensor(len(z))
                result['support_history_objects'] = zero.detach().new_tensor(len(history))
                result['support_history_groups'] = zero.detach().new_tensor(len(history_groups.unique()))
                result['support_pairs'] = zero.detach().new_tensor(len(left))
                if len(ages):
                    result['support_age_mean'] = ages.float().mean().detach()
                    result['support_age_max'] = ages.max().float().detach()
                if len(left):
                    axis = F.normalize(self.frozen_visual_task_axis.float(), dim=0, eps=1e-6)
                    gap = (z[left] - history[right]) @ axis
                    edge = (gap / self.intraorth_support_margin_scale.detach().float()).square()
                    # One vote per actual unordered class pair, independently of base IntraOrth.
                    codes = torch.minimum(groups[left], history_groups[right]) * len(self.fresh_support.steps) + torch.maximum(groups[left], history_groups[right])
                    pair_ids = codes.unique(sorted=True)
                    raw = torch.stack([edge[codes == k].mean() for k in pair_ids]).mean()
                    result['support_margin_gap'] = gap.abs().mean().detach()
                    result['support_similarity'] = (z[left] * history[right]).sum(-1).mean().detach()
                    with torch.no_grad():
                        self.fresh_support.paired_source_votes.add_(torch.bincount(groups[left], minlength=len(self.fresh_support.steps)))
                        text = F.normalize(torch.stack([dosl_text_anchors['generic'], dosl_text_anchors['background']]).float(), dim=-1)
                        target = torch.zeros_like(logits[left]); target[:, 0] = 1.0
                        det_grad = (logits[left].sigmoid() - target) @ text
                        det_grad -= (det_grad * z[left]).sum(-1, keepdim=True) * z[left]
                        aux_grad = gap[:, None] * axis
                        aux_grad -= (aux_grad * z[left]).sum(-1, keepdim=True) * z[left]
                        result['support_task_grad_cos'] = F.cosine_similarity(aux_grad, det_grad, dim=-1, eps=1e-8).mean()
                self.fresh_support.push(z, groups, step)
        result['support_raw'] = raw.detach()
        result['loss_intraorth_history_support'] = raw * self.support_weight * ramp * self._dosl_scale()
        return result


@HOOKS.register_module()
class IsolatedSupportAxisHook(FullTrainingPairedAxisHook):
    def before_run(self, runner):
        self.audit = json.loads((self.cache / 'complete.json').read_text())
        self.cfg = Config.fromfile(self.config)
        self.positive_images = list(self.audit['positive_images'])
        self.domain_filter_by_image = self.domain_filter_categories_by_image = None
        assert self.domain_filter_annotation is None
        assert digest(self.cfg.data.train.ann_file) == self.audit['annotation_sha256']
        assert digest(self.cfg.load_from) == self.audit['checkpoint_sha256']
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        for name, roi in zip(NAMES, model.branches):
            head = roi.bbox_head
            assert isinstance(head, IsolatedSupportBBoxHead)
            payload = torch.load(self.cache / (name + '_axis.pth'), map_location='cpu', weights_only=False)
            for key, field in [('axis', 'frozen_visual_task_axis'), ('pos_proto', 'frozen_visual_pos_proto'), ('neg_proto', 'frozen_visual_neg_proto')]:
                torch.testing.assert_close(getattr(head, field).float().cpu(), payload[key], atol=1e-6, rtol=1e-5)
            head.lock_support_scale()
            head.fresh_support.clear()
            runner.logger.info('ISOLATED_SUPPORT_INIT %s scale=%.10f history_weight=%.4f max_age=%d', name, head.support_reference_scale, head.support_weight, head.fresh_support.max_age)

    def before_train_iter(self, runner):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        for roi in model.branches:
            roi.bbox_head.support_step = runner.iter + 1

    def after_train_iter(self, runner):
        super().after_train_iter(runner)
        step = runner.iter + 1
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        if step == self.refresh_iter:
            for roi in model.branches:
                roi.bbox_head.fresh_support.clear()
            runner.logger.info('ISOLATED_SUPPORT_QUEUE_RESET iter=%d', step)
        if step % 1000 == 0:
            atomic_json(Path(runner.work_dir) / 'support_diagnostics.json', dict(iter=step,
                branches={name:roi.bbox_head.fresh_support.diagnostics(step) for name,roi in zip(NAMES,model.branches)}))


@HOOKS.register_module()
class IsolatedSupportSmokeHook(IsolatedSupportAxisHook):
    """Short integration test only; deliberately does not require axis refresh."""
    def after_run(self, runner):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        diagnostics = {name:roi.bbox_head.fresh_support.diagnostics(runner.iter)
                       for name,roi in zip(NAMES,model.branches)}
        assert any(sum(d['paired_source_votes']) > 0 for d in diagnostics.values()), diagnostics
        atomic_json(Path(runner.work_dir) / 'smoke_passed.json', diagnostics)

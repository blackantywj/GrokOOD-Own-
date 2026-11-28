"""Single IntraOrth objective with fine-class EMA references and exposure weighting."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from mmcv import Config
from mmcv.runner import HOOKS
from mmdet.models.builder import HEADS
from mmdet.models.SLIP_RS.slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead
from transport_migration.full_train_axes import FullTrainingPairedAxisHook, digest, atomic_json, NAMES


@HEADS.register_module()
class SemanticProtoBalancedBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, *args, proto_reference_scale, proto_image_probability,
                 proto_momentum=0.9, proto_max_age=4096, proto_candidates=2,
                 proto_prior_strength=128., proto_max_weight=20., **kwargs):
        super().__init__(*args, **kwargs)
        assert self.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert not self.dosl_intraorth_use_class_prototypes
        assert self.dosl_on_cls_embedding and not self.dosl_detach_input
        assert self.dosl_lambda_con == 0 and self.dosl_coordinate_down is None
        self.proto_reference_scale = float(proto_reference_scale)
        self.proto_momentum, self.proto_max_age = float(proto_momentum), int(proto_max_age)
        self.proto_candidates = int(proto_candidates)
        self.proto_prior_strength, self.proto_max_weight = float(proto_prior_strength), float(proto_max_weight)
        groups = len(self.dosl_group_prompts or self.dosl_domain_prompts)
        assert len(proto_image_probability) == groups
        assert 0 <= self.proto_momentum < 1 and self.proto_candidates > 0
        prior = torch.tensor(proto_image_probability, dtype=torch.float32)
        assert bool(((prior > 0) & (prior <= 1)).all())
        # Prior is batch-presence probability; online counts measure actual
        # post-RoI-selection eligibility, including availability of a target.
        self.register_buffer('proto_prior', prior)
        self.register_buffer('proto_bank', torch.zeros(groups, self.fc_cls.out_features))
        self.register_buffer('proto_last_step', torch.full((groups,), -1, dtype=torch.long))
        self.register_buffer('proto_updates', torch.zeros(groups, dtype=torch.long))
        self.register_buffer('proto_cursor', torch.zeros(groups, dtype=torch.long))
        self.register_buffer('proto_trials', torch.zeros((), dtype=torch.long))
        self.register_buffer('proto_source_hits', torch.zeros(groups, dtype=torch.long))
        self.register_buffer('proto_target_hits', torch.zeros(groups, dtype=torch.long))
        self.register_buffer('proto_candidate_hits', torch.zeros(groups, dtype=torch.long))
        self.register_buffer('proto_weight_sum', torch.zeros(groups))
        self.proto_step = 0
        self.lock_scale()

    @torch.no_grad()
    def lock_scale(self):
        self.intraorth_support_margin_scale.fill_(self.proto_reference_scale)
        self.intraorth_support_margin_scale_updates.fill_(1)
        self.intraorth_support_margin_scale_ready.fill_(True)

    def objects(self, embeddings, scores, labels, assigned, domains, quality, anchors):
        zs, gs = [], []
        if domains is None or quality is None:
            return None
        mapping = anchors.get('domain_group_map', self.dosl_domain_group_map)
        for emb, score, lab, ids, dom, q in zip(embeddings, scores, labels, assigned, domains, quality):
            pos = torch.nonzero(lab != score.shape[-1] - 1, as_tuple=False).flatten()
            ids = torch.as_tensor(ids, device=emb.device).long()[:len(pos)]
            q = torch.as_tensor(q, device=emb.device).float()[:len(pos)]
            dom = torch.as_tensor(dom, device=emb.device).long()
            assert len(pos) == len(ids) == len(q)
            for instance in ids.unique(sorted=True).tolist():
                if instance < 0 or instance >= len(dom):
                    continue
                domain = int(dom[instance])
                if domain < 0 or domain >= len(mapping):
                    continue
                group = int(mapping[domain])
                if group < 0 or group >= len(self.proto_bank):
                    continue
                members = torch.nonzero(ids == instance, as_tuple=False).flatten()
                best = members[q[members].argmax()]
                zs.append(emb[pos[best]].float())
                gs.append(group)
        if not zs:
            return None
        z = F.normalize(torch.stack(zs), dim=-1, eps=1e-6)
        return z, torch.tensor(gs, device=z.device, dtype=torch.long)

    def prototype_loss(self, z, groups):
        zero = z.sum() * 0.
        age = self.proto_step - self.proto_last_step
        fresh = (self.proto_last_step >= 0) & (age > 0) & (age <= self.proto_max_age)
        # Clone before updating the bank so autograd sees immutable targets.
        bank = self.proto_bank.detach().float().clone()
        axis = F.normalize(self.frozen_visual_task_axis.detach().float(), dim=0, eps=1e-6)
        probability = ((self.proto_source_hits.float() + self.proto_prior_strength * self.proto_prior)
                       / (self.proto_trials.float() + self.proto_prior_strength)).detach()
        weights = probability.clamp_min(1e-6).reciprocal().clamp_max(self.proto_max_weight)
        terms, used_weights, target_ages = [], [], []
        eligible = torch.zeros_like(self.proto_source_hits)
        pairs, capped = 0, 0
        for s in groups.unique(sorted=True).tolist():
            # Scan fixed class IDs, rather than positions in a changing eligible
            # list. Rotation offers each fresh target a recurring opportunity.
            start = int(self.proto_cursor[s])
            candidates = []
            for offset in range(len(bank)):
                t = (start + offset) % len(bank)
                if t != s and bool(fresh[t]):
                    candidates.append(t)
                    if len(candidates) == self.proto_candidates:
                        break
            if not candidates:
                continue
            idx = torch.tensor(candidates, device=z.device, dtype=torch.long)
            source = z[groups == s]
            with torch.no_grad():
                self.proto_cursor[s] = (candidates[-1] + 1) % len(bank)
                self.proto_candidate_hits[idx] += 1
                target = idx[(source.detach() @ bank[idx].T).argmax(1)]
                self.proto_target_hits.add_(torch.bincount(target, minlength=len(bank)))
            gap = ((source - bank[target]) @ axis) / self.intraorth_support_margin_scale.detach().float()
            terms.append(gap.square().mean() * weights[s])
            used_weights.append(weights[s])
            target_ages.append(age[target].float())
            eligible[s] = 1
            pairs += len(source)
            capped += int(float(probability[s]) < 1. / self.proto_max_weight)
            with torch.no_grad():
                self.proto_weight_sum[s] += weights[s]
        raw = torch.stack(terms).sum() / len(bank) if terms else zero
        # Read-before-write, including single-class batches with no base pair.
        with torch.no_grad():
            self.proto_trials.add_(1)
            self.proto_source_hits.add_(eligible)
            for s in groups.unique(sorted=True).tolist():
                q = F.normalize(z[groups == s].detach().mean(0), dim=0, eps=1e-6)
                if not bool(fresh[s]):
                    self.proto_bank[s].copy_(q)
                else:
                    self.proto_bank[s].copy_(F.normalize(
                        self.proto_momentum * bank[s] + (1-self.proto_momentum) * q,
                        dim=0, eps=1e-6))
                self.proto_last_step[s] = self.proto_step
                self.proto_updates[s] += 1
        stats = dict(proto_pairs=pairs, proto_source_classes=int(eligible.sum()),
                     proto_fresh_classes=int(fresh.sum()), proto_weight_capped_classes=capped,
                     proto_weight_mean=float(torch.stack(used_weights).mean()) if used_weights else 0.,
                     proto_target_age_mean=float(torch.cat(target_ages).mean()) if target_ages else 0.)
        return raw, stats

    def loss_dosl(self, dosl_vis_embedding_list, cls_score_list, labels,
                  pos_assigned_gt_inds_list, gt_domains, dosl_text_anchors,
                  ood_prob_list=None, individual_embedding_list=None,
                  pos_iou_list=None, **kwargs):
        result = super().loss_dosl(dosl_vis_embedding_list, cls_score_list, labels,
            pos_assigned_gt_inds_list, gt_domains, dosl_text_anchors,
            ood_prob_list, individual_embedding_list, pos_iou_list, **kwargs)
        if not self.use_dosl or dosl_vis_embedding_list is None:
            return result
        zero = sum(x.float().sum() for x in dosl_vis_embedding_list) * 0.
        result['reference_batch_intraorth_raw'] = result.get('dosl_intraorth_raw', zero.detach())
        raw = zero
        stats = dict(proto_pairs=0, proto_source_classes=0, proto_fresh_classes=0,
                     proto_weight_capped_classes=0, proto_weight_mean=0., proto_target_age_mean=0.)
        objects = self.objects(dosl_vis_embedding_list, cls_score_list, labels,
            pos_assigned_gt_inds_list, gt_domains, pos_iou_list, dosl_text_anchors)
        if objects is not None:
            raw, stats = self.prototype_loss(*objects)
        else:
            with torch.no_grad():
                self.proto_trials.add_(1)
        # Replace the old term: no second optimization loss is introduced.
        result['dosl_intraorth_raw'] = raw.detach()
        result['loss_dosl_intraorth'] = raw * self.dosl_lambda_intraorth * self._dosl_scale()
        result.update({k: zero.detach().new_tensor(v) for k,v in stats.items()})
        return result

    def diagnostics(self):
        return {k: getattr(self, k).detach().cpu().tolist() for k in
                ['proto_trials', 'proto_updates', 'proto_last_step', 'proto_source_hits',
                 'proto_target_hits', 'proto_candidate_hits', 'proto_weight_sum']}


@HOOKS.register_module()
class SemanticProtoBalancedAxisHook(FullTrainingPairedAxisHook):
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
            h = roi.bbox_head
            assert isinstance(h, SemanticProtoBalancedBBoxHead)
            payload = torch.load(self.cache / (name + '_axis.pth'), map_location='cpu', weights_only=False)
            for k, field in [('axis','frozen_visual_task_axis'), ('pos_proto','frozen_visual_pos_proto'), ('neg_proto','frozen_visual_neg_proto')]:
                torch.testing.assert_close(getattr(h,field).float().cpu(), payload[k], atol=1e-6, rtol=1e-5)
            h.lock_scale()
            runner.logger.info('SEMANTIC_PROTO_INIT %s classes=%d scale=%.10f weight_cap=%.1f',
                               name, len(h.proto_bank), h.proto_reference_scale, h.proto_max_weight)

    def before_train_iter(self, runner):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        for roi in model.branches:
            roi.bbox_head.proto_step = runner.iter + 1

    def after_train_iter(self, runner):
        super().after_train_iter(runner)
        step = runner.iter + 1
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        if step == self.refresh_iter:
            # Rebuild references following the one-time visual-axis alignment.
            for roi in model.branches:
                roi.bbox_head.proto_last_step.fill_(-1)
            runner.logger.info('SEMANTIC_PROTO_RESET iter=%d', step)
        if step % 1000 == 0:
            atomic_json(Path(runner.work_dir) / 'proto_diagnostics.json', dict(iter=step,
                branches={n:r.bbox_head.diagnostics() for n,r in zip(NAMES,model.branches)}))


@HOOKS.register_module()
class SemanticProtoBalancedSmokeHook(SemanticProtoBalancedAxisHook):
    def after_run(self, runner):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        stats = {n:r.bbox_head.diagnostics() for n,r in zip(NAMES, model.branches)}
        assert all(sum(s['proto_source_hits']) > 0 for s in stats.values()), stats
        atomic_json(Path(runner.work_dir) / 'smoke_passed.json', stats)

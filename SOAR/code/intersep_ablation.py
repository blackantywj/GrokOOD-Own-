"""One-factor removals from the existing InterSep major-balanced objective.

No changes to the detection losses, inference, data, or training schedule.
"""
import hashlib
import json
import math
import time
import zlib
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from mmcv.runner import HOOKS, Hook
from mmdet.core import bbox2roi
from mmdet.models.builder import DETECTORS
from transport_migration.roi_contrastive import ContrastiveTransportSLIP


ARMS = ('zero_aux', 'full', 'no_prototype', 'no_reference_balance',
        'no_query_balance', 'random_sampling', 'no_projector')


def sample_indices(labels, fine, mode, cap=32):
    if mode == 'random_sampling':
        return torch.randperm(len(labels), device=labels.device)[:cap]
    groups = labels * 1000 + fine + 1
    pools = [torch.where(groups == g)[0][torch.randperm(
        int((groups == g).sum()), device=labels.device)] for g in groups.unique()]
    indices = []
    for depth in range(cap):
        for pool in pools:
            if depth < len(pool) and len(indices) < cap:
                indices.append(pool[depth])
    return torch.stack(indices) if indices else labels.new_empty(0)


@DETECTORS.register_module()
class InterSepModuleAblation(ContrastiveTransportSLIP):
    def __init__(self, ablation='full', auxiliary_chunk=32, **kwargs):
        super().__init__(**kwargs)
        assert self.roi_contrastive_mode == 'intersep_major_prototype'
        assert ablation in ARMS
        self.ablation = ablation
        self.auxiliary_chunk = int(auxiliary_chunk)
        assert self.auxiliary_chunk > 0
        if ablation == 'no_projector':
            # Retain the unused MLP so all arms initialize the same detector.
            self.intersep_major_prototypes = torch.zeros(3, 3, 512)

    def _ablation_embedding(self, branch, features, rois):
        if self.ablation != 'no_projector':
            return self._embedding(branch, features, rois)
        f = branch.bbox_roi_extractor(
            features[:branch.bbox_roi_extractor.num_inputs], rois).flatten(1)
        for layer in branch.bbox_head.shared_fcs:
            f = branch.bbox_head.relu(layer(f))
        return branch.bbox_head.fc_cls(f)

    def _memory_bounded_embedding(self, branch, features, rois):
        pieces = []
        for chunk in rois.split(self.auxiliary_chunk):
            # Bind the head; recomputation must not capture the final loop head.
            def extract(r, *xs, selected_branch=branch):
                return self._ablation_embedding(selected_branch, xs, r)
            pieces.append(checkpoint(extract, chunk, *features, use_reentrant=False))
        return torch.cat(pieces)

    def _contrastive_losses(self, x, metas, boxes, labels, domains):
        zero = x[0].float().sum() * 0
        if self.ablation == 'zero_aux':
            # No auxiliary forward, buffer updates, or parameter gradients.
            return {'loss_roi_intersep_major_prototype': zero,
                    'roi_intersep_major_prototype_raw': zero.detach(),
                    'roi_intersep_major_prototype_active': zero.detach(),
                    'roi_contrastive_rois': zero.detach()}
        assert domains is not None and len(domains) == len(labels)
        selected, majors, images = [], [], []
        for b, lab, fine, meta in zip(boxes, labels, domains, metas):
            assert len(b) == len(lab) == len(fine)
            ids = sample_indices(lab, fine, self.ablation)
            selected.append(b[ids]); majors.append(lab[ids])
            images.append(lab.new_full((len(ids),), zlib.crc32(str(meta['filename']).encode())))
        return self._ablation_loss(x, bbox2roi(selected), torch.cat(majors),
                                   torch.cat(images), zero)

    def _ablation_loss(self, x, rois, major, image, zero):
        if not len(rois):
            return {'loss_roi_intersep_major_prototype': zero,
                    'roi_intersep_major_prototype_raw': zero.detach(),
                    'roi_intersep_major_prototype_active': zero.detach(),
                    'roi_contrastive_rois': zero.detach()}
        losses, sums, active_counts = [], [], []
        diagnostics = {}
        for branch_id, branch in enumerate(self.branches):
            embeddings = self._memory_bounded_embedding(branch, x, rois)
            anchors = major == branch_id
            mask = self.intersep_major_prototype_initialized[branch_id]
            if self.ablation == 'no_prototype':
                mask = torch.zeros_like(mask)
            prototype_labels = torch.arange(3, device=major.device)[mask]
            prototypes = self.intersep_major_prototypes[branch_id, mask].detach()
            current_allowed = image[anchors, None] != image[None, :]
            current_positive = (major[None, :] == major[anchors, None]) & current_allowed
            if len(prototypes):
                key_features = torch.cat((embeddings, prototypes), dim=0)
                key_labels = torch.cat((major, prototype_labels), dim=0)
                allowed = torch.cat((current_allowed, torch.ones(
                    (int(anchors.sum()), len(prototypes)), dtype=torch.bool,
                    device=major.device)), dim=1)
                positive = torch.cat((current_positive,
                    major[anchors, None] == prototype_labels[None, :]), dim=1)
            else:
                key_features, key_labels = embeddings, major
                allowed, positive = current_allowed, current_positive
            negative = allowed & (key_labels[None, :] != major[anchors, None])
            valid = positive.any(1) & negative.any(1)
            count = int(valid.sum())
            active_counts.append(count)
            if count:
                with torch.autocast(device_type=embeddings.device.type, enabled=False):
                    logits = F.normalize(embeddings[anchors][valid].float(), dim=-1) @ \
                        F.normalize(key_features.float(), dim=-1).T
                    logits = logits / self.roi_contrastive_temperature
                    va = allowed[valid]
                    counts = (va.to(logits.dtype) @ F.one_hot(
                        key_labels, num_classes=3).to(logits.dtype)).clamp_min(1)
                    beta = 0.0 if self.ablation == 'no_reference_balance' else self.roi_contrastive_balance_power
                    balanced_logits = logits - beta * counts[:, key_labels].log()
                    denominator = torch.logsumexp(
                        balanced_logits.masked_fill(~va, -torch.inf), dim=1)
                    pos = positive[valid]
                    row_loss = -((logits - denominator[:, None]).masked_fill(~pos, 0).sum(1)
                                 / pos.sum(1))
                losses.append(row_loss.mean()); sums.append(row_loss.sum())
            else:
                empty = embeddings.sum() * 0
                losses.append(empty); sums.append(empty)
            diagnostics[f'ablation_{branch_id}_active'] = zero.detach() + count
            diagnostics[f'ablation_{branch_id}_raw'] = losses[-1].detach()
            diagnostics[f'ablation_{branch_id}_sampled'] = zero.detach() + int(anchors.sum())
            if self.ablation != 'no_prototype':
                with torch.no_grad():
                    for class_id in major.unique().tolist():
                        class_id = int(class_id)
                        normalized = F.normalize(embeddings.detach().float(), dim=-1)
                        mean = F.normalize(normalized[major == class_id].mean(0), dim=0)
                        if self.intersep_major_prototype_initialized[branch_id, class_id]:
                            old = self.intersep_major_prototypes[branch_id, class_id]
                            self.intersep_major_prototypes[branch_id, class_id].copy_(
                                F.normalize(old * 0.99 + mean * 0.01, dim=0))
                        else:
                            self.intersep_major_prototypes[branch_id, class_id].copy_(mean)
                            self.intersep_major_prototype_initialized[branch_id, class_id] = True
        if self.ablation == 'no_query_balance':
            raw = torch.stack(sums).sum() / max(sum(active_counts), 1)
        else:
            raw = torch.stack(losses).mean()
        ramp = min((self.contrastive_step + 1) / 500., 1.)
        return dict(loss_roi_intersep_major_prototype=raw * self.roi_contrastive_weight * ramp,
                    roi_intersep_major_prototype_raw=raw.detach(),
                    roi_intersep_major_prototype_active=zero.detach() + sum(active_counts),
                    roi_contrastive_rois=zero.detach() + len(rois), **diagnostics)


@HOOKS.register_module()
class AblationAuditHook(Hook):
    def before_run(self, runner):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        h = hashlib.sha256()
        for name, value in model.named_parameters():
            h.update(name.encode()); h.update(value.detach().cpu().contiguous().numpy().tobytes())
        record = dict(ablation=model.ablation, initial_parameter_sha256=h.hexdigest(),
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      model_source=__file__, auxiliary_chunk=model.auxiliary_chunk)
        (Path(runner.work_dir) / 'startup_verified.json').write_text(json.dumps(record, indent=2))
        self.started = time.time()

    def after_train_iter(self, runner):
        step = runner.iter + 1
        values = runner.outputs.get('log_vars', {})
        if any(not math.isfinite(float(v)) for v in values.values()):
            raise RuntimeError(f'Non-finite training output at step {step}: {values}')
        if step in (1, 5, 10, 50) or step % 100 == 0:
            record = dict(iter=step, max_iters=runner.max_iters, elapsed_seconds=time.time()-self.started,
                          max_memory_mb=torch.cuda.max_memory_allocated()/1024**2,
                          log_vars={k:float(v) for k,v in values.items()})
            path = Path(runner.work_dir) / 'training_progress.json'
            temp = path.with_suffix('.tmp');temp.write_text(json.dumps(record, indent=2));temp.replace(path)

    def after_train_epoch(self, runner):
        if runner.iter != runner.max_iters:
            return
        from mmcv.runner import save_checkpoint
        from transport_migration.periodic_eval import TransportPolyakAverageHook
        averages = [h for h in runner.hooks if isinstance(h, TransportPolyakAverageHook)]
        assert len(averages) == 1 and averages[0].count > 0
        average = averages[0]
        meta = dict(iter=runner.iter, epoch=runner.epoch+1, polyak_count=average.count,
                    weight_type='polyak', selection='fixed final iteration',
                    CLASSES=['vehicle', 'ship', 'plane'])
        path = Path(runner.work_dir) / 'final_polyak.pth'
        with average.evaluation_weights(runner):
            save_checkpoint(runner.model, str(path.with_suffix('.tmp')), optimizer=None, meta=meta)
        path.with_suffix('.tmp').replace(path)
        (Path(runner.work_dir)/'final_polyak.json').write_text(json.dumps(meta,indent=2))

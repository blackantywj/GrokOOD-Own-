"""GT-aligned image-view and cross-fine RoI contrasts; inference is inherited."""
import zlib
from collections import deque

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from mmcv.runner import HOOKS, Hook
from mmdet.core import bbox2roi
from mmdet.models.builder import DETECTORS
from transport_migration.model import TransportSLIP


def instance_view_loss(first, second, temperature=0.1):
    if len(first) < 2:
        return (first.sum() + second.sum()) * 0
    z = F.normalize(torch.cat((first, second)).float(), dim=-1)
    logits = z @ z.T / temperature
    logits = logits.masked_fill(torch.eye(len(z), device=z.device, dtype=torch.bool), -torch.inf)
    targets = (torch.arange(len(z), device=z.device) + len(first)) % len(z)
    return F.cross_entropy(logits, targets)


def hierarchy_loss(query, major, fine, image, keys, key_major, key_fine, key_image,
                   temperature=0.1):
    # Fine IDs are local to each major. Image identity excludes other RoIs of
    # the same image, including entries that reappear in the memory bank.
    positive = ((major[:, None] == key_major) & (fine[:, None] != key_fine)
                & (fine[:, None] >= 0) & (key_fine >= 0)
                & (image[:, None] != key_image))
    negative = ((major[:, None] != key_major) & (fine[:, None] >= 0)
                & (key_fine >= 0) & (image[:, None] != key_image))
    valid = positive.any(1) & negative.any(1)
    if not valid.any():
        return query.sum() * 0, 0
    logits = F.normalize(query[valid].float(), dim=-1) @ F.normalize(keys.float(), dim=-1).T / temperature
    pos, allowed = positive[valid], (positive | negative)[valid]
    log_prob = logits - torch.logsumexp(logits.masked_fill(~allowed, -torch.inf), 1, keepdim=True)
    row_loss = -(log_prob.masked_fill(~pos, 0).sum(1) / pos.sum(1))
    # Equal contribution of available (major, fine) anchor classes.
    group = major[valid] * 1000 + fine[valid]
    return torch.stack([row_loss[group == g].mean() for g in group.unique()]).mean(), int(valid.sum())


def hierarchy_soft_loss(query, major, fine, image, keys, key_major, key_fine,
                        key_image, alpha, temperature=0.1):
    """Strong same-fine positives, learnably weighted sibling positives."""
    same_image = image[:, None] == key_image
    known = (fine[:, None] >= 0) & (key_fine >= 0)
    same_major = major[:, None] == key_major
    same_fine = same_major & (fine[:, None] == key_fine)
    sibling = same_major & (fine[:, None] != key_fine) & known
    positive = (same_fine | sibling) & known & ~same_image
    negative = (major[:, None] != key_major) & known & ~same_image
    valid = positive.any(1) & negative.any(1)
    if not valid.any():
        return query.sum() * 0, 0

    with torch.autocast(device_type=query.device.type, enabled=False):
        logits = F.normalize(query[valid].float(), dim=-1) @ F.normalize(keys.float(), dim=-1).T
        logits = logits / temperature
        pos, neg = positive[valid], negative[valid]
        sibling_pos = sibling[valid]
        log_weights = torch.zeros_like(logits)
        log_alpha = alpha.float().clamp_min(1e-8).log()
        log_weights = log_weights.masked_scatter(
            sibling_pos, log_alpha.expand_as(logits)[sibling_pos])
        weighted_logits = logits + log_weights
        numerator = torch.logsumexp(weighted_logits.masked_fill(~pos, -torch.inf), 1)
        denominator_logits = torch.where(sibling_pos, weighted_logits, logits)
        denominator = torch.logsumexp(denominator_logits.masked_fill(~(pos | neg), -torch.inf), 1)
    row_loss = denominator - numerator
    group = major[valid] * 1000 + fine[valid]
    return torch.stack([row_loss[group == g].mean() for g in group.unique()]).mean(), int(valid.sum())


def supervised_relation_loss(query, major, fine, image, keys, key_major,
                             key_fine, key_image, relation, temperature=0.1):
    """Class-balanced supervised contrastive loss for fine or major labels."""
    different_image = image[:, None] != key_image
    if relation == 'fine':
        known = (fine[:, None] >= 0) & (key_fine >= 0)
        same_group = (major[:, None] == key_major) & (fine[:, None] == key_fine)
        positive = same_group & known & different_image
        negative = ~same_group & known & different_image
        group_id = major * 1000 + fine
    elif relation == 'major':
        same_group = major[:, None] == key_major
        positive = same_group & different_image
        negative = ~same_group & different_image
        group_id = major
    else:
        raise ValueError(relation)
    valid = positive.any(1) & negative.any(1)
    if not valid.any():
        return query.sum() * 0, 0

    with torch.autocast(device_type=query.device.type, enabled=False):
        logits = F.normalize(query[valid].float(), dim=-1) @ F.normalize(keys.float(), dim=-1).T
        logits = logits / temperature
        pos, allowed = positive[valid], (positive | negative)[valid]
        log_prob = logits - torch.logsumexp(
            logits.masked_fill(~allowed, -torch.inf), 1, keepdim=True)
        row_loss = -(log_prob.masked_fill(~pos, 0).sum(1) / pos.sum(1))
    groups = group_id[valid]
    loss = torch.stack([row_loss[groups == group].mean()
                        for group in groups.unique()]).mean()
    return loss, int(valid.sum())


@HOOKS.register_module()
class RoIContrastiveStepHook(Hook):
    def before_train_iter(self, runner):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        model.contrastive_step = runner.iter
        model.roi_head.bbox_head.intraorth_step = runner.iter


@DETECTORS.register_module()
class ContrastiveTransportSLIP(TransportSLIP):
    def __init__(self, roi_contrastive_mode='instance', roi_contrastive_weight=0.02,
                 roi_contrastive_temperature=0.1,
                 roi_contrastive_balance_power=1.0, **kwargs):
        super().__init__(**kwargs)
        if roi_contrastive_mode not in ('instance', 'hierarchy', 'instance_hierarchy',
                                        'hierarchy_learnable', 'hierarchy_dualspace',
                                        'intersep_major_prototype'):
            raise ValueError(roi_contrastive_mode)
        self.roi_contrastive_mode = roi_contrastive_mode
        self.roi_contrastive_weight = roi_contrastive_weight
        self.roi_contrastive_temperature = roi_contrastive_temperature
        if not 0.0 <= roi_contrastive_balance_power <= 1.0:
            raise ValueError('roi_contrastive_balance_power must be in [0, 1]')
        self.roi_contrastive_balance_power = roi_contrastive_balance_power
        self.contrastive_step = 0
        self.roi_hierarchy_alpha_min = 0.1 if roi_contrastive_mode == 'hierarchy_dualspace' else 0.05
        self.roi_hierarchy_alpha_max = 0.5
        self.roi_hierarchy_alpha_initial = 0.2
        self.roi_hierarchy_alpha_prior_weight = 1.0
        if roi_contrastive_mode in ('hierarchy_learnable', 'hierarchy_dualspace'):
            # sigmoid(-log(2)) = 1/3 maps to alpha=0.2 in [0.05, 0.5].
            fraction = ((self.roi_hierarchy_alpha_initial - self.roi_hierarchy_alpha_min) /
                        (self.roi_hierarchy_alpha_max - self.roi_hierarchy_alpha_min))
            initial_logit = torch.logit(torch.tensor(fraction)).item()
            self.roi_hierarchy_alpha_logit = nn.Parameter(torch.tensor(initial_logit))
        else:
            self.register_parameter('roi_hierarchy_alpha_logit', None)
        # Do not alter the detector's initialization/sampling RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(93407)
            self.roi_projector = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128))
        if roi_contrastive_mode == 'hierarchy_dualspace':
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(93408)
                self.roi_major_projector = nn.Sequential(
                    nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128))
            self._dual_banks = [deque(maxlen=8) for _ in range(3)]
            self.register_buffer('roi_fine_loss_ema', torch.tensor(1.0))
            self.register_buffer('roi_major_loss_ema', torch.tensor(1.0))
            self.register_buffer('roi_fine_ema_initialized', torch.tensor(False))
            self.register_buffer('roi_major_ema_initialized', torch.tensor(False))
        elif roi_contrastive_mode == 'intersep_major_prototype':
            self.roi_major_projector = None
            self.register_buffer('intersep_major_prototypes', torch.zeros(3, 3, 128))
            self.register_buffer('intersep_major_prototype_initialized', torch.zeros(3, 3, dtype=torch.bool))
        else:
            self.roi_major_projector = None
        self._banks = [deque(maxlen=8) for _ in range(3)]
        self._contrastive_image = None
        self._contrastive_features = None

    def forward_train(self, img, img_metas, gt_bboxes, gt_labels, text_prompts,
                      gt_bboxes_ignore=None, **kwargs):
        # Auxiliary views are generated after detection sampling; preserve its RNG.
        self._contrastive_image = img
        try:
            return super().forward_train(img, img_metas, gt_bboxes, gt_labels,
                text_prompts, gt_bboxes_ignore=gt_bboxes_ignore, **kwargs)
        finally:
            self._contrastive_image = None
            self._contrastive_features = None

    def _augment(self, img, metas):
        out = img.clone()
        for i, meta in enumerate(metas):
            h, w = meta['img_shape'][:2]
            norm = meta['img_norm_cfg']
            mean = img.new_tensor(norm['mean']).view(3, 1, 1)
            std = img.new_tensor(norm['std']).view(3, 1, 1)
            pixels = img[i, :, :h, :w] * std + mean
            # Genuine RGB photometric views; no crop, flip, or coordinate change.
            brightness = torch.empty((), device=img.device).uniform_(-25.5, 25.5)
            contrast = torch.empty((), device=img.device).uniform_(0.8, 1.2)
            saturation = torch.empty((), device=img.device).uniform_(0.8, 1.2)
            pixels = (pixels - 127.5) * contrast + 127.5 + brightness
            grey = (pixels * img.new_tensor([0.299, 0.587, 0.114]).view(3, 1, 1)).sum(0, keepdim=True)
            pixels = (grey + saturation * (pixels - grey)).clamp(0, 255)
            out[i, :, :h, :w] = (pixels - mean) / std
        return out

    def _embedding(self, branch, features, rois):
        # The same classifier embedding used by detection, with a train-only MLP.
        f = branch.bbox_roi_extractor(features[:branch.bbox_roi_extractor.num_inputs], rois)
        f = f.flatten(1)
        for layer in branch.bbox_head.shared_fcs:
            f = branch.bbox_head.relu(layer(f))
        return self.roi_projector(branch.bbox_head.fc_cls(f))

    def _embedding_with_projector(self, branch, features, rois, projector):
        f = branch.bbox_roi_extractor(features[:branch.bbox_roi_extractor.num_inputs], rois)
        f = f.flatten(1)
        for layer in branch.bbox_head.shared_fcs:
            f = branch.bbox_head.relu(layer(f))
        return projector(branch.bbox_head.fc_cls(f))

    def roi_head_loss(self, x, img_metas, proposal_list, gt_bboxes, gt_labels,
                      text_prompts, gt_bboxes_ignore, gt_domains=None, **kwargs):
        losses = super().roi_head_loss(x, img_metas, proposal_list, gt_bboxes,
            gt_labels, text_prompts, gt_bboxes_ignore, gt_domains=gt_domains, **kwargs)
        device = x[0].device
        with torch.random.fork_rng(devices=[device.index or 0]):
            torch.manual_seed(93407 + self.contrastive_step)
            losses.update(self._contrastive_losses(x, img_metas, gt_bboxes, gt_labels, gt_domains))
        return losses

    def _contrastive_losses(self, x, metas, boxes, labels, domains):
        selected, majors, fines, images = [], [], [], []
        for b, lab, fine, meta in zip(boxes, labels, domains, metas):
            # Cap auxiliary RoIs only; every GT remains in detection training.
            # Round-robin across major/fine groups avoids dense-class domination.
            groups = lab * 1000 + fine + 1
            pools = [torch.where(groups == g)[0][torch.randperm(int((groups == g).sum()), device=b.device)]
                     for g in groups.unique()]
            indices = []
            for depth in range(32):
                for pool in pools:
                    if depth < len(pool) and len(indices) < 32:
                        indices.append(pool[depth])
            ids = torch.stack(indices) if indices else lab.new_empty(0)
            selected.append(b[ids]); majors.append(lab[ids]); fines.append(fine[ids])
            uid = zlib.crc32(str(meta['filename']).encode())
            images.append(lab.new_full((len(ids),), uid))
        rois = bbox2roi(selected)
        zero = x[0].float().sum() * 0
        major, fine, image = map(torch.cat, (majors, fines, images))
        if self.roi_contrastive_mode == 'intersep_major_prototype':
            return self._intersep_major_prototype_loss(
                x, rois, major, image, zero)
        use_instance = self.roi_contrastive_mode in ('instance', 'instance_hierarchy')
        if self.roi_contrastive_mode == 'hierarchy_dualspace':
            return self._dualspace_losses(x, rois, major, fine, image, zero)
        use_hierarchy = self.roi_contrastive_mode != 'instance'
        use_learnable_hierarchy = self.roi_contrastive_mode == 'hierarchy_learnable'
        result = {}
        if not len(rois):
            if use_instance: result['loss_roi_instance_contrastive'] = zero
            if use_hierarchy: result['loss_roi_hierarchy_contrastive'] = zero
            return result
        augmented_features = None
        if use_instance:
            augmented = self._augment(self._contrastive_image, metas)
            # Checkpoint each image's second backbone pass to bound activation memory.
            chunks = [checkpoint(lambda v: self.extract_feat(v), augmented[i:i+1],
                                 use_reentrant=False) for i in range(len(augmented))]
            augmented_features = tuple(torch.cat([chunk[l] for chunk in chunks]) for l in range(len(x)))
        inst, hier, active = [], [], []
        for index, branch in enumerate(self.branches):
            first = self._embedding(branch, x, rois)
            if use_instance:
                second = self._embedding(branch, augmented_features, rois)
                # Use objects belonging to this branch; identity-aligned GT pairs.
                mask = major == index
                inst.append(instance_view_loss(first[mask], second[mask], self.roi_contrastive_temperature))
            if use_hierarchy:
                # All keys pass through the SAME binary head as the anchors.
                old = list(self._banks[index])
                keys = torch.cat([first] + [v[0] for v in old])
                km, kf, ki = [torch.cat([now] + [v[j] for v in old])
                              for j, now in enumerate((major, fine, image), 1)]
                mask = major == index
                if use_learnable_hierarchy:
                    alpha = self.roi_hierarchy_alpha_min + (
                        self.roi_hierarchy_alpha_max - self.roi_hierarchy_alpha_min
                    ) * self.roi_hierarchy_alpha_logit.sigmoid()
                    loss, n = hierarchy_soft_loss(
                        first[mask], major[mask], fine[mask], image[mask], keys,
                        km, kf, ki, alpha, self.roi_contrastive_temperature)
                else:
                    loss, n = hierarchy_loss(first[mask], major[mask], fine[mask], image[mask],
                        keys, km, kf, ki, self.roi_contrastive_temperature)
                hier.append(loss); active.append(n)
                self._banks[index].append((first.detach(), major.detach(), fine.detach(), image.detach()))
        scale = min((self.contrastive_step + 1) / 500., 1.) * self.roi_contrastive_weight
        if use_instance:
            raw = torch.stack(inst).mean()
            result.update(loss_roi_instance_contrastive=raw * scale, roi_instance_raw=raw.detach())
        if use_hierarchy:
            raw = torch.stack(hier).mean()
            if use_learnable_hierarchy:
                alpha = self.roi_hierarchy_alpha_min + (
                    self.roi_hierarchy_alpha_max - self.roi_hierarchy_alpha_min
                ) * self.roi_hierarchy_alpha_logit.sigmoid()
                raw = raw + self.roi_hierarchy_alpha_prior_weight * (
                    alpha - self.roi_hierarchy_alpha_initial).square()
            result.update(loss_roi_hierarchy_contrastive=raw * scale, roi_hierarchy_raw=raw.detach(),
                          roi_hierarchy_active=zero.detach() + sum(active))
            if use_learnable_hierarchy:
                result['roi_hierarchy_alpha'] = alpha.detach()
        result['roi_contrastive_rois'] = zero.detach() + len(rois)
        return result

    def _dualspace_losses(self, x, rois, major, fine, image, zero):
        if not len(rois):
            return {'loss_roi_fine_contrastive': zero,
                    'loss_roi_major_contrastive': zero,
                    'roi_contrastive_rois': zero.detach()}
        fine_losses, major_losses = [], []
        fine_active, major_active = [], []
        for index, branch in enumerate(self.branches):
            fine_embedding = self._embedding_with_projector(
                branch, x, rois, self.roi_projector)
            major_embedding = self._embedding_with_projector(
                branch, x, rois, self.roi_major_projector)
            old = list(self._dual_banks[index])
            fine_keys = torch.cat([fine_embedding] + [entry[0] for entry in old])
            major_keys = torch.cat([major_embedding] + [entry[1] for entry in old])
            key_major = torch.cat([major] + [entry[2] for entry in old])
            key_fine = torch.cat([fine] + [entry[3] for entry in old])
            key_image = torch.cat([image] + [entry[4] for entry in old])
            anchors = major == index
            fine_loss, nf = supervised_relation_loss(
                fine_embedding[anchors], major[anchors], fine[anchors], image[anchors],
                fine_keys, key_major, key_fine, key_image, 'fine',
                self.roi_contrastive_temperature)
            major_loss, nm = supervised_relation_loss(
                major_embedding[anchors], major[anchors], fine[anchors], image[anchors],
                major_keys, key_major, key_fine, key_image, 'major',
                self.roi_contrastive_temperature)
            fine_losses.append(fine_loss); major_losses.append(major_loss)
            fine_active.append(nf); major_active.append(nm)
            self._dual_banks[index].append((
                fine_embedding.detach(), major_embedding.detach(),
                major.detach(), fine.detach(), image.detach()))

        fine_raw = torch.stack(fine_losses).mean()
        major_raw = torch.stack(major_losses).mean()
        self._update_relation_ema(fine_raw, sum(fine_active),
                                  self.roi_fine_loss_ema, self.roi_fine_ema_initialized)
        self._update_relation_ema(major_raw, sum(major_active),
                                  self.roi_major_loss_ema, self.roi_major_ema_initialized)
        fine_normalized = fine_raw / self.roi_fine_loss_ema.detach().clamp_min(1e-6)
        major_normalized = major_raw / self.roi_major_loss_ema.detach().clamp_min(1e-6)
        alpha = self.roi_hierarchy_alpha_min + (
            self.roi_hierarchy_alpha_max - self.roi_hierarchy_alpha_min
        ) * self.roi_hierarchy_alpha_logit.sigmoid()
        ramp = min((self.contrastive_step + 1) / 500., 1.) * self.roi_contrastive_weight
        alpha_penalty = self.roi_hierarchy_alpha_prior_weight * (
            alpha - self.roi_hierarchy_alpha_initial).square()
        return {
            'loss_roi_fine_contrastive': fine_normalized * ramp,
            'loss_roi_major_contrastive': (alpha * major_normalized + alpha_penalty) * ramp,
            'roi_fine_contrastive_raw': fine_raw.detach(),
            'roi_major_contrastive_raw': major_raw.detach(),
            'roi_fine_contrastive_normalized': fine_normalized.detach(),
            'roi_major_contrastive_normalized': major_normalized.detach(),
            'roi_hierarchy_alpha': alpha.detach(),
            'roi_fine_contrastive_active': zero.detach() + sum(fine_active),
            'roi_major_contrastive_active': zero.detach() + sum(major_active),
            'roi_contrastive_rois': zero.detach() + len(rois),
        }

    def _intersep_major_prototype_loss(self, x, rois, major, image, zero):
        """Class-balanced major-class contrast with per-head EMA mean prototypes."""
        if not len(rois):
            return {'loss_roi_intersep_major_prototype': zero,
                    'roi_intersep_major_prototype_raw': zero.detach(),
                    'roi_intersep_major_prototype_active': zero.detach(),
                    'roi_contrastive_rois': zero.detach()}
        losses = []
        active = 0
        for branch_id, branch in enumerate(self.branches):
            embeddings = self._embedding(branch, x, rois)
            anchors = major == branch_id
            prototype_mask = self.intersep_major_prototype_initialized[branch_id]
            prototype_labels = torch.arange(3, device=major.device)[prototype_mask]
            prototypes = self.intersep_major_prototypes[branch_id, prototype_mask].detach()

            current_mask = image[anchors, None] != image[None, :]
            current_labels = major[None, :].expand(int(anchors.sum()), -1)
            current_keys = embeddings
            current_allowed = current_mask
            current_positive = (current_labels == major[anchors, None]) & current_mask

            if len(prototypes):
                key_features = torch.cat((current_keys, prototypes), dim=0)
                key_labels = torch.cat((major, prototype_labels), dim=0)
                allowed = torch.cat((current_allowed,
                                     torch.ones((int(anchors.sum()), len(prototypes)),
                                                dtype=torch.bool, device=major.device)), dim=1)
                positive = torch.cat((current_positive,
                                      major[anchors, None] == prototype_labels[None, :]), dim=1)
            else:
                key_features, key_labels = current_keys, major
                allowed, positive = current_allowed, current_positive

            negative = allowed & (key_labels[None, :] != major[anchors, None])
            valid = positive.any(1) & negative.any(1)
            if valid.any():
                with torch.autocast(device_type=embeddings.device.type, enabled=False):
                    logits = F.normalize(embeddings[anchors][valid].float(), dim=-1) @ \
                        F.normalize(key_features.float(), dim=-1).T
                    logits = logits / self.roi_contrastive_temperature
                    valid_allowed = allowed[valid]
                    counts = (valid_allowed.to(logits.dtype) @ F.one_hot(
                        key_labels, num_classes=3).to(logits.dtype)).clamp_min(1)
                    balanced_logits = logits - self.roi_contrastive_balance_power * \
                        counts[:, key_labels].log()
                    denominator = torch.logsumexp(
                        balanced_logits.masked_fill(~valid_allowed, -torch.inf), dim=1)
                    pos = positive[valid]
                    row_loss = -((logits - denominator[:, None]).masked_fill(~pos, 0).sum(1)
                                 / pos.sum(1))
                losses.append(row_loss.mean())
                active += int(valid.sum())
            else:
                losses.append(embeddings.sum() * 0)

            # InterSep-style class means are updated after the current loss is formed.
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

        ramp = min((self.contrastive_step + 1) / 500., 1.)
        raw = torch.stack(losses).mean()
        return {
            'loss_roi_intersep_major_prototype': raw * self.roi_contrastive_weight * ramp,
            'roi_intersep_major_prototype_raw': raw.detach(),
            'roi_intersep_major_prototype_active': zero.detach() + active,
            'roi_contrastive_rois': zero.detach() + len(rois),
        }

    @staticmethod
    @torch.no_grad()
    def _update_relation_ema(raw, active, ema, initialized):
        # Missing positives/negatives are not a zero-loss observation.
        if not active:
            return
        value = raw.detach().float().clamp_min(1e-6)
        if not bool(initialized):
            ema.copy_(value)
            initialized.fill_(True)
        else:
            ema.mul_(0.99).add_(value, alpha=0.01)

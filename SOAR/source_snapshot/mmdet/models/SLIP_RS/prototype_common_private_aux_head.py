"""A minimal common/private RoI head for vehicle OOD fine-tuning.

The inherited ``SLIP_RS_FCBBoxHead`` remains the detector and keeps its
existing CON/IntraOrth observations unchanged. A separate copy of the RoI MLP and
a four-group classifier are trained only with an auxiliary seen-group CE term.
The private branch is never returned by inference and therefore cannot change
the detector score or box regression directly.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet.models.builder import HEADS

from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead


@HEADS.register_module()
class CommonPrivateAuxBBoxHead(SLIP_RS_FCBBoxHead):
    """Main vehicle detector plus an explicitly separate private encoder.

    ``private_shared_fcs`` receives the same aligned RoI map as the main
    detector, but has independent parameters.  Its output is supervised only
    on positive RoIs using the supplied fine-grained GT domains.  The fixed
    auxiliary coefficient is intentionally 1.0; no new sweep is introduced.
    """

    def __init__(self, private_num_groups=4, private_aux_weight=1.0,
                 private_domain_group_map=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.private_num_groups = int(private_num_groups)
        if self.private_num_groups <= 1:
            raise ValueError('private_num_groups must be greater than one')
        self.private_aux_weight = float(private_aux_weight)
        self.private_domain_group_map = list(
            private_domain_group_map or [0, 0, 1, 2, 3])

        # deepcopy does not consume RNG.  The private classifier is created
        # with a saved/restored RNG state so the canonical detector's seeded
        # initialization remains unchanged.
        self.private_shared_fcs = copy.deepcopy(self.shared_fcs)
        rng_state = torch.random.get_rng_state()
        self.private_fc_cls = nn.Linear(self.fc_out_channels,
                                        self.private_num_groups)
        nn.init.normal_(self.private_fc_cls.weight, std=0.01)
        nn.init.zeros_(self.private_fc_cls.bias)
        torch.random.set_rng_state(rng_state)
        self.register_buffer('_private_synced', torch.tensor(False))
        self._private_grad_seen = False
        self.private_fc_cls.weight.register_hook(self._mark_private_grad)

    def _mark_private_grad(self, grad):
        self._private_grad_seen = True
        return grad

    @torch.no_grad()
    def _sync_private_from_detector(self):
        if bool(self._private_synced.item()):
            return
        for source, target in zip(self.shared_fcs, self.private_shared_fcs):
            target.load_state_dict(source.state_dict())
        self._private_synced.fill_(True)

    def _private_forward(self, x, rois):
        self._sync_private_from_detector()
        private = x.flatten(1)
        for fc in self.private_shared_fcs:
            private = self.relu(fc(private))
        private = self.private_fc_cls(private)
        return [private[rois[:, 0] == image_id]
                for image_id in rois[:, 0].unique().tolist()]

    def forward(self, x, cls_text_embedding_list, rois,
                dosl_text_anchors=None, roi_domain_labels=None):
        # Keep the inherited tuple and all existing CON/IntraOrth views untouched.
        result = list(super().forward(
            x, cls_text_embedding_list, rois, dosl_text_anchors,
            roi_domain_labels=roi_domain_labels))
        # The otherwise unused fine slot already travels through RoIHead.
        # Explicit graph transport avoids stale per-forward graph caches.
        if self.training:
            result[12] = self._private_forward(x, rois)
        return tuple(result)

    def _private_group_labels(self, domains, device):
        mapping = torch.as_tensor(self.private_domain_group_map,
                                  device=device, dtype=torch.long)
        domains = domains.to(device=device, dtype=torch.long)
        valid = (domains >= 0) & (domains < mapping.numel())
        groups = domains.new_full(domains.shape, -1)
        groups[valid] = mapping[domains[valid]]
        return groups

    def _private_aux_loss(self, logits_list, labels,
                          pos_assigned_gt_inds_list, gt_domains):
        ref = self.private_fc_cls.weight
        zero = ref.sum() * 0.0
        if logits_list:
            zero = zero + sum(item.sum() * 0.0
                              for item in logits_list
                              if item is not None)
        if (not self.training or logits_list is None or
                gt_domains is None):
            return zero, zero.new_zeros(())
        terms = []
        count = 0
        for image_id, embedding in enumerate(logits_list):
            if (embedding is None or embedding.numel() == 0 or
                    image_id >= len(labels) or
                    image_id >= len(pos_assigned_gt_inds_list) or
                    image_id >= len(gt_domains)):
                continue
            image_labels = torch.as_tensor(
                labels[image_id], device=embedding.device,
                dtype=torch.long).view(-1)
            pos_count = min(int(embedding.size(0)),
                            int(pos_assigned_gt_inds_list[image_id].numel()))
            domains = torch.as_tensor(gt_domains[image_id],
                                      device=embedding.device,
                                      dtype=torch.long).view(-1)
            if pos_count <= 0 or domains.numel() == 0:
                continue
            assigned = torch.as_tensor(
                pos_assigned_gt_inds_list[image_id], device=embedding.device,
                dtype=torch.long).view(-1)[:pos_count]
            if ((assigned < 0) | (assigned >= domains.numel())).any():
                raise ValueError('Private branch received invalid GT indices')
            groups = self._private_group_labels(domains[assigned],
                                                 embedding.device)
            valid = (groups >= 0) & (groups < self.private_num_groups)
            # RCNN positives are ordered first; labels are checked as a guard
            # against accidentally treating a background proposal as private.
            if image_labels.numel() >= pos_count:
                valid = valid & (image_labels[:pos_count] == 0)
            if valid.any():
                # The cache stores private classifier logits, not the
                # pre-classifier features; this keeps the auxiliary term
                # entirely separate from the main fc_cls output.
                logits = embedding[:pos_count][valid].float()
                terms.append(F.cross_entropy(logits, groups[valid]))
                count += int(valid.sum().item())
        if not terms:
            return zero, zero.new_zeros(())
        return torch.stack(terms).mean() * self.private_aux_weight, zero.new_tensor(float(count))

    def loss_dosl(self, *args, **kwargs):
        losses = super().loss_dosl(*args, **kwargs)
        # Arguments are named in the inherited API; avoid changing that API
        # merely to expose the private training-only branch.
        labels = kwargs.get('labels', args[2] if len(args) > 2 else None)
        assigned = kwargs.get('pos_assigned_gt_inds_list',
                              args[3] if len(args) > 3 else None)
        domains = kwargs.get('gt_domains', args[4] if len(args) > 4 else None)
        aux, count = self._private_aux_loss(
            kwargs.get('fine_embedding_list'), labels, assigned, domains)
        losses['loss_private_fine'] = aux
        losses['private_fine_count'] = count.detach()
        return losses


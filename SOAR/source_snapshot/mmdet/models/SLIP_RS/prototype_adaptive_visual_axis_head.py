"""Adaptive visual task axis with a factual, individuality-preserving path.

The running foreground/background prototypes are used only by IntraOrth's
projection axis.  The RoI representation, CON, classifier and bbox branch
continue to consume the same factual output as the validated reference.
"""
import torch
import torch.nn.functional as F
from mmdet.models.builder import HEADS
from .prototype_even_readout_head import PrototypeEvenReadoutBBoxHead


@HEADS.register_module()
class PrototypeAdaptiveVisualAxisBBoxHead(PrototypeEvenReadoutBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.dosl_intraorth_mode != 'instance_topquality_adaptivevisualaxis_margin':
            raise ValueError('This head requires adaptive visual-axis IntraOrth mode')
        channels = self.fc_cls.out_features
        self.register_buffer('adaptive_fg_proto_sum', torch.zeros(channels))
        self.register_buffer('adaptive_bg_proto_sum', torch.zeros(channels))
        self.register_buffer('adaptive_fg_proto_count', torch.zeros(()))
        self.register_buffer('adaptive_bg_proto_count', torch.zeros(()))
        self.register_buffer('adaptive_axis_update_count', torch.zeros((), dtype=torch.long))
        self._adaptive_axis_stats = {}
        # The offline prototypes provide an identity-preserving prior.  Their
        # contribution is exactly one vote, not a tunable EMA coefficient.
        with torch.no_grad():
            if float(self.frozen_visual_pos_proto.norm()) > 1e-6:
                self.adaptive_fg_proto_sum.copy_(self.frozen_visual_pos_proto)
                self.adaptive_fg_proto_count.fill_(1.)
            if float(self.frozen_visual_neg_proto.norm()) > 1e-6:
                self.adaptive_bg_proto_sum.copy_(self.frozen_visual_neg_proto)
                self.adaptive_bg_proto_count.fill_(1.)

    @torch.no_grad()
    def _adaptive_visual_intraorth_axis(self, object_features, object_domains,
                                  all_embeddings, all_targets):
        device = object_features.device
        # One foreground vote per group, then one vote per batch.  This keeps
        # car/van/truck/bus frequencies from rotating the task direction.
        group_votes = []
        for group_id in object_domains.unique(sorted=True).tolist():
            rows = object_features[object_domains == int(group_id)]
            if rows.numel():
                group_votes.append(F.normalize(rows.float().mean(0), dim=0, eps=1e-6))
        fg_vote = (F.normalize(torch.stack(group_votes).mean(0), dim=0, eps=1e-6)
                   if group_votes else None)
        # One background vote per image.  Negatives are the same proposals
        # already supplied to the legacy common-branch calibration, not a new
        # sampler or a new score threshold.
        bg_votes = []
        for embeddings, targets in zip(all_embeddings or [], all_targets or []):
            mask = targets.to(embeddings.device) == 1
            if mask.any():
                bg_votes.append(F.normalize(embeddings[mask].detach().float().mean(0),
                                             dim=0, eps=1e-6))
        bg_vote = (F.normalize(torch.stack(bg_votes).mean(0), dim=0, eps=1e-6)
                   if bg_votes else None)
        if fg_vote is not None:
            self.adaptive_fg_proto_sum.add_(fg_vote.to(self.adaptive_fg_proto_sum))
            self.adaptive_fg_proto_count.add_(1.)
        if bg_vote is not None:
            self.adaptive_bg_proto_sum.add_(bg_vote.to(self.adaptive_bg_proto_sum))
            self.adaptive_bg_proto_count.add_(1.)
        self.adaptive_axis_update_count.add_(1)
        fg_count = self.adaptive_fg_proto_count.clamp_min(1.)
        bg_count = self.adaptive_bg_proto_count.clamp_min(1.)
        fg = F.normalize(self.adaptive_fg_proto_sum / fg_count, dim=0, eps=1e-6)
        bg = F.normalize(self.adaptive_bg_proto_sum / bg_count, dim=0, eps=1e-6)
        axis = F.normalize(fg - bg, dim=0, eps=1e-6)
        frozen = F.normalize(self.frozen_visual_task_axis.to(device), dim=0, eps=1e-6)
        # Axis orientation is arbitrary mathematically but not for margin
        # interpretation; keep it aligned with the offline visual axis.
        if torch.dot(axis, frozen) < 0:
            axis = -axis
        self._adaptive_axis_stats = {
            'intraorth_adaptive_axis_cos_frozen': torch.dot(axis, frozen).detach(),
            'intraorth_adaptive_fg_bg_cos': torch.dot(fg, bg).detach(),
            'intraorth_adaptive_axis_updates': self.adaptive_axis_update_count.detach().float(),
            'intraorth_adaptive_fg_count': self.adaptive_fg_proto_count.detach(),
            'intraorth_adaptive_bg_count': self.adaptive_bg_proto_count.detach(),
        }
        return axis


"""SLIP-RS detector seam for source-only TRAIN leave-group-out anchors."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import CLIP.clip as clip

from mmdet.models.builder import DETECTORS

from .prototype_source_group_readout_head import (
    GLOBAL_MERGED_GROUP_IDS,
    GLOBAL_RAW_TO_MERGED_GROUP,
    SourceGroupEvenReadoutBBoxHead,
    map_raw_domain_ids_to_source_groups,
)
from .slip_rs import SLIP_RS


@DETECTORS.register_module()
class SLIPRSSourceGroups(SLIP_RS):
    """Existing detector with fold-local source-group text anchors.

    The detector still exposes the fixed raw domain semantics externally:
    raw IDs ``0..4`` map to global merged IDs ``[0,0,1,2,3]``.  DoSL domain
    tensors are then compacted to the present source groups; a held-out raw
    ID maps to ``-1`` and never aliases a source group or gets tokenized.
    """

    @staticmethod
    def _source_head(module):
        head = getattr(getattr(module, 'roi_head', None), 'bbox_head', None)
        if not isinstance(head, SourceGroupEvenReadoutBBoxHead):
            raise TypeError(
                'SLIPRSSourceGroups requires SourceGroupEvenReadoutBBoxHead')
        return head

    def _validate_source_training_domains(self, gt_domains):
        """Reject missing/held-out raw domains before they reach any loss."""

        head = self._source_head(self)
        if not getattr(head, 'use_dosl', False):
            return
        if gt_domains is None:
            raise ValueError('source-group training requires gt_domains')
        source_ids = head.group_ids
        for image_id, domains in enumerate(gt_domains):
            values = torch.as_tensor(domains).view(-1)
            if values.numel() == 0:
                continue
            mapped = map_raw_domain_ids_to_source_groups(values, source_ids)
            if bool((mapped < 0).any()):
                raise ValueError(
                    f'image {image_id} has invalid or held-out raw domain IDs')

    def forward_train(self, *args, **kwargs):
        # This is a fail-closed input guard only; all detector/training
        # behavior remains inherited from SLIP_RS.
        self._validate_source_training_domains(kwargs.get('gt_domains'))
        return super().forward_train(*args, **kwargs)

    @torch.no_grad()
    def extract_dosl_text_anchors(self, device=None):
        """Tokenize generic/background plus present source-group prompts only."""

        bbox_head = self._source_head(self)
        if not getattr(bbox_head, 'use_dosl', False):
            return None

        generic_prompt = getattr(bbox_head, 'dosl_generic_prompt', None)
        group_prompts = list(getattr(bbox_head, 'dosl_group_prompts', None) or [])
        source_ids = bbox_head.group_ids
        if not generic_prompt:
            raise ValueError('source-group DoSL requires a generic prompt')
        if len(group_prompts) != len(GLOBAL_MERGED_GROUP_IDS):
            raise ValueError(
                'dosl_group_prompts must use the four global merged groups')
        source_prompts = [group_prompts[group_id] for group_id in source_ids]
        if any('freight' in str(prompt).lower() for prompt in source_prompts):
            raise ValueError('held-out freight prompts are forbidden')
        prompts = [generic_prompt] + source_prompts + ['background']

        can_cache = not any(
            parameter.requires_grad for parameter in self.text_encoder.parameters())
        cache_key = ('source-groups', str(device), tuple(source_ids), tuple(prompts))
        if can_cache and cache_key in self._dosl_text_anchor_cache:
            return self._dosl_text_anchor_cache[cache_key]

        text = clip.tokenize(prompts).to(device)
        text_embeddings = self.text_encoder(text).float()
        text_embeddings = F.normalize(text_embeddings, dim=-1, eps=1e-6)
        generic = text_embeddings[0]
        domain = text_embeddings[1:-1]
        background = text_embeddings[-1]

        raw_to_global = torch.tensor(
            GLOBAL_RAW_TO_MERGED_GROUP, device=domain.device, dtype=torch.long)
        raw_to_source = map_raw_domain_ids_to_source_groups(
            torch.arange(len(GLOBAL_RAW_TO_MERGED_GROUP),
                         device=domain.device, dtype=torch.long), source_ids)

        residual = domain - (domain @ generic).unsqueeze(-1) * generic.unsqueeze(0)
        anchors = dict(
            generic=generic,
            domain=domain,
            background=background,
            domain_residual_raw=residual,
            domain_residual=F.normalize(residual, dim=-1, eps=1e-6),
            # Existing losses consume this compact map.  Held-out entries are
            # explicit -1; they must never be clamped to source group zero.
            domain_group_map=raw_to_source,
            source_group_ids=torch.tensor(
                source_ids, device=domain.device, dtype=torch.long),
            raw_to_source_group_map=raw_to_source,
            raw_to_global_group_map=raw_to_global,
        )
        if can_cache:
            self._dosl_text_anchor_cache[cache_key] = anchors
        return anchors


# A descriptive alias for callers that use the underscore naming convention;
# configs should use the registered ``SLIPRSSourceGroups`` name above.
SLIP_RS_SourceGroups = SLIPRSSourceGroups


__all__ = [
    'SLIPRSSourceGroups',
    'SLIP_RS_SourceGroups',
    'map_raw_domain_ids_to_source_groups',
]

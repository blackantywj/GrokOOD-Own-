"""Sample shared/specific task channels, preserving the original RNG stream.

For each channel draw shared~Bernoulli(s) and owner~Categorical(q). All
subnetworks retain shared channels; otherwise only the owner retains it.
E[mask_k] = s + (1-s)*q_k, exactly the existing inference parameterization.
The straight-through derivative uses that probability, not two thresholds.
"""
import torch
import torch.nn.functional as F

from ..builder import HEADS
from .slip_rs_dmg_task_head import SLIP_RS_DMGTaskBBoxHead


@HEADS.register_module()
class SLIP_RS_DMGSampledTaskBBoxHead(SLIP_RS_DMGTaskBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Use the caller's fixed seed (3407 in the experiment), without
        # drawing from or reseeding the detector/data-augmentation RNG.
        generator = torch.Generator(device='cpu')
        generator.manual_seed(torch.initial_seed())
        self.register_buffer('dmg_sampling_rng_state', generator.get_state())
        self._active_dmg_mask = None
        self._last_dmg_sample_stats = {}

    def _sample_dmg_masks(self, device, dtype):
        probs = self._dmg_mask_probabilities(device, dtype)
        generator = torch.Generator(device='cpu')
        generator.set_state(self.dmg_sampling_rng_state.cpu())
        uniform = torch.rand((2, probs.size(1)), generator=generator)
        with torch.no_grad():
            self.dmg_sampling_rng_state.copy_(generator.get_state().to(
                self.dmg_sampling_rng_state.device))
        # Draw decisions in fp32 even when the detector uses mixed precision.
        # Cast the final mask only; avoid cumulative-probability fp16 rounding.
        uniform = uniform.to(device=device)
        shared = torch.sigmoid(self.dosl_shared_mask_logits.float()).to(device)
        q = torch.softmax(self.dosl_mask_logits.float().to(device), dim=0)
        shared_hard = (uniform[0] < shared).to(dtype)
        owner = (uniform[1].unsqueeze(0) >= q.cumsum(0)).sum(0).clamp_max(q.size(0) - 1)
        owner_hard = F.one_hot(owner, num_classes=q.size(0)).t().to(dtype)
        hard = shared_hard.unsqueeze(0) + (1 - shared_hard).unsqueeze(0) * owner_hard
        self._last_dmg_sample_stats = dict(
            dmg_sample_shared=shared_hard.float().mean().detach(),
            dmg_sample_capacity=hard.float().mean().detach(),
            dmg_sample_group_std=hard.float().std(0, unbiased=False).mean().detach())
        return probs + (hard - probs).detach()

    def _dmg_group_mask(self, roi_domain_labels, device, dtype):
        if not self.training:
            return super()._dmg_group_mask(roi_domain_labels, device, dtype)
        masks = self._active_dmg_mask
        if masks is None:
            masks = self._sample_dmg_masks(device, dtype)
        mean = masks.mean(0, keepdim=True)
        if roi_domain_labels is None:
            return mean
        labels = torch.as_tensor(roi_domain_labels, device=device, dtype=torch.long).view(-1)
        mapping = torch.as_tensor(self.dosl_domain_group_map, device=device, dtype=torch.long)
        result = mean.expand(labels.numel(), -1).clone()
        valid = (labels >= 0) & (labels < mapping.numel())
        if valid.any():
            groups = mapping[labels[valid]]
            if ((groups < 0) | (groups >= masks.size(0))).any():
                raise ValueError('Invalid fine-group mask assignment')
            result[valid] = masks[groups]
        return result

    def forward(self, x, cls_text_embedding_list, rois,
                dosl_text_anchors=None, roi_domain_labels=None):
        # The inherited shared/auxiliary computations must observe one draw,
        # not consume two independent masks in one detector forward.
        if not self.training:
            return super().forward(x, cls_text_embedding_list, rois,
                                   dosl_text_anchors, roi_domain_labels)
        self._active_dmg_mask = self._sample_dmg_masks(x.device, x.dtype)
        try:
            return super().forward(x, cls_text_embedding_list, rois,
                                   dosl_text_anchors, roi_domain_labels)
        finally:
            self._active_dmg_mask = None

    def loss_dosl(self, *args, **kwargs):
        losses = super().loss_dosl(*args, **kwargs)
        losses.update(self._last_dmg_sample_stats)
        return losses

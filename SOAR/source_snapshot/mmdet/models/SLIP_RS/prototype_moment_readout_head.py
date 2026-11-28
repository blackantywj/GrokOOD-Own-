"""Anchored trainable PSD foreground/background evidence in private RoI space.

No new loss, gating, or IntraOrth target. Parameters (not empirical moving buffers)
are averaged by the unchanged Polyak hook. Initial predictions and input
Jacobians equal the reference, while the moment factors receive gradients.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from mmdet.models.builder import HEADS
from .prototype_even_readout_head import PrototypeEvenReadoutBBoxHead


class AnchoredDirectionalMoments(nn.Module):
    def __init__(self, factors):
        super().__init__()
        factors = torch.as_tensor(factors, dtype=torch.float32).clone()
        if (factors.ndim != 3 or factors.shape[0] != 2 or
                factors.shape[1] != factors.shape[2] or
                not torch.isfinite(factors).all() or
                (factors.square().sum((1, 2)) <= 0).any()):
            raise ValueError('Two finite nonzero square PSD factors are required')
        self.factors = nn.Parameter(factors)
        self.register_buffer('initial_factors', factors.clone())

    @staticmethod
    def normalized_factors(factors, basis):
        projected = factors - basis @ (basis.T @ factors)
        return projected / projected.square().sum((1, 2)).clamp_min(1e-12).sqrt()[:, None, None]

    @staticmethod
    def scores(residual, factors, basis):
        # Each FF^T / trace(FF^T) is PSD with trace one in the private space.
        projected = AnchoredDirectionalMoments.normalized_factors(factors, basis)
        v = F.normalize(residual, dim=-1, eps=1e-12)
        energies = (v.unsqueeze(0) @ projected).square().sum(-1)
        return energies[0] - energies[1]

    def forward(self, private, basis):
        with torch.autocast(device_type=private.device.type, enabled=False):
            x, u = private.float(), basis.float()
            residual = x - (x @ u) @ u.T
            v = F.normalize(residual, dim=-1, eps=1e-12).unsqueeze(0)
            f = self.normalized_factors(self.factors.float(), u)
            f0 = self.normalized_factors(self.initial_factors.float(), u)
            # Difference of squares in factored form: no subtraction of two
            # separately accumulated input gradients at the identity point.
            change = ((v @ (f-f0)) * (v @ (f+f0))).sum(-1)
            current = (v @ f).square().sum(-1)
            initial = (v @ f0).square().sum(-1)
            return change[0]-change[1], current[0]-current[1], initial[0]-initial[1]


@HEADS.register_module()
class PrototypeMomentReadoutBBoxHead(PrototypeEvenReadoutBBoxHead):
    def __init__(self, *args, private_moment_bank_path, **kwargs):
        super().__init__(*args, **kwargs)
        with np.load(private_moment_bank_path, allow_pickle=False) as bank:
            if (str(bank['stage']) != 'initial' or
                    str(bank['split']) != 'train only' or
                    bank['group_map'].tolist() != [0, 0, 1, 2, 3] or
                    bank['factors'].shape != (2, self.fc_cls.out_features, self.fc_cls.out_features)):
                raise ValueError('Only initialization train-only directional moments allowed')
            self.private_moments = AnchoredDirectionalMoments(bank['factors'])

    def _compose(self, module, inputs, private):
        base = super()._compose(module, inputs, private)
        if base is None:
            return
        result = self._add_moment(private, base)
        if self._intraorth_observation is not None:
            # Same factual values, same common/upstream-only IntraOrth derivative.
            self._intraorth_observation = result.detach() + (
                self._intraorth_observation-self._intraorth_observation.detach())
        return result

    def _add_moment(self, private, base):
        with torch.autocast(device_type=private.device.type, enabled=False):
            delta, current, initial = self.private_moments(private, self.dual_basis)
            axis = F.normalize(self.frozen_visual_task_axis.float(), dim=0)
            correction = base.float().norm(dim=-1, keepdim=True) * delta[:, None] * axis
            self._dual_stats.update(
                proto_moment_delta_abs=delta.detach().abs().mean(),
                proto_moment_current_abs=current.detach().abs().mean(),
                proto_moment_initial_abs=initial.detach().abs().mean(),
                proto_moment_relative_change=(correction.norm()/base.float().norm().clamp_min(1e-12)).detach(),
                proto_moment_factor_drift=(self.private_moments.factors.detach()-self.private_moments.initial_factors).norm())
        return base + correction.to(base.dtype)

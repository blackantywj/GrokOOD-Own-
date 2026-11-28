"""Retain group-contrast individuality through a learned private task readout.

The basis is fitted only from frozen-initialization training GT features.
It is not a new IntraOrth axis and does not alter the common/private decomposition.
"""
import json
from pathlib import Path
import torch
from torch import nn
from mmdet.models.builder import HEADS
from .prototype_common_upstream_head import PrototypeCommonUpstreamBBoxHead
from .prototype_dual_output_head import PrototypeDualOutputBBoxHead


@HEADS.register_module()
class PrototypeGroupReadoutBBoxHead(PrototypeCommonUpstreamBBoxHead):
    def __init__(self, *args, private_group_basis_path, **kwargs):
        super().__init__(*args, **kwargs)
        bank = json.loads(Path(private_group_basis_path).read_text())
        q = torch.tensor(bank['basis'], dtype=torch.float32)
        u = torch.tensor(bank['task_basis'], dtype=torch.float32)
        means = torch.tensor(bank['group_means'], dtype=torch.float64)
        rank = int(bank['rank'])
        if (bank['group_map'] != [0, 0, 1, 2, 3] or
                bank['group_ids'] != [0, 1, 2, 3] or not 0 < rank <= 3 or
                q.shape != (self.fc_cls.out_features, rank) or
                u.shape != (self.fc_cls.out_features, 4) or
                means.shape != (4, self.fc_cls.out_features) or not torch.isfinite(means).all()):
            raise ValueError('Requires the training-only merged car/van/truck/bus contrast bank')
        if (not torch.isfinite(q).all() or not torch.isfinite(u).all() or
                not torch.allclose(q.T@q, torch.eye(rank), atol=1e-5, rtol=1e-5) or
                not torch.allclose(u.T@u, torch.eye(4), atol=1e-5, rtol=1e-5) or
                float((u.T@q).norm()) >= 1e-5):
            raise ValueError('Private contrast basis must be orthonormal and outside the task plane')
        self.register_buffer('private_group_basis', q)
        self.register_buffer('private_group_task_basis', u)
        self.register_buffer('private_group_means', means)
        # Replacement happens before optimizer construction; no RNG draw.
        self.private_task_readout = nn.Parameter(torch.zeros(4, rank))

    @torch.no_grad()
    def _prepare(self, texts):
        already_ready = bool(self.dual_ready)
        super()._prepare(texts)
        if not already_ready:
            # Frozen extraction is FP32; the original detector uses AMP text
            # arithmetic. Reproject the SAME offline contrasts into the actual
            # frozen prompt span once, rather than loosening orthogonality.
            with torch.autocast(device_type=self.dual_basis.device.type, enabled=False):
                u = torch.linalg.qr(self.dual_basis.double(), mode='reduced').Q
                means = self.private_group_means.double()
                contrast = (means-means.mean(0)).T
                residual = contrast-u@(u.T@contrast)
                rank = self.private_group_basis.shape[1]
                if int(torch.linalg.matrix_rank(residual)) != rank:
                    raise ValueError('Runtime private contrast rank differs from offline bank')
                q = torch.linalg.svd(residual, full_matrices=False).U[:, :rank]
                pivots = q.abs().argmax(0)
                q *= torch.sign(q[pivots, torch.arange(rank, device=q.device)])[None]
                if float((u.T@q).norm()) >= 1e-7:
                    raise ValueError('Could not construct orthogonal private coordinates')
                self.private_group_basis.copy_(q.float())

    def _compose(self, module, inputs, private):
        combined = PrototypeDualOutputBBoxHead._compose(self, module, inputs, private)
        if combined is None:
            return
        with torch.autocast(device_type=private.device.type, enabled=False):
            residual = private.float()-self._project(private)
            coordinates = residual@self.private_group_basis.float()
            correction = (coordinates@self.private_task_readout.float().T)@self.dual_basis.float().T
            self._dual_stats['proto_private_readout_relative_change'] = (
                correction.norm()/combined.float().norm().clamp_min(1e-12)).detach()
            self._dual_stats['proto_private_readout_weight_norm'] = self.private_task_readout.detach().norm()
            self._dual_stats['proto_private_group_rank'] = combined.new_tensor(self.private_group_basis.shape[1])
            self._dual_stats['proto_private_group_energy_fraction'] = (
                coordinates.square().sum()/residual.square().sum().clamp_min(1e-12)).detach()
            self._dual_stats['proto_private_group_task_overlap'] = (
                self.dual_basis.float().T@self.private_group_basis.float()).norm().detach()
        result = combined+correction.to(combined.dtype)
        if self._intraorth_observation is not None:
            self._intraorth_observation = result.detach()+(
                self._intraorth_observation-self._intraorth_observation.detach())
        return result

"""The paired-axis binary method with a dataset-defined fine taxonomy."""
import json
from pathlib import Path
import torch
from torch import nn
from mmdet.models.builder import HEADS
from .prototype_common_upstream_head import PrototypeCommonUpstreamBBoxHead
from .prototype_even_readout_head import PrototypeEvenReadoutBBoxHead


@HEADS.register_module()
class TransportEvenReadoutBBoxHead(PrototypeEvenReadoutBBoxHead):
    def __init__(self, *args, private_group_basis_path, **kwargs):
        # Retain the reference nonlinear encoders, gradient routing, task
        # plane, absolute private coordinates and zero-start readout.
        PrototypeCommonUpstreamBBoxHead.__init__(self, *args, **kwargs)
        bank = json.loads(Path(private_group_basis_path).read_text())
        q = torch.tensor(bank['basis'], dtype=torch.float32)
        u = torch.tensor(bank['task_basis'], dtype=torch.float32)
        means = torch.tensor(bank['group_means'], dtype=torch.float64)
        groups, rank, dim = len(self.dosl_group_prompts), bank['rank'], self.fc_cls.out_features
        if (bank['group_map'] != self.dosl_domain_group_map or
                bank['group_ids'] != list(range(groups)) or
                not 0 < rank <= groups - 1 or q.shape != (dim, rank) or
                u.shape != (dim, 4) or means.shape != (groups, dim)):
            raise ValueError('Training bank does not match the configured taxonomy')
        if (not all(torch.isfinite(x).all() for x in (q, u, means)) or
                not torch.allclose(q.T @ q, torch.eye(rank), atol=1e-5, rtol=1e-5) or
                not torch.allclose(u.T @ u, torch.eye(4), atol=1e-5, rtol=1e-5) or
                float((u.T @ q).norm()) >= 1e-5):
            raise ValueError('Invalid orthogonal private group bank')
        self.register_buffer('private_group_basis', q)
        self.register_buffer('private_group_task_basis', u)
        self.register_buffer('private_group_means', means)
        self.private_task_readout = nn.Parameter(torch.zeros(4, rank))
        self.preserve_missing_domains = True

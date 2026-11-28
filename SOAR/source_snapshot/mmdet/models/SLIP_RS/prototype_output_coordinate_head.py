"""Full-rank output coordinates; optional IntraOrth-only common parameter block."""
import torch
from torch import nn
from torch.nn import functional as F
from mmdet.models.builder import HEADS
from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead


class PrototypeOutputLinear(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.weight, self.bias = source.weight, source.bias
        self.in_features, self.out_features = source.in_features, source.out_features
        self.register_buffer('output_basis', torch.zeros(self.out_features, self.out_features))
        self.register_buffer('output_rank', torch.zeros((), dtype=torch.long))
        self.register_buffer('output_ready', torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def prepare(self, axis, positive, negative):
        if bool(self.output_ready):
            return
        with torch.autocast(device_type=self.weight.device.type, enabled=False):
            directions = [axis.double(), (positive+negative).double()]
            columns = []
            for source in directions:
                value = source.clone()
                for _ in range(2):
                    for u in columns:
                        value -= (u @ value)*u
                tol = torch.finfo(value.dtype).eps * self.out_features * source.norm().clamp_min(1)
                if value.norm() > tol:
                    columns.append(value/value.norm())
            if not columns:
                raise ValueError('The visual prototype span is empty')
            q = torch.linalg.qr(torch.stack(columns, dim=1), mode='complete').Q.float()
            self.output_basis.copy_(q)
            self.weight.copy_(q.t() @ self.weight.float())
            if self.bias is not None:
                self.bias.copy_(q.t() @ self.bias.float())
        self.output_rank.fill_(len(columns))
        self.output_ready.fill_(True)

    def effective_parameters(self):
        if not bool(self.output_ready):
            raise RuntimeError('Prepare output coordinates after checkpoint load')
        with torch.autocast(device_type=self.weight.device.type, enabled=False):
            q = self.output_basis.float()
            return q @ self.weight.float(), None if self.bias is None else q @ self.bias.float()

    def forward(self, feature):
        weight, bias = self.effective_parameters()
        return F.linear(feature, weight, bias)

    def common_observation(self, feature, factual):
        rank = int(self.output_rank)
        with torch.autocast(device_type=feature.device.type, enabled=False):
            coordinates = F.linear(feature.detach().float(),
                self.weight[:rank].float(),
                None if self.bias is None else self.bias[:rank].float())
            common = coordinates @ self.output_basis[:, :rank].float().t()
        # Exact factual forward with common-output-coordinate gradients only.
        # Feature detachment prevents shared MLP/FPN/backbone re-coupling.
        return factual.detach() + (common-common.detach()).to(factual.dtype)


@HEADS.register_module()
class PrototypeOutputCoordinateBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, *args, output_common_intraorth=False, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.dosl_intraorth_mode != 'instance_topquality_frozenvisualaxis_margin' or
                not self.frozen_visual_axis_ready.item() or
                not self.dosl_on_cls_embedding or self.num_shared_fcs <= 0 or
                self.dosl_gradient_scale != 1. or self.dosl_detach_input or
                self.dosl_detach_cls_for_dosl or self.dosl_feature_pcgrad or
                self.prototype_gradient_split is not None or
                self.dosl_coordinate_down is not None or
                self.use_object_style_norm or self.use_object_style_aux or
                self.use_visual_three_branch or self.dosl_use_dmg_masks):
            raise ValueError('Requires the factual fixed margin protocol')
        self.fc_cls = PrototypeOutputLinear(self.fc_cls)
        self.output_common_intraorth = bool(output_common_intraorth)
        self._output_coordinate_stats = {}

    def _prepare_output(self):
        self.fc_cls.prepare(self.frozen_visual_task_axis,
                            self.frozen_visual_pos_proto, self.frozen_visual_neg_proto)

    def _frozen_margin_intraorth_features(self, factual, intraorth):
        return intraorth

    def forward(self, *args, **kwargs):
        self._prepare_output()
        result = list(super().forward(*args, **kwargs))
        if self.training:
            q = self.fc_cls.output_basis[:, :int(self.fc_cls.output_rank)].float()
            if self.output_common_intraorth:
                result[3] = [self.fc_cls.common_observation(h, z)
                             for h, z in zip(result[9], result[3])]
            with torch.no_grad(), torch.autocast(device_type=q.device.type, enabled=False):
                z = torch.cat(result[2]).float()
                c = (z @ q) @ q.t()
                residual = z-c
                total = z.square().sum().clamp_min(1e-12)
                self._output_coordinate_stats = dict(
                    proto_output_rank=z.new_tensor(float(q.shape[1])),
                    proto_output_isolated=z.new_tensor(float(self.output_common_intraorth)),
                    proto_output_common_energy=c.square().sum()/total,
                    proto_output_private_energy=residual.square().sum()/total,
                    proto_output_orth_error=(c*residual).sum().abs()/total)
        return tuple(result)

    def forward_test(self, *args, **kwargs):
        self._prepare_output()
        return super().forward_test(*args, **kwargs)

    def loss(self, *args, **kwargs):
        result = super().loss(*args, **kwargs)
        result.update(self._output_coordinate_stats)
        return result

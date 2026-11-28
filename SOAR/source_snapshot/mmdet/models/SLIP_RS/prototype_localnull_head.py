"""Prototype-supported IntraOrth features locally orthogonal to bbox coordinates."""
import torch
from torch.nn import functional as F
from mmdet.models.builder import HEADS
from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead


@torch.no_grad()
def column_basis(matrix):
    """Numerical column space, using only the standard machine-rank cutoff."""
    if matrix.numel() == 0:
        return matrix[:, :0]
    u, s, _ = torch.linalg.svd(matrix, full_matrices=False)
    cutoff = s.max() * max(matrix.shape) * torch.finfo(matrix.dtype).eps
    return u[:, s > cutoff]


@torch.no_grad()
def localization_safe_prototype_basis(weight, regressor, axis, pos, neg):
    """Live readout pullbacks; numerical algebra in FP64 outside autocast."""
    with torch.autocast(device_type=weight.device.type, enabled=False):
        w, b = weight.detach().double(), regressor.detach().double()
        v = column_basis(b.t())
        directions = torch.stack((axis, pos + neg), dim=1).to(w)
        pullback = w.t() @ directions
        safe = pullback - v @ (v.t() @ pullback)
        # Reorthogonalize; avoid inventing a numerical direction when the
        # entire prototype pullback lies in the localization row space.
        safe = safe - v @ (v.t() @ safe)
        u, s, _ = torch.linalg.svd(safe, full_matrices=False)
        cutoff = pullback.norm() * max(pullback.shape) * torch.finfo(w.dtype).eps
        u = u[:, s > cutoff]
        return u.float(), v.float()


@HEADS.register_module()
class PrototypeLocalNullBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (not self.frozen_visual_axis_ready.item() or
                self.dosl_intraorth_mode != 'instance_topquality_frozenvisualaxis_margin' or
                not self.dosl_on_cls_embedding or self.num_shared_fcs <= 0 or
                self.dosl_gradient_scale != 1. or self.dosl_detach_input or
                self.dosl_detach_cls_for_dosl or self.dosl_feature_pcgrad or
                self.prototype_gradient_split is not None or
                self.use_object_style_norm or self.use_object_style_aux or
                self.use_visual_three_branch or self.dosl_use_dmg_masks or
                self.dosl_coordinate_down is not None):
            raise ValueError('Requires unchanged factual detector and plain margin IntraOrth')
        self._localnull_stats = {}
        self._localnull_gradient_stats = {}
        self._localnull_basis = None

    def _frozen_margin_intraorth_features(self, factual, intraorth):
        return intraorth

    def forward(self, x, cls_text_embedding_list, rois, dosl_text_anchors=None,
                roi_domain_labels=None):
        result = list(super().forward(x, cls_text_embedding_list, rois,
            dosl_text_anchors, roi_domain_labels=roi_domain_labels))
        if not self.training:
            return tuple(result)
        u, v = localization_safe_prototype_basis(self.fc_cls.weight,
            self.fc_reg.weight, self.frozen_visual_task_axis,
            self.frozen_visual_pos_proto, self.frozen_visual_neg_proto)
        self._localnull_basis = u
        self._localnull_gradient_stats = {}
        with torch.autocast(device_type=x.device.type, enabled=False):
            self._localnull_stats = dict(
                proto_localnull_rank=x.new_tensor(float(u.shape[1]), dtype=torch.float32),
                proto_localnull_bbox_rank=x.new_tensor(float(v.shape[1]), dtype=torch.float32),
                proto_localnull_bbox_basis_leak=(v.t() @ u).norm().detach())
        common_energy, total_energy, reconstruction, orthogonal = [], [], [], []
        replacements = []
        # Shared outputs are slices of the original MLP tensor. No repeated
        # feature extraction or parameter forward hooks are required.
        for factual, h in zip(result[3], result[9]):
            with torch.autocast(device_type=h.device.type, enabled=False):
                value = h.float()
                common = (value @ u) @ u.t()
                private = value - common
                proxy = value.detach() + (common-common.detach())
                common_energy.append(common.detach().square().sum())
                total_energy.append(value.detach().square().sum())
                reconstruction.append((common+private-value).detach().square().sum())
                orthogonal.append((common*private).detach().sum())
            if proxy.requires_grad:
                def observe(gradient, basis=u, bbox_basis=v):
                    with torch.no_grad():
                        incoming = gradient.float()
                        outgoing = (incoming @ basis) @ basis.t()
                        stats = self._localnull_gradient_stats
                        for name, item in (
                            ('incoming_sq', incoming.square().sum()),
                            ('outgoing_sq', outgoing.square().sum()),
                            ('bbox_leak_sq', (outgoing @ bbox_basis).square().sum())):
                            stats[name] = stats.get(name, item.new_zeros(())) + item
                proxy.register_hook(observe)
            observed = F.linear(proxy.to(h.dtype), self.fc_cls.weight, self.fc_cls.bias)
            replacements.append(factual.detach() + (observed-observed.detach()).to(factual.dtype))
        result[3] = replacements
        if total_energy:
            total = torch.stack(total_energy).sum().clamp_min(1e-12)
            self._localnull_stats.update(
                proto_localnull_common_energy=torch.stack(common_energy).sum()/total,
                proto_localnull_reconstruction_error=torch.stack(reconstruction).sum().sqrt()/total.sqrt(),
                proto_localnull_orth_error=torch.stack(orthogonal).sum().abs()/total)
        return tuple(result)

    def loss(self, *args, **kwargs):
        result = super().loss(*args, **kwargs)
        result.update(self._localnull_stats)
        return result

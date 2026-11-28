"""Separate task/prototype coordinates from pretrained residual magnitude.

For a frozen orthonormal basis U spanning the two visual prototypes and the
two detector texts, c=Pz, r=(I-P)z, r0=(I-P)z0, P=UU^T. The classifier and
unchanged CON/IntraOrth observe c + ||r0|| r/||r||. The reference head is frozen,
but its input derivative stays live. At initialization z=z0 and the full
detector function and RoI-input Jacobian are preserved. Box regression uses
the factual shared MLP, without any projection.
"""
import copy

import torch
from torch.nn import functional as F

from mmdet.models.builder import HEADS
from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead


def preserve_residual_radius(student, reference, basis):
    """FP32 decomposition; zero residuals use the reference direction.

    No stop-gradient: the reference input still differentiates to the
    backbone. The numerical fallback is for a zero-length vector only,
    not an OOD gate, a margin, or a fitted threshold.
    """
    with torch.autocast(device_type=student.device.type, enabled=False):
        z, z0, u = student.float(), reference.float(), basis.float()
        common = (z @ u) @ u.T
        private = z-common
        private0 = z0-(z0 @ u) @ u.T
        radius = private.norm(dim=-1, keepdim=True)
        reference_radius = private0.norm(dim=-1, keepdim=True)
        numerical_eps = torch.finfo(z.dtype).eps * z.norm(
            dim=-1, keepdim=True).clamp_min(1.)
        ratio = reference_radius/radius.clamp_min(numerical_eps)
        # Stable exact identity for equal initial student/reference values.
        combined = z + private*(ratio-1.)
        degenerate = radius <= numerical_eps
        combined = torch.where(degenerate, common+private0, combined)
        retained = combined-common
        energy = z.square().sum().clamp_min(1e-12)
        reference_total = reference_radius.norm().clamp_min(1e-12)
        diagnostics = dict(
            proto_radius_common_energy=common.square().sum()/energy,
            proto_radius_private_energy=private.square().sum()/energy,
            proto_radius_orth_error=(common*private).sum().abs()/energy,
            proto_radius_reconstruction_error=(common+private-z).norm()/energy.sqrt(),
            proto_radius_retention_error=(retained.norm(dim=-1, keepdim=True)-
                                          reference_radius).norm()/reference_total,
            proto_radius_raw_to_reference=radius.norm()/reference_total,
            proto_radius_factual_relative_change=(combined-z).norm()/energy.sqrt(),
            proto_radius_degenerate_fraction=degenerate.float().mean())
    return combined.to(student.dtype), {k: v.detach() for k, v in diagnostics.items()}


@HEADS.register_module()
class PrototypeRadiusBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (not self.dosl_on_cls_embedding or self.num_shared_fcs <= 0 or
                self.use_object_style_norm or self.use_object_style_aux or
                self.use_visual_three_branch or self.dosl_use_dmg_masks or
                self.prototype_gradient_split is not None or
                self.dosl_coordinate_down is not None or
                not self.frozen_visual_axis_ready.item()):
            raise ValueError('Radius head requires the fixed, unmodified reference')
        if self.fc_cls.out_features <= 4:
            raise ValueError('Prototype/text plane needs a nonempty complement')
        # deepcopy consumes no RNG; lazy synchronization follows checkpoint load.
        self.reference_shared_fcs = copy.deepcopy(self.shared_fcs)
        self.reference_fc_cls = copy.deepcopy(self.fc_cls)
        self.reference_shared_fcs.requires_grad_(False)
        self.reference_fc_cls.requires_grad_(False)
        self.register_buffer('radius_reference_ready', torch.zeros((), dtype=torch.bool))
        self.register_buffer('radius_basis', torch.zeros(self.fc_cls.out_features, 4))
        self.register_buffer('radius_basis_ready', torch.zeros((), dtype=torch.bool))
        self.register_buffer('radius_texts', torch.zeros(2, self.fc_cls.out_features))
        self._radius_reference_embedding = None
        self._radius_stats = {}
        self.fc_cls.register_forward_hook(self._compose_embedding)

    @torch.no_grad()
    def _prepare(self, texts):
        if not texts or any(t.shape != self.radius_texts.shape for t in texts):
            raise ValueError('Expected the fixed vehicle/background text pair')
        normalized = [F.normalize(t.detach().float(), dim=-1) for t in texts]
        if any(not torch.allclose(t, normalized[0], atol=1e-6, rtol=1e-5)
               for t in normalized[1:]):
            raise ValueError('Per-image text changes are outside this fixed protocol')
        if self.radius_basis_ready.item():
            if not torch.allclose(self.radius_texts, normalized[0], atol=1e-6, rtol=1e-5):
                raise ValueError('Frozen task texts changed after basis construction')
        else:
            with torch.autocast(device_type=normalized[0].device.type, enabled=False):
                matrix = torch.stack((self.frozen_visual_task_axis.float(),
                    F.normalize((self.frozen_visual_pos_proto+
                                 self.frozen_visual_neg_proto).float(), dim=0),
                    normalized[0][0], normalized[0][1]), dim=1)
                if int(torch.linalg.matrix_rank(matrix)) != 4:
                    raise ValueError('The fixed four-vector prototype/text basis is degenerate')
                basis, _ = torch.linalg.qr(matrix, mode='reduced')
                self.radius_basis.copy_(basis)
                self.radius_texts.copy_(normalized[0])
                self.radius_basis_ready.fill_(True)
        if not self.radius_reference_ready.item():
            for original, copied in ((self.shared_fcs, self.reference_shared_fcs),
                                     (self.fc_cls, self.reference_fc_cls)):
                for source, target in zip(original.parameters(), copied.parameters()):
                    target.copy_(source)
            self.radius_reference_ready.fill_(True)

    def _begin(self, x, texts):
        self._prepare(texts)
        value = x.flatten(1)
        # No no_grad/detach: ordinary detector input calibration requires the
        # derivative of the frozen reference to the same current RoI feature.
        for layer in self.reference_shared_fcs:
            value = self.relu(layer(value))
        self._radius_reference_embedding = self.reference_fc_cls(value)

    def _compose_embedding(self, module, inputs, output):
        if self._radius_reference_embedding is None:
            return
        composed, self._radius_stats = preserve_residual_radius(
            output, self._radius_reference_embedding, self.radius_basis)
        self._radius_stats['proto_radius_basis_rank'] = output.new_tensor(4.)
        return composed

    def forward(self, x, cls_text_embedding_list, rois,
                dosl_text_anchors=None, roi_domain_labels=None):
        self._begin(x, cls_text_embedding_list)
        try:
            return super().forward(x, cls_text_embedding_list, rois,
                dosl_text_anchors, roi_domain_labels=roi_domain_labels)
        finally:
            self._radius_reference_embedding = None

    def forward_test(self, x, cls_text_embedding, rois, dosl_text_anchors=None):
        self._begin(x, [cls_text_embedding])
        try:
            return super().forward_test(x, cls_text_embedding, rois, dosl_text_anchors)
        finally:
            self._radius_reference_embedding = None

    def loss(self, *args, **kwargs):
        result = super().loss(*args, **kwargs)
        result.update(self._radius_stats)
        return result

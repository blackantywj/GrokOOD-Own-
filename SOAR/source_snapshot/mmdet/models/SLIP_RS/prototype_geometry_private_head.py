"""Original prototype coordinates plus decoded-crop private coordinates.

P projects onto the frozen visual-prototype/task-text span. With the SAME
trainable head phi on the original RoI X and decoded-crop RoI Y, use
z = P phi(X) + (I-P) phi(Y). Bbox regression still uses original X.
This preserves raw dot products with every task vector in P, but not
normalized scores: the private norm may change confidence and ranking.
There is no teacher head, gradient surrogate, new loss, or learned gate.
"""
import torch
from torch.nn import functional as F
from mmdet.models.builder import HEADS
from .prototype_box_aligned_head import PrototypeBoxAlignedBBoxHead


def geometry_private_composition(original, aligned, basis):
    if original.ndim != 2 or original.shape != aligned.shape:
        raise ValueError('Matching ND embeddings required')
    if basis.ndim != 2 or basis.shape[0] != original.shape[-1]:
        raise ValueError('Basis must span the embedding coordinates')
    with torch.autocast(device_type=original.device.type, enabled=False):
        # Keep doubles for analytic gradient tests; model AMP uses FP32.
        dtype = torch.float64 if original.dtype == torch.float64 else torch.float32
        a, b, u = original.to(dtype), aligned.to(dtype), basis.to(dtype)
        common = (a @ u) @ u.T
        private = b-(b @ u) @ u.T
        change = b-a
        private_change = change-(change @ u) @ u.T
        # Exact identity for equal crops, avoids subtracting/readding a mean.
        combined = a+private_change
        output = combined.to(original.dtype)
        energy = a.square().sum().clamp_min(1e-12)
        stats = dict(
            proto_geometry_common_energy=common.square().sum()/energy,
            proto_geometry_private_energy=private.square().sum()/energy,
            proto_geometry_orth_error=(common*private).sum().abs()/energy,
            proto_geometry_reconstruction_error=(combined-common-private).norm()/energy.sqrt(),
            proto_geometry_task_coordinate_error=(private_change @ u).norm()/energy.sqrt(),
            proto_geometry_output_task_error=((output.to(dtype)-a) @ u).norm()/energy.sqrt(),
            proto_geometry_relative_change=private_change.norm()/energy.sqrt(),
            proto_geometry_norm_ratio=combined.norm()/a.norm().clamp_min(1e-12))
    return output, {k:v.detach() for k,v in stats.items()}


@HEADS.register_module()
class PrototypeGeometryPrivateBBoxHead(PrototypeBoxAlignedBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.frozen_visual_axis_ready.item() or self.fc_cls.out_features <= 4:
            raise ValueError('A frozen visual axis and nonempty private complement are required')
        self.register_buffer('geometry_basis', torch.zeros(self.fc_cls.out_features, 4))
        self.register_buffer('geometry_texts', torch.zeros(2, self.fc_cls.out_features))
        self.register_buffer('geometry_basis_ready', torch.zeros((), dtype=torch.bool))
        self._geometry_aligned_embedding = None
        self._geometry_stats = {}
        self.fc_cls.register_forward_hook(self._compose_embedding)

    @torch.no_grad()
    def _prepare_geometry(self, texts):
        if not texts or any(t.shape != self.geometry_texts.shape for t in texts):
            raise ValueError('Expected the fixed vehicle/background task text pair')
        normalized = [F.normalize(t.detach().float(), dim=-1) for t in texts]
        if any(not torch.allclose(t, normalized[0], atol=1e-6, rtol=1e-5)
               for t in normalized[1:]):
            raise ValueError('Per-image task texts differ from the fixed protocol')
        if self.geometry_basis_ready.item():
            if not torch.allclose(self.geometry_texts, normalized[0], atol=1e-6, rtol=1e-5):
                raise ValueError('Task texts changed after fixed basis construction')
            return
        with torch.autocast(device_type=normalized[0].device.type, enabled=False):
            matrix = torch.stack((self.frozen_visual_task_axis.float(),
                F.normalize((self.frozen_visual_pos_proto+self.frozen_visual_neg_proto).float(), dim=0),
                normalized[0][0], normalized[0][1]), dim=1)
            if int(torch.linalg.matrix_rank(matrix)) != 4:
                raise ValueError('Fixed prototype/text span must have rank four')
            basis, _ = torch.linalg.qr(matrix, mode='reduced')
            self.geometry_basis.copy_(basis)
            self.geometry_texts.copy_(normalized[0])
            self.geometry_basis_ready.fill_(True)

    def _classifier_input(self, module, inputs):
        # Unlike candidate17/18, NEVER substitute the classifier's full input.
        return inputs

    def _begin(self, original):
        aligned = self._aligned_map
        if aligned is None or aligned.shape != original.shape or original.dim() != 4:
            raise ValueError('Matching original/decoded-box NCHW RoIs required')
        value = aligned.flatten(1)
        for layer in self.shared_fcs:
            value = self.relu(layer(value))
        # Bypass the output hook while computing the aligned view.
        self._geometry_aligned_embedding = F.linear(value, self.fc_cls.weight, self.fc_cls.bias)

    def _compose_embedding(self, module, inputs, output):
        if self._geometry_aligned_embedding is None:
            return None
        combined, self._geometry_stats = geometry_private_composition(
            output, self._geometry_aligned_embedding, self.geometry_basis)
        self._geometry_stats['proto_geometry_basis_rank'] = output.new_tensor(4.)
        return combined

    def clear_aligned_map(self):
        super().clear_aligned_map()
        self._geometry_aligned_embedding = None

    def forward(self, x, cls_text_embedding_list, rois,
                dosl_text_anchors=None, roi_domain_labels=None):
        try:
            self._prepare_geometry(cls_text_embedding_list)
            return super().forward(x, cls_text_embedding_list, rois,
                dosl_text_anchors, roi_domain_labels=roi_domain_labels)
        finally:
            self.clear_aligned_map()

    def forward_test(self, x, cls_text_embedding, rois, dosl_text_anchors=None):
        try:
            self._prepare_geometry([cls_text_embedding])
            return super().forward_test(x, cls_text_embedding, rois, dosl_text_anchors)
        finally:
            self.clear_aligned_map()

    def loss(self, *args, **kwargs):
        result = super().loss(*args, **kwargs)
        result.update(self._geometry_stats)
        return result

"""Two nonlinear RoI encoders with complementary output subspaces."""
import copy
import torch
from torch.nn import functional as F
from mmdet.models.builder import HEADS
from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead


@HEADS.register_module()
class PrototypeDualOutputBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if (self.dosl_intraorth_mode != 'instance_topquality_frozenvisualaxis_margin' or
                not self.frozen_visual_axis_ready.item() or not self.dosl_on_cls_embedding or
                self.num_shared_fcs <= 0 or self.prototype_gradient_split is not None or
                self.dosl_coordinate_down is not None or self.use_visual_three_branch or
                self.use_object_style_norm or self.use_object_style_aux or
                self.dosl_detach_input or self.dosl_feature_pcgrad):
            raise ValueError('Requires the fixed factual margin protocol')
        self.common_shared_fcs = copy.deepcopy(self.shared_fcs)
        self.common_fc_cls = copy.deepcopy(self.fc_cls)
        self.register_buffer('dual_basis', torch.zeros(self.fc_cls.out_features, 4))
        self.register_buffer('dual_ready', torch.zeros((), dtype=torch.bool))
        self.register_buffer('dual_texts', torch.zeros(2, self.fc_cls.out_features))
        self._common = self._intraorth_common = self._intraorth_observation = None
        self._dual_stats = {}
        self.fc_cls.register_forward_hook(self._compose)

    @torch.no_grad()
    def _prepare(self, texts):
        t = F.normalize(texts[0].detach().float(), dim=-1)
        if t.shape != self.dual_texts.shape or any(
                not torch.allclose(F.normalize(v.detach().float(), dim=-1), t)
                for v in texts[1:]):
            raise ValueError('Requires the fixed vehicle/background prompt pair')
        if self.dual_ready:
            if not torch.allclose(t, self.dual_texts, atol=1e-6, rtol=1e-5):
                raise ValueError('Task prompts changed')
            return
        with torch.autocast(device_type=t.device.type, enabled=False):
            matrix = torch.stack((self.frozen_visual_task_axis.double(),
                (self.frozen_visual_pos_proto+self.frozen_visual_neg_proto).double(),
                t[0].double(), t[1].double()), 1)
            if int(torch.linalg.matrix_rank(matrix)) != 4:
                raise ValueError('Task/prototype span must have rank four')
            self.dual_basis.copy_(torch.linalg.qr(matrix, mode='reduced').Q.float())
        for a,b in ((self.shared_fcs,self.common_shared_fcs),(self.fc_cls,self.common_fc_cls)):
            for source,target in zip(a.parameters(),b.parameters()):
                target.copy_(source)
        self.dual_texts.copy_(t)
        self.dual_ready.fill_(True)

    def _encode_common(self, x):
        h = x.flatten(1)
        for layer in self.common_shared_fcs:
            h = self.relu(layer(h))
        return self.common_fc_cls(h)

    def _project(self, z):
        with torch.autocast(device_type=z.device.type, enabled=False):
            return (z.float() @ self.dual_basis.float()) @ self.dual_basis.float().t()

    def _compose(self, module, inputs, private):
        if self._common is None:
            return
        # Exact initial identity when both encoders hold the loaded weights.
        with torch.autocast(device_type=private.device.type, enabled=False):
            combined = private.float()+self._project(self._common.float()-private.float())
            common = self._project(self._common)
            residual = private.float()-self._project(private)
            total = combined.square().sum().clamp_min(1e-12)
            self._dual_stats = dict(
                proto_dual_rank=total.new_tensor(4.),
                proto_dual_common_energy=(common.square().sum()/total).detach(),
                proto_dual_private_energy=(residual.square().sum()/total).detach(),
                proto_dual_orth_error=((common*residual).sum().abs()/total).detach(),
                proto_dual_encoder_difference=((self._common.float()-private.float()).norm()/private.float().norm().clamp_min(1e-12)).detach())
        combined = combined.to(private.dtype)
        if self._intraorth_common is not None:
            observation = self._project(self._intraorth_common)
            self._intraorth_observation = combined.detach()+(observation-observation.detach()).to(combined.dtype)
        return combined

    def _begin(self, x, texts, training):
        self._prepare(texts)
        self._common = self._encode_common(x)
        self._intraorth_common = self._encode_common(x.detach()) if training else None

    def _end(self):
        self._common = self._intraorth_common = self._intraorth_observation = None

    def _frozen_margin_intraorth_features(self, factual, intraorth):
        return intraorth

    def forward(self, x, cls_text_embedding_list, rois, dosl_text_anchors=None,
                roi_domain_labels=None):
        self._begin(x, cls_text_embedding_list, self.training)
        try:
            result = list(super().forward(x, cls_text_embedding_list, rois,
                dosl_text_anchors, roi_domain_labels=roi_domain_labels))
            if self.training:
                assert self._intraorth_observation is not None
                result[3] = [self._intraorth_observation[rois[:,0] == i]
                             for i in rois[:,0].unique().tolist()]
            return tuple(result)
        finally:
            self._end()

    def forward_test(self, x, cls_text_embedding, rois, dosl_text_anchors=None):
        self._begin(x, [cls_text_embedding], False)
        try:
            return super().forward_test(x, cls_text_embedding, rois, dosl_text_anchors)
        finally:
            self._end()

    def loss(self, *args, **kwargs):
        result = super().loss(*args, **kwargs)
        result.update(self._dual_stats)
        return result

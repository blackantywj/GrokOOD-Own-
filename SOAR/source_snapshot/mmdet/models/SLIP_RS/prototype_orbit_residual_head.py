"""Learn invariant common increments while retaining pretrained RoI residuals.

For an eight-view RoI-grid orbit, h = phi0(X) + mean(phi(gX)-phi0(gX)).
The initialized detector is preserved exactly. Only the learned increment,
not the complete classifier or image backbone, is orientation-invariant.
"""
import copy
import torch
from torch.nn import functional as F
from mmdet.models.builder import HEADS
from .prototype_orbit_head import PrototypeOrbitBBoxHead, orbit_views


@HEADS.register_module()
class PrototypeOrbitResidualBBoxHead(PrototypeOrbitBBoxHead):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reference_shared_fcs = copy.deepcopy(self.shared_fcs)
        self.reference_shared_fcs.requires_grad_(False)
        self.register_buffer('orbit_reference_ready', torch.zeros((), dtype=torch.bool))
        self._reference_orientations = None
        self._orbit_common = None
        self._orbit_combined = None
        self._orbit_auxiliary = None
        self._orbit_training = False
        self.fc_cls.register_forward_hook(self._auxiliary_output)

    @torch.no_grad()
    def _prepare_reference(self):
        if bool(self.orbit_reference_ready.item()):
            return
        # Synchronize AFTER pretrained checkpoint loading. Copy into existing
        # tensors and consume no RNG; the frozen copy is not Polyak-averaged.
        for source, target in zip(self.shared_fcs.parameters(),
                                  self.reference_shared_fcs.parameters()):
            target.copy_(source)
        self.orbit_reference_ready.fill_(True)

    def _begin(self, x):
        self._prepare_reference()
        super()._begin(x)
        references = []
        for view in orbit_views(x):
            value = view.flatten(1)
            # Keep input derivatives for the ordinary detection objective.
            # Only the reference weights are frozen.
            for layer in self.reference_shared_fcs:
                value = self.relu(layer(value))
            references.append(value)
        self._reference_orientations = references

    def _prototype_input(self, module, inputs):
        if self._other_orientations is None:
            return inputs
        factual = inputs[0]
        with torch.autocast(device_type=factual.device.type, enabled=False):
            features = torch.stack([factual.float()] +
                                   [v.float() for v in self._other_orientations])
            reference = torch.stack([v.float() for v in self._reference_orientations])
            common = features.mean(dim=0)
            reference_common = reference.mean(dim=0)
            residual = reference[0] - reference_common
            increment = common - reference_common
            # Stable exact initialization identity, rather than c + (f0-c0).
            combined = reference[0] + increment
            total = reference[0].square().sum().clamp_min(1e-12)
            self._orbit_stats = dict(
                proto_orbit_increment_relative_norm=(increment.norm()/total.sqrt()).detach(),
                proto_orbit_reference_residual_energy=(residual.square().sum()/total).detach(),
                proto_orbit_reconstruction_error=(
                    (combined-common-residual).norm()/total.sqrt()).detach(),
                proto_orbit_factual_relative_change=(
                    (combined-factual.float()).norm()/factual.float().norm().clamp_min(1e-12)).detach())
        self._orbit_common = common
        self._orbit_combined = combined.to(factual.dtype)
        return (self._orbit_combined,) + inputs[1:]

    def _auxiliary_output(self, module, inputs, output):
        if not self._orbit_training or self._orbit_common is None:
            return
        # Same embedding value and full fc_cls-weight calibration gradient;
        # auxiliary feature derivatives pass through the learned common mean.
        observed = self._orbit_combined.detach() + (
            self._orbit_common-self._orbit_common.detach()).to(self._orbit_combined.dtype)
        proxy = F.linear(observed, module.weight, module.bias)
        self._orbit_auxiliary = output.detach() + (proxy-proxy.detach())

    def _end(self):
        self._reference_orientations = None
        self._other_orientations = None
        self._orbit_common = None
        self._orbit_combined = None
        self._orbit_auxiliary = None
        self._orbit_training = False

    def forward(self, x, cls_text_embedding_list, rois,
                dosl_text_anchors=None, roi_domain_labels=None):
        self._orbit_training = True
        try:
            result = list(super().forward(x, cls_text_embedding_list, rois,
                dosl_text_anchors, roi_domain_labels=roi_domain_labels))
            if self._orbit_auxiliary is None:
                raise RuntimeError('Common-increment auxiliary observation is missing')
            auxiliary = [self._orbit_auxiliary[rois[:, 0] == image_id]
                         for image_id in rois[:, 0].unique().tolist()]
            result[2] = auxiliary
            result[3] = auxiliary
            return tuple(result)
        finally:
            self._end()

    def forward_test(self, x, cls_text_embedding, rois, dosl_text_anchors=None):
        self._orbit_training = False
        try:
            return super().forward_test(x, cls_text_embedding, rois, dosl_text_anchors)
        finally:
            self._end()

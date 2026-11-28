"""Object-local spatial prototype and pretrained spatial-detail residual.

P averages only the 7x7 grid of ONE RoI, independently per channel.
Classification: phi0(X) + phi(PX) - phi0(PX).
Regression: phi(X). The auxiliary observation keeps the classifier value,
with an input Jacobian only through phi(PX).
"""
import torch
from mmdet.models.builder import HEADS
from .prototype_orbit_residual_head import PrototypeOrbitResidualBBoxHead


def spatial_prototype(x):
    if x.dim() != 4:
        raise ValueError('Spatial prototype expects an NCHW RoI feature map')
    common = x.mean(dim=(-2, -1), keepdim=True).expand_as(x)
    return common, x-common


@HEADS.register_module()
class PrototypeSpatialResidualBBoxHead(PrototypeOrbitResidualBBoxHead):
    def _begin(self, x):
        self._prepare_reference()
        with torch.autocast(device_type=x.device.type, enabled=False):
            common, residual = spatial_prototype(x.float())
            energy = x.float().square().sum().clamp_min(1e-12)
            self._spatial_stats = dict(
                proto_spatial_common_energy=(common.square().sum()/energy).detach(),
                proto_spatial_detail_energy=(residual.square().sum()/energy).detach(),
                proto_spatial_orth_error=((common*residual).sum().abs()/energy).detach(),
                proto_spatial_reconstruction_error=(
                    (common+residual-x.float()).norm()/energy.sqrt()).detach())
        common = common.to(x.dtype)
        learned = common.flatten(1)
        reference_common = common.flatten(1)
        reference_factual = x.flatten(1)
        for layer in self.shared_fcs:
            learned = self.relu(layer(learned))
        for layer in self.reference_shared_fcs:
            reference_common = self.relu(layer(reference_common))
            reference_factual = self.relu(layer(reference_factual))
        # Reuse the parent context lifecycle, NOT its eight-view transform.
        self._other_orientations = [learned]
        self._reference_orientations = [reference_factual, reference_common]

    def _prototype_input(self, module, inputs):
        if self._other_orientations is None:
            return inputs
        factual = inputs[0]
        with torch.autocast(device_type=factual.device.type, enabled=False):
            common = self._other_orientations[0].float()
            reference_factual, reference_common = [
                value.float() for value in self._reference_orientations]
            increment = common-reference_common
            residual = reference_factual-reference_common
            combined = reference_factual+increment
            energy = reference_factual.square().sum().clamp_min(1e-12)
            # The parent loss appends this diagnostic dictionary.
            self._orbit_stats = dict(self._spatial_stats,
                proto_spatial_increment_relative_norm=(increment.norm()/energy.sqrt()).detach(),
                proto_spatial_reference_residual_energy=(residual.square().sum()/energy).detach(),
                proto_spatial_head_reconstruction_error=(
                    (combined-common-residual).norm()/energy.sqrt()).detach(),
                proto_spatial_factual_relative_change=(
                    (combined-factual.float()).norm()/factual.float().norm().clamp_min(1e-12)).detach())
        self._orbit_common = common
        self._orbit_combined = combined.to(factual.dtype)
        return (self._orbit_combined,) + inputs[1:]

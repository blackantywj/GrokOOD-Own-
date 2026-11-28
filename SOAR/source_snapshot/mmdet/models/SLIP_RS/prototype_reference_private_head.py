"""Learn prototype/task increments while retaining the reference complement.

Compared with radius retention, retain the reference direction as well.
For the same student/reference and U, task-direction cosines are equal to
the radius model's cosines, but cross-object cosines and pair selection
need not be. This tests a representation change with the original IntraOrth
loss and mutual-nearest algorithm left intact.
"""
import torch
from mmdet.models.builder import HEADS
from .prototype_radius_head import PrototypeRadiusBBoxHead


def retain_reference_private(student, reference, basis):
    with torch.autocast(device_type=student.device.type, enabled=False):
        z, z0, u = student.float(), reference.float(), basis.float()
        common = (z @ u) @ u.T
        private = z-common
        private0 = z0-(z0 @ u) @ u.T
        # Exact initial identity without subtracting/re-adding a large mean.
        increment = ((z-z0) @ u) @ u.T
        combined = z0+increment
        retained = combined-(combined @ u) @ u.T
        energy = z.square().sum().clamp_min(1e-12)
        reference_total = private0.norm().clamp_min(1e-12)
        diagnostics = dict(
            proto_radius_common_energy=common.square().sum()/energy,
            proto_radius_private_energy=private.square().sum()/energy,
            proto_radius_orth_error=(common*private).sum().abs()/energy,
            proto_radius_reconstruction_error=(common+private-z).norm()/energy.sqrt(),
            proto_radius_retention_error=(retained.norm(dim=-1)-
                                          private0.norm(dim=-1)).norm()/reference_total,
            proto_radius_raw_to_reference=private.norm()/reference_total,
            proto_radius_factual_relative_change=(combined-z).norm()/energy.sqrt(),
            # There is no division by a per-object residual radius here.
            proto_radius_degenerate_fraction=z.new_zeros(()),
            proto_reference_private_error=(retained-private0).norm()/reference_total,
            proto_reference_increment_orth_error=(increment-(increment @ u) @ u.T).norm()/energy.sqrt(),
            proto_reference_increment_relative_norm=increment.norm()/energy.sqrt())
    return combined.to(student.dtype), {k:v.detach() for k,v in diagnostics.items()}


@HEADS.register_module()
class PrototypeReferencePrivateBBoxHead(PrototypeRadiusBBoxHead):
    def _compose_embedding(self, module, inputs, output):
        if self._radius_reference_embedding is None:
            return
        composed, self._radius_stats = retain_reference_private(
            output, self._radius_reference_embedding, self.radius_basis)
        self._radius_stats['proto_radius_basis_rank'] = output.new_tensor(4.)
        return composed

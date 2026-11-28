"""Learn the feature partition without moving IntraOrth's original visual targets.

Candidate36 differs from adaptive35 ONLY at the loss-target binding seam.
Forward, trainable parameters, CON and IntraOrth gradient routing are inherited.
adaptive_prototypes() describes partition geometry, NOT this head's IntraOrth axis.
"""
from mmdet.models.builder import HEADS
from .prototype_adaptive_partition_head import PrototypeAdaptivePartitionBBoxHead
from .prototype_even_readout_head import PrototypeEvenReadoutBBoxHead


@HEADS.register_module()
class PrototypePartitionFixedAxisBBoxHead(PrototypeAdaptivePartitionBBoxHead):
    def loss_dosl(self, *args, **kwargs):
        # Bypass only AdaptivePartition's temporary adaptive-anchor binding.
        # Keep the actual legacy loss, pairing, frozen RMS and weights intact.
        result = PrototypeEvenReadoutBBoxHead.loss_dosl(self, *args, **kwargs)
        result['intraorth_adaptive_axis_active'] = self.frozen_visual_task_axis.new_tensor(0.)
        result['intraorth_adaptive_axis_cos_initial'] = self.frozen_visual_task_axis.new_tensor(1.)
        return result

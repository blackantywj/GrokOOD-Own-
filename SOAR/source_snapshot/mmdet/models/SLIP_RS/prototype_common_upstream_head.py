"""Common-path IntraOrth updates the visual input, but not private RoI parameters.

This is a one-seam ablation of PrototypePrivateReadoutBBoxHead. The shared
backbone is not isolated: its updates may also change private activations.
No forward function, loss, parameter count or initialization is changed.
"""
from mmdet.models.builder import HEADS
from .prototype_private_readout_head import PrototypePrivateReadoutBBoxHead


@HEADS.register_module()
class PrototypeCommonUpstreamBBoxHead(PrototypePrivateReadoutBBoxHead):
    def _begin(self, x, texts, training):
        self._prepare(texts)
        self._common = self._encode_common(x)
        self._intraorth_common = self._common if training else None

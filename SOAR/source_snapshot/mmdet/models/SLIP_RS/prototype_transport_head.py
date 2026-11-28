"""Norm-preserving prototype-guided transport inside the factual embedding.

No new score branch or moving prototype buffer. The zero-initialized Cayley
map rotates the fused common/private representation; equivalently its transpose
transports the fixed task prototypes/axes in the pre-transport coordinates.
Ordinary task/CON gradients learn the map. IntraOrth observes the transformed value
with its established common-encoder gradient route, not map-parameter gradients.
"""
import torch
from torch import nn
from mmdet.models.builder import HEADS
from .prototype_even_readout_head import PrototypeEvenReadoutBBoxHead


def cayley_transport(x, basis, parameter):
    """Apply R=(I-K/2)^-1(I+K/2), K=VU^T-UV^T, to row vectors.

    V=(I-UU^T)A; U is the existing orthonormal prototype/task basis. Woodbury
    reduces the solve from D by D to 2r by 2r, without dropping any terms.
    This helper preserves dtype (double for algebra tests, FP32 at runtime).
    """
    u=basis
    v=parameter-u@(u.T@parameter)
    z=torch.cat((v,u),dim=1)
    rank=u.shape[1]
    eye=torch.eye(rank,device=x.device,dtype=x.dtype)
    zero=torch.zeros_like(eye)
    h=.5*torch.cat((torch.cat((zero,eye),dim=1),
                    torch.cat((-eye,zero),dim=1)),dim=0)
    small=torch.eye(2*rank,device=x.device,dtype=x.dtype)-h@(z.T@z)
    m=torch.linalg.solve(small,h)
    return x+2*((x@z)@m.T)@z.T


@HEADS.register_module()
class PrototypeTransportBBoxHead(PrototypeEvenReadoutBBoxHead):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        # No random draws; all optimizer/Polyak registration happens normally.
        self.prototype_transport=nn.Parameter(torch.zeros(self.fc_cls.out_features,4))

    def _transport(self,feature,detach_parameter=False):
        with torch.autocast(device_type=feature.device.type,enabled=False):
            parameter=self.prototype_transport.detach() if detach_parameter else self.prototype_transport
            return cayley_transport(feature.float(),self.dual_basis.float(),parameter.float())

    def _compose(self,module,inputs,private):
        factual=super()._compose(module,inputs,private)
        if factual is None:
            return
        rotated=self._transport(factual)
        result=rotated.to(factual.dtype)
        if self._intraorth_observation is not None:
            observation=self._transport(self._intraorth_observation,detach_parameter=True).to(factual.dtype)
            self._intraorth_observation=result.detach()+(observation-observation.detach())
        with torch.no_grad(),torch.autocast(device_type=private.device.type,enabled=False):
            f=factual.float()
            norm=f.norm(dim=-1).clamp_min(1e-6)
            self._dual_stats.update(
                proto_transport_weight_norm=self.prototype_transport.detach().norm(),
                proto_transport_relative_change=(rotated-f).norm()/f.norm().clamp_min(1e-6),
                proto_transport_norm_relative_error=((rotated.norm(dim=-1)-f.norm(dim=-1)).abs()/norm).max(),
                proto_transport_cast_relative_error=(result.float()-rotated).norm()/f.norm().clamp_min(1e-6))
        return result

    @torch.no_grad()
    def transported_prototypes(self):
        """Effective anchors in the pre-transport frame; never update buffers.

        R(A)^T=R(-A). These are learned transports, NOT new empirical means.
        """
        if not self.dual_ready:
            raise RuntimeError('Prepare runtime task basis before observation')
        anchors=torch.stack((self.frozen_visual_pos_proto,self.frozen_visual_neg_proto,
                             self.frozen_visual_task_axis))
        with torch.autocast(device_type=anchors.device.type,enabled=False):
            return cayley_transport(anchors.float(),self.dual_basis.float(),-self.prototype_transport.float())

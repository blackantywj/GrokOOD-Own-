"""Training-free counterexample: retained private direction vs task logits."""
import json
from datetime import datetime
from pathlib import Path
import sys
import torch
from torch.nn import functional as F


def main():
    torch.manual_seed(3407)
    # This controlled algebraic probe tests the same composition identity.
    # It does not purport to replay full-model test predictions.
    q = torch.linalg.qr(torch.randn(512,512,dtype=torch.float64)).Q
    u = q[:,:4]
    text = F.normalize(torch.randn(2,4,dtype=torch.float64) @ u.T,dim=-1)
    c = torch.randn(32,4,dtype=torch.float64) @ u.T
    coordinates = torch.randn(32,508,dtype=torch.float64)
    r = coordinates @ q[:,4:].T
    rotated = torch.roll(coordinates,shifts=1,dims=1) @ q[:,4:].T
    def logits(private):
        return F.normalize(c+private,dim=-1) @ text.T
    base, changed, scaled = logits(r),logits(rotated),logits(2*r)
    rotation_delta=float((base-changed).abs().max())
    radius_delta=float((base-scaled).abs().max())
    assert rotation_delta<1e-12 and radius_delta>1e-4
    result=dict(timestamp=datetime.now().astimezone().isoformat(),command=' '.join(sys.argv),
        scope='Algebraic counterfactual using a task-complete 4D common span; no dataset or AP evaluation.',
        private_direction_relative_change=float((r-rotated).norm()/r.norm()),
        private_rotation_logit_max_abs_change=rotation_delta,
        private_radius_logit_max_abs_change=radius_delta,
        conclusion='Private orientation is invisible to task logits at fixed common coordinates and private norm. Radial confidence and IntraOrth pair geometry remain possible routes.',
        limitation='Does not measure subclass information in actual RoIs or prove the cause of an AP change.')
    destination=Path('docs/private_readout_counterexample_20260927.json')
    with destination.open('x') as stream:
        json.dump(result,stream,indent=2)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()

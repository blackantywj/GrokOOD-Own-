"""Read-only CPU geometry of candidate23's fixed output common plane.

No data fitting, test labels, model updates, or assertion of causal AP effects.
Raw prompt projections are distinct from actual normalized-logit gradients.
"""
import contextlib
from datetime import datetime
import io
import json
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
from mmcv import Config
from mmdet.models.builder import TEXT_ENCODER
import mmdet.models
import clip


def energy_fraction(vectors, basis):
    return (vectors @ basis).square().sum(-1) / vectors.square().sum(-1).clamp_min(1e-30)


def main():
    config = Path('sliprs_configs/slip-rs_convnext-l_vehicle_freight_protosplit_control_polyak_e1_20260926.py')
    cfg = Config.fromfile(str(config))
    with contextlib.redirect_stdout(io.StringIO()):
        encoder = TEXT_ENCODER.build(cfg.model.text_encoder)
    raw = torch.load(cfg.load_from, map_location='cpu', weights_only=False, mmap=True)
    state = raw.get('state_dict', raw.get('model', raw))
    text_state = {k.removeprefix('text_encoder.'):v for k,v in state.items() if k.startswith('text_encoder.')}
    missing, unexpected = encoder.load_state_dict(text_state, strict=False)
    assert not missing
    encoder.eval()
    with torch.no_grad():
        text = F.normalize(encoder(clip.tokenize(['vehicle', 'background'])).float(), dim=-1).double()
    payload = torch.load(cfg.model.roi_head.bbox_head.dosl_visual_axis_path,
                         map_location='cpu', weights_only=False)
    axis, pos, neg = [F.normalize(payload[k].double(), dim=0) for k in ('axis','pos_proto','neg_proto')]
    basis = torch.linalg.qr(torch.stack((axis, pos+neg), 1), mode='reduced').Q
    directions = torch.cat((text, (text[0]-text[1])[None]), 0)
    fractions = energy_fraction(directions, basis)
    gradient_fractions = {}
    for name, z in (('positive_prototype', pos), ('negative_prototype', neg)):
        # Unit-vector logit tangent; original logit multiplier cancels in ratio.
        tangent = text - (text @ z)[:, None]*z
        gradient_fractions[name] = energy_fraction(tangent, basis).tolist()
    result = dict(timestamp=datetime.now().astimezone().isoformat(), command=' '.join(sys.argv),
        config=str(config.resolve()), checkpoint=cfg.load_from,
        axis_file=cfg.model.roi_head.bbox_head.dosl_visual_axis_path,
        source='Frozen initialization, CPU reconstructed text encoder, no dataset statistics.',
        rank=basis.shape[1], orthogonality_error=float((basis.T@basis-torch.eye(2)).norm()),
        common_squared_projection_fraction=dict(zip(('vehicle_text','background_text','vehicle_minus_background'),fractions.tolist())),
        common_logit_gradient_squared_fraction_at_prototypes=gradient_fractions,
        note='Prototype tangents are geometric reference points, NOT measured live RoI gradients. A small projection is not proof of the AP failure cause.',
        ignored_checkpoint_text_keys=len(unexpected))
    path = Path('docs/output_common_geometry_20260926.json')
    with path.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

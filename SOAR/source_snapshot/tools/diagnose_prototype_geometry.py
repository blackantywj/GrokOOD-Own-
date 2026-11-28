"""Read-only CPU reconstruction of the fixed text/prototype geometry."""
import contextlib
import io
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from mmcv import Config
from mmdet.models.builder import TEXT_ENCODER
import mmdet.models  # register the frozen encoder
import clip


def main():
    config_path = Path('sliprs_configs/slip-rs_convnext-l_vehicle_freight_protosplit_control_polyak_e1_20260926.py')
    cfg = Config.fromfile(str(config_path))
    with contextlib.redirect_stdout(io.StringIO()):
        encoder = TEXT_ENCODER.build(cfg.model.text_encoder)
    raw = torch.load(cfg.load_from, map_location='cpu', weights_only=False, mmap=True)
    state = raw.get('state_dict', raw.get('model', raw))
    text_state = {k.removeprefix('text_encoder.'): v for k, v in state.items()
                  if k.startswith('text_encoder.')}
    missing, unexpected = encoder.load_state_dict(text_state, strict=False)
    assert not missing, missing
    encoder.eval()
    prompts = ['vehicle', 'background', 'car', 'van', 'truck', 'bus']
    with torch.no_grad():
        texts = F.normalize(encoder(clip.tokenize(prompts)).float(), dim=-1)
    axis_path = cfg.model.roi_head.bbox_head.dosl_visual_axis_path
    payload = torch.load(axis_path, map_location='cpu', weights_only=False)
    a, p, n = [F.normalize(payload[key].float(), dim=0)
               for key in ('axis', 'pos_proto', 'neg_proto')]
    matrix = torch.stack((a, F.normalize(p+n, dim=0), texts[0], texts[1]), dim=1)
    basis, triangular = torch.linalg.qr(matrix, mode='reduced')
    coefficient = state['roi_head.bbox_head.logit_scale'].float().exp().item()
    report = dict(config=str(config_path), checkpoint=cfg.load_from,
        axis_file=str(axis_path), precision='CPU FP32, not a mixed-precision runtime capture',
        prompts=prompts, prompt_cosines=(texts@texts.T).tolist(),
        axis_text_cosines=(texts@a).tolist(), positive_text_cosines=(texts@p).tolist(),
        negative_text_cosines=(texts@n).tolist(),
        classifier_logit_multiplier=coefficient,
        joint_common_basis_singular_values=torch.linalg.svdvals(matrix).tolist(),
        joint_common_basis_rank=int(torch.linalg.matrix_rank(matrix)),
        joint_common_basis_orthogonality_error=float((basis.T@basis-torch.eye(4)).norm()),
        text_load_missing=missing, text_load_unexpected=unexpected)
    destination = Path('docs/prototype_geometry_20260926.json')
    destination.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k!='text_load_unexpected'}, indent=2))
    print('Saved:', destination)


if __name__ == '__main__':
    main()

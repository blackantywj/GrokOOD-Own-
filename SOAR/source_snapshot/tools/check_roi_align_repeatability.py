"""Synthetic isolated RoIAlign check; never a dataset or AP measurement.

Use only after the formal training process has ended, so the diagnostic
does not compete for CUDA execution or alter a live experiment's schedule.
The same tensors and upstream gradient are reused in every repetition.
"""
import hashlib
import json
from pathlib import Path

import torch
from mmcv import Config
from mmcv.ops import RoIAlign
from mmdet.apis.train import set_random_seed


def main():
    set_random_seed(3407, deterministic=True)
    cfg = Config.fromfile('sliprs_configs/slip-rs_convnext-l_vehicle_freight_protosplit_control_polyak_e1_20260926.py')
    specification = dict(cfg.model.roi_head.bbox_roi_extractor.roi_layer)
    specification.pop('type')
    # Spatial scale=1 is for these synthetic feature-coordinate RoIs.
    layer = RoIAlign(spatial_scale=1., **specification).cuda()
    feature = torch.randn(2, 8, 64, 64, device='cuda')
    lower = torch.rand(128, 2, device='cuda')*16.
    upper = lower+24.+torch.rand(128, 2, device='cuda')*16.
    rois = torch.cat(((torch.arange(128, device='cuda')%2).float()[:, None],
                      lower, upper), dim=1)
    upstream = torch.randn_like(layer(feature, rois))
    reports = {}
    # The current model uses mixed precision, so cover both common dtypes.
    for dtype in (torch.float32, torch.float16):
        fixed = feature.to(dtype)
        fixed_rois, fixed_upstream = rois.to(dtype), upstream.to(dtype)
        outputs, gradients = [], []
        for _ in range(10):
            x = fixed.detach().clone().requires_grad_(True)
            y = layer(x, fixed_rois)
            gradient, = torch.autograd.grad(y, x, fixed_upstream)
            torch.cuda.synchronize()
            outputs.append(y.detach())
            gradients.append(gradient.detach())
        first = gradients[0]
        reports[str(dtype)] = dict(
            forward_bitwise_equal=all(torch.equal(outputs[0], v) for v in outputs[1:]),
            backward_bitwise_equal=all(torch.equal(first, v) for v in gradients[1:]),
            comparisons=[dict(max_absolute_difference=float((v.float()-first.float()).abs().max()),
                different_element_fraction=float((v!=first).float().mean()),
                relative_l2_difference=float((v.float()-first.float()).norm()/first.float().norm()))
                for v in gradients[1:]],
            first_gradient_sha256=hashlib.sha256(first.cpu().numpy().tobytes()).hexdigest())
    result = dict(scope='synthetic operator repeats, not full-model reproducibility or AP noise',
        seed=3407, repetitions=10, torch_version=torch.__version__,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        roi_align_specification=specification, cuda_device=torch.cuda.get_device_name(),
        results=reports)
    destination = Path('docs/roi_align_repeatability_20260926.json')
    destination.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print('Saved:', destination)


if __name__ == '__main__':
    main()

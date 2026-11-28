"""Probe a known source of fixed-seed drift without changing training code."""
import argparse
import json
import importlib
from pathlib import Path
import time

import torch
from mmcv.ops import RoIAlign


def measure(op, x, rois, weights, repeat=5):
    grads = []
    output = None
    start = time.perf_counter()
    for _ in range(repeat):
        output = op(x, rois)
        grads.append(torch.autograd.grad((output * weights).sum(), x)[0])
    torch.cuda.synchronize()
    return output.detach(), grads[0], dict(
        elapsed_seconds=time.perf_counter() - start,
        backward_bitwise_equal=[torch.equal(g, grads[0]) for g in grads[1:]],
        backward_max_abs_diff=[float((g - grads[0]).abs().max()) for g in grads[1:]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--report', required=True)
    p.add_argument('--torchvision', action='store_true')
    p.add_argument('--clean-mmcv-ops-registry', action='store_true')
    args = p.parse_args()
    torch.manual_seed(3407)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    x = torch.randn(1, 4, 8, 8, device='cuda', requires_grad=True)
    rois = torch.tensor([[0, 0, 0, 28, 28]], device='cuda', dtype=torch.float32).repeat(32, 1)
    weights = torch.randn(32, 4, 7, 7, device='cuda')
    output, grad, stats = measure(RoIAlign((7, 7), .25, 0, aligned=True), x, rois, weights)
    report = dict(torch_version=torch.__version__, deterministic=True, mmcv=stats)
    if args.clean_mmcv_ops_registry:
        # MMCV's NPU compatibility import uses hasattr on every torch module,
        # including the lazy torch.ops namespace, then overwrites the result
        # with a Python function. torch.compile expects namespaces here.
        # Scope this repair to this diagnostic process; never edit the env.
        value = vars(torch.ops).get('_check_balance')
        if (getattr(value, '__module__', None) == 'mmcv.device.npu.data_parallel'
                and '_check_balance' in torch.ops._dir):
            torch.ops._dir.remove('_check_balance')
            report['removed_invalid_ops_registry_entry'] = '_check_balance'
    if args.torchvision:
        try:
            alt, alt_grad, alt_stats = measure(
                RoIAlign((7, 7), .25, 0, aligned=True, use_torchvision=True), x, rois, weights)
            report['torchvision_backend'] = 'compiled'
        except Exception as error:
            # Only a tiny diagnostic fixture: never enable eager adaptive
            # sampling on full detector tensors (its memory cost is high).
            report['torchvision_compile_error'] = repr(error)
            fn = importlib.import_module('torchvision.ops.roi_align')._roi_align.__wrapped__
            alt, alt_grad, alt_stats = measure(
                lambda features, boxes: fn(features, boxes, .25, 7, 7, 0, True),
                x, rois, weights)
            report['torchvision_backend'] = 'eager_tiny_fixture_only'
        report['torchvision'] = alt_stats
        report['forward_max_abs_difference'] = float((output - alt).abs().max())
        report['backward_max_abs_difference'] = float((grad - alt_grad).abs().max())
        torch.testing.assert_close(output, alt, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(grad, alt_grad, rtol=1e-4, atol=1e-4)
        assert all(alt_stats['backward_bitwise_equal'])
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()

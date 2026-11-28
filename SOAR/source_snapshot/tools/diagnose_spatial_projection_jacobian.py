"""A reproducible algebraic counterexample, NOT a detector performance test."""
import importlib.util
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('spatial_math',
    ROOT/'mmdet/models/SLIP_RS/prototype_saliency.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def example(epsilon):
    x = torch.ones(1, 2, 1, 2, requires_grad=True)
    q = torch.tensor([[[[1., 1.]], [[-1.+epsilon, -1.+2*epsilon]]]])
    upstream = torch.tensor([[[[1., -1.]], [[0., 0.]]]])
    common, residual, stats = module.visual_spatial_prototype(x, q)
    dynamic = torch.autograd.grad(common, x, grad_outputs=upstream)[0]
    with torch.no_grad():
        value = x.flatten(2)
        evidence = (x*q).sum(1).flatten(1).relu()
        norm = evidence.norm(dim=-1, keepdim=True)
        v = evidence/norm
        g = upstream.flatten(2)
        fixed = ((g*v[:, None]).sum(-1, keepdim=True)*v[:, None])
        # dC=dX vv^T+X dv v^T+Xv dv^T.
        gv = (g*v[:, None]).sum(-1, keepdim=True)
        xv = (value*v[:, None]).sum(-1, keepdim=True)
        dv = (value*gv+g*xv).sum(1)
        de = (dv-v*(dv*v).sum(-1, keepdim=True))/norm
        analytic = fixed+q.flatten(2)*de[:, None]
        torch.testing.assert_close(dynamic.flatten(2), analytic, atol=1e-3, rtol=1e-5)
        dynamic_projection = ((dynamic.flatten(2)*v[:, None]).sum(-1, keepdim=True)*v[:, None])
        leak = dynamic.flatten(2)-dynamic_projection
        assert fixed.norm() <= upstream.norm()+1e-6
    return dict(epsilon=epsilon, evidence_norm=float(norm),
        forward_orth_error=float(stats['proto_saliency_orth_error']),
        forward_reconstruction_error=float((common+residual-x).abs().max()),
        dynamic_gradient_ratio=float(dynamic.norm()/upstream.norm()),
        fixed_gradient_ratio=float(fixed.norm()/upstream.norm()),
        dynamic_private_gradient_norm=float(leak.norm()),
        analytic_max_error=float((analytic-dynamic.flatten(2)).abs().max()))


def main():
    torch.set_num_threads(1)
    rows = [example(eps) for eps in (.1, .01, .001, .0001)]
    assert rows[-1]['dynamic_gradient_ratio'] > 1000
    assert all(r['dynamic_private_gradient_norm'] > 0 for r in rows)
    report = dict(kind='synthetic mathematical counterexample', records=rows,
        interpretation=(
            'Forward C/R orthogonality does not imply orthogonal or norm-contracting '
            'auxiliary gradients when the unit spatial pattern v depends on X. '
            'Freezing v in a single forward produces G vv^T with norm no larger '
            'than G. This is a local Euclidean statement, not an AdamW-update or AP guarantee.'),
        limitation='These are constructed tensors, not evidence that real detector gradients diverge.')
    destination = ROOT/'docs/spatial_projection_jacobian_20260926.json'
    destination.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

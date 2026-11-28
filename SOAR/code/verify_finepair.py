"""Exercise the actual bbox-head IntraOrth forward/backward with known pair graphs."""
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from mmcv import Config
from mmdet.models.builder import build_head
from mmdet.models.SLIP_RS.finepair_reduction import finepair_mask, superclass_mean


def main():
    work = Path(__file__).resolve().parents[1]
    torch.manual_seed(3407)
    cfg = Config.fromfile(str(work / 'config.py'))
    head = build_head(cfg.model.roi_head.bbox_head)
    head.preserve_missing_domains = True
    head.frozen_visual_task_axis.zero_()
    head.frozen_visual_task_axis[0] = 1
    head.intraorth_support_margin_scale.fill_(1)
    head.intraorth_support_margin_scale_ready.fill_(True)
    head.intraorth_support_margin_scale_updates.fill_(1)
    anchors = dict(generic=F.normalize(torch.randn(512), dim=0),
                   background=F.normalize(torch.randn(512), dim=0),
                   domain=F.normalize(torch.randn(92, 512), dim=-1),
                   domain_residual=F.normalize(torch.randn(92, 512), dim=-1),
                   domain_group_map=torch.arange(92))

    def evaluate(x, domains, instances=None, quality=None):
        n = len(x)
        instances = torch.arange(n) if instances is None else instances
        quality = torch.ones(n) if quality is None else quality
        return head.loss_dosl([x], [torch.zeros(n, 4)],
                              [torch.zeros(n, dtype=torch.long)], [instances],
                              [domains], anchors, pos_iou_list=[quality])

    # Five disjoint nearest-neighbour pairs. Vehicle has 3 pairs over 3
    # subclasses, ship and plane each have 1 pair over 2 subclasses.
    x = torch.zeros(10, 512)
    for p, delta in enumerate((.2, .4, .6, .8, 1.)):
        x[2*p:2*p+2, p+1] = 1
        x[2*p+1, 0] = delta
    x.requires_grad_()
    domains = torch.tensor([0, 1, 0, 2, 0, 2, 10, 11, 58, 59])
    result = evaluate(x, domains)
    z = F.normalize(x, dim=-1)
    edge = (z[::2, 0] - z[1::2, 0]).square()
    vehicle = torch.stack([edge[:3].mean(), edge[0], edge[1:3].mean()]).mean()
    expected = (vehicle + edge[3] + edge[4]) / 3
    torch.testing.assert_close(result['dosl_intraorth_raw'], expected.detach())
    torch.testing.assert_close(result['loss_dosl_intraorth'], .1 * expected)
    actual_grad, = torch.autograd.grad(result['loss_dosl_intraorth'], x, retain_graph=True)
    expected_grad, = torch.autograd.grad(.1 * expected, x)
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-7, rtol=1e-5)
    assert result['intraorth_finepair_count'] == 5
    assert result['intraorth_finepair_active_subclasses'] == 7
    assert result['intraorth_finepair_active_superclasses'] == 3
    # A lower-quality duplicate proposal must neither change IntraOrth nor get its gradient.
    augmented = torch.cat([x.detach(), torch.randn(1, 512)]).requires_grad_()
    extra = evaluate(augmented, domains, torch.tensor(list(range(10)) + [0]),
                     torch.tensor([1.] * 10 + [.1]))
    torch.testing.assert_close(extra['loss_dosl_intraorth'], result['loss_dosl_intraorth'])
    grad, = torch.autograd.grad(extra['loss_dosl_intraorth'], augmented)
    assert not grad[-1].any()
    # Closer cross-superclass objects must not steal eligible within-super neighbours.
    cross = torch.zeros(4, 512)
    cross[:, 1] = 1
    cross[:, 0] = torch.tensor([0., .5, 0., .8])
    cross.requires_grad_()
    r = evaluate(cross, torch.tensor([0, 1, 10, 11]))
    assert r['intraorth_finepair_count'] == 2
    assert r['intraorth_finepair_cross_super_count'] == 0
    # Same-subclass-only, cross-superclass-only, and missing fine labels yield zero.
    for ids in ([0, 0], [0, 10], [-1, -1], [0, -1]):
        no_pair = evaluate(cross[:2], torch.tensor(ids))
        assert no_pair['loss_dosl_intraorth'].item() == 0
    m = finepair_mask(torch.tensor([-1, 0, 9, 10, 57, 58, 91, 92]))
    assert not m[0].any() and not m[-1].any()
    assert m[1, 2] and m[3, 4] and m[5, 6]
    assert not m[2, 3] and not m[4, 5]
    # Equal superclass weighting must not turn into a flat subclass mean.
    values = [torch.tensor(v) for v in (1., 3., 5., 9., 9.)]
    reduced = superclass_mean(values, [0, 1, 2, 10, 11], torch.tensor(0.))
    assert reduced.item() == 6.
    zero = x.sum() * 0
    torch.testing.assert_close(superclass_mean([], [], zero), zero)
    record = dict(status='passed', full_head_forward_backward=True,
                  expected_raw=float(expected), actual_raw=float(result['dosl_intraorth_raw']),
                  checks=['hierarchical reduction oracle', 'gradient oracle',
                          'top-quality proposal only', 'same-superclass mining before nearest selection',
                          'no-pair and missing-label zero loss', 'global ID boundaries',
                          'active superclass equal weighting', 'weight 0.1'])
    (work / 'finepair_tests.json').write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()

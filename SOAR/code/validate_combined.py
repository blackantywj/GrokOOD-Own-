"""CPU loss/gradient checks against the old control and an explicit row oracle."""
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from mmcv import Config
from three_balance import ThreeBalanceTransportSLIP
from sibling_ignore_no_query import SiblingIgnoreNoQueryTransportSLIP as VerifyThreeBalanceTransportSLIP

torch.manual_seed(3407)
major = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
fine = torch.tensor([0, 0, 1, 1, -1, 0, 0, 1, 0, 0, -1])
image = torch.arange(len(major)) // 2
original = [torch.randn(len(major), 512) for _ in range(3)]
rois = torch.zeros(len(major), 5)


def run(mode, old=False):
    features = [v.clone().requires_grad_() for v in original]
    stub = SimpleNamespace(
        branches=range(3), ablation=mode, contrastive_step=600,
        roi_contrastive_weight=.05, roi_contrastive_temperature=.1,
        roi_contrastive_balance_power=1.,
        _memory_bounded_embedding=lambda branch, x, r: features[branch])
    zero = features[0].sum()*0
    if old:
        result = ThreeBalanceTransportSLIP._ablation_loss(stub, None, rois, major, image, zero)
    else:
        result = VerifyThreeBalanceTransportSLIP._ablation_loss(stub, None, rois, major, image, zero, fine)
    loss = result['loss_roi_intersep_major_prototype']
    grads = torch.autograd.grad(loss, features)
    return loss.detach(), grads, result


def oracle(mode):
    features = [v.clone().requires_grad_() for v in original]
    heads, all_rows = [], []
    for branch in range(3):
        emb = F.normalize(features[branch], dim=-1)
        rows = []
        for q in torch.where(major == branch)[0].tolist():
            allowed = [k for k in range(len(major)) if image[k] != image[q]]
            if mode in ('sibling_ignore', 'sibling_ignore_no_query_balance'):
                allowed = [k for k in allowed if not (
                    major[k] == major[q] and fine[q] >= 0 and fine[k] >= 0 and fine[k] != fine[q])]
            positives = [k for k in allowed if major[k] == major[q]]
            negatives = [k for k in allowed if major[k] != major[q]]
            if not positives or not negatives:
                continue
            logits = emb[q] @ emb.T / .1
            counts = {c: sum(int(major[k]) == c for k in allowed) for c in range(3)}
            denominator = torch.logsumexp(torch.stack([
                logits[k] - torch.tensor(float(counts[int(major[k])])).log()
                for k in allowed]), 0)
            rows.append(denominator - logits[positives].mean())
        heads.append(torch.stack(rows).mean() if rows else features[branch].sum()*0)
        all_rows.extend(rows)
    raw = torch.stack(all_rows).mean() if mode in ('no_query_balance', 'sibling_ignore_no_query_balance') else torch.stack(heads).mean()
    loss = raw*.05
    return loss.detach(), torch.autograd.grad(loss, features)


results = {}
reference = run('three_balance', old=True)
control = run('three_balance')
assert torch.equal(reference[0], control[0])
assert all(torch.equal(a, b) for a, b in zip(reference[1], control[1]))
results['control_matches_previous_loss_and_gradients_exactly'] = True
for mode in ['three_balance', 'sibling_ignore', 'no_query_balance', 'sibling_ignore_no_query_balance']:
    actual = run(mode)
    expected = oracle(mode)
    torch.testing.assert_close(actual[0], expected[0], atol=1e-7, rtol=1e-5)
    for a, b in zip(actual[1], expected[1]):
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-5)
    results[mode] = dict(loss=float(actual[0]), oracle_loss=float(expected[0]),
                        loss_gradient_oracle='passed',
                        max_gradient_error=max(float((a-b).abs().max()) for a,b in zip(actual[1],expected[1])))
assert sum(float(v) for k,v in run('sibling_ignore')[2].items() if k.endswith('_sibling_ignored')) > 0
assert run('three_balance')[0] != run('no_query_balance')[0]

# Empty and no-positive batches must produce finite differentiable zero losses.
for mode in ['three_balance', 'sibling_ignore', 'no_query_balance', 'sibling_ignore_no_query_balance']:
    z = torch.zeros(1, requires_grad=True)
    stub = SimpleNamespace(branches=range(3), ablation=mode, contrastive_step=600,
        roi_contrastive_weight=.05, roi_contrastive_temperature=.1,
        roi_contrastive_balance_power=1.,
        _memory_bounded_embedding=lambda *args: z.expand(3,512))
    for n in [0, 3]:
        out = VerifyThreeBalanceTransportSLIP._ablation_loss(
            stub, None, torch.zeros(n,5), torch.arange(n), torch.zeros(n,dtype=torch.long), z.sum()*0, torch.arange(n))
        assert float(out['loss_roi_intersep_major_prototype']) == 0
        out['loss_roi_intersep_major_prototype'].backward()
results['empty_and_no_positive_cases'] = 'passed'
root = Path(__file__).resolve().parents[1]
for arm in json.loads((root/'manifest.json').read_text())['arms']:
    cfg = Config.fromfile(str(Path(arm['work_dir'])/'config.py'))
    assert cfg.model.ablation == arm['arm']
    assert cfg.model.type in ('VerifyThreeBalanceTransportSLIP', 'SiblingIgnoreNoQueryTransportSLIP')
    assert cfg.model.roi_contrastive_weight == .05
    assert cfg.data.samples_per_gpu == 4 and cfg.runner.max_epochs == 1
results['three_configs_load'] = 'passed'
(root/'validation_combined.json').write_text(json.dumps(results,indent=2)+'\n')
print(json.dumps(results,indent=2))

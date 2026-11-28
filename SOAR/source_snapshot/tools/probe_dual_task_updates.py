"""Read-only first-batch RoI-head update diagnostic; never optimizer.step.

Compares branch function-space tangents at fixed actual RoI inputs. This is
not a training result, nor a full-backbone/AMP-step prediction.
"""
import argparse
import json
from pathlib import Path
import runpy
import sys
import types

import torch
from torch.nn import functional as F
from mmcv import Config
from mmcv.runner import HOOKS, Hook
from probe_common_private_updates import adamw_delta
from smoke_prototype_split import SmokeComplete


@torch.no_grad()
def encoder_tangent(layers, records, directions):
    """Exact local FP32 linear/ReLU tangent, using actual forward masks."""
    tangent = None
    for index, layer in enumerate(layers):
        activation, mask = records[index]
        value = F.linear(activation.float(), directions[id(layer.weight)],
                         directions[id(layer.bias)])
        if tangent is not None:
            value += F.linear(tangent, layer.weight.detach().float())
        tangent = value if mask is None else value * mask
    return tangent


def metrics(value):
    return dict(norm=float(value.norm()), rms=float(value.square().mean().sqrt()))


@HOOKS.register_module()
class DualTaskUpdateProbe(Hook):
    def before_run(self, runner):
        self.head = head = runner.model.module.roi_head.bbox_head
        self.records = {'private': {}, 'common': {}}
        self.branches = dict(private=list(head.shared_fcs)+[head.fc_cls],
                             common=list(head.common_shared_fcs)+[head.common_fc_cls])
        self.handles = []
        for branch, layers in self.branches.items():
            for index, layer in enumerate(layers):
                def observe(module, inputs, output, b=branch, i=index,
                            final=index == len(layers)-1):
                    # fc_cls's existing composition hook has already run.
                    # Its input is still factual; do not infer its raw output
                    # from the composed value when computing private tangents.
                    self.records[b][i] = (inputs[0].detach().float(),
                        None if final else (output.detach() > 0).float())
                    if final and b == 'private':
                        self.composed = output.detach().float()
                self.handles.append(layer.register_forward_hook(observe))
        self.original = head.loss
        def observed(instance, *args, **kwargs):
            result = self.original(*args, **kwargs)
            self.task = result['loss_cls'] + result['loss_bbox']
            return result
        head.loss = types.MethodType(observed, head)

    def after_train_iter(self, runner):
        assert runner.iter == 0, 'First-batch-only observer'
        head = self.head
        params = [p for layers in self.branches.values() for layer in layers
                  for p in layer.parameters()] + [head.private_task_readout]
        assert all(p.grad is None for p in params)
        cpu_rng = torch.random.get_rng_state().clone()
        cuda_rng = torch.cuda.get_rng_state().clone()
        grads = torch.autograd.grad(self.task, params, retain_graph=True)
        assert all(torch.isfinite(g).all() for g in grads)
        groups = {id(p): group for group in runner.optimizer.param_groups
                  for p in group['params']}
        # This observer runs before AMP backward or the first optimizer step.
        assert all(not runner.optimizer.state.get(p, {}) for p in params)
        assert float(head.private_task_readout.norm()) == 0
        u = head.dual_basis.detach().float()
        project = lambda x: (x @ u) @ u.T
        raw_private = F.linear(self.records['private'][len(self.branches['private'])-1][0],
            head.fc_cls.weight.detach().float(), head.fc_cls.bias.detach().float())
        residual = raw_private-project(raw_private)
        anchored = type(head).__name__ == 'PrototypeAnchoredIncrementBBoxHead'
        reports = {}
        with torch.no_grad(), torch.autocast(device_type='cuda', enabled=False):
            for optimizer in ('sgd_unit', 'adamw_actual_lr'):
                directions = {id(p): (-g.float() if optimizer == 'sgd_unit' else
                    adamw_delta(p, g, {}, groups[id(p)])) for p, g in zip(params, grads)}
                private = encoder_tangent(self.branches['private'], self.records['private'], directions)
                common = project(encoder_tangent(self.branches['common'], self.records['common'], directions))
                private_output = private if anchored else private-project(private)
                readout = (residual @ directions[id(head.private_task_readout)].T) @ u.T
                total = private_output + common + readout
                n = self.composed.norm(dim=1, keepdim=True).clamp_min(1e-6)
                z = self.composed/n
                def score_tangent(t):
                    dz = (t-z*(z*t).sum(1,keepdim=True))/n
                    return head.logit_scale.detach().float().exp()*dz@head.dual_texts.float().T
                pv, cv = score_tangent(private_output), score_tangent(common)
                reports[optimizer] = dict(private_task_plane=metrics(project(private_output)),
                    common_task_plane=metrics(common), private_logits=metrics(pv),
                    common_logits=metrics(cv), readout_logits=metrics(score_tangent(readout)),
                    total_logits=metrics(score_tangent(total)),
                    private_common_logit_cos=float(F.cosine_similarity(pv.flatten(),cv.flatten(),dim=0)))
        assert torch.equal(cpu_rng, torch.random.get_rng_state())
        assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
        assert all(p.grad is None for p in params)
        result = dict(status='completed', head=type(head).__name__, seed=3407,
            deterministic=True, optimizer_steps=0, roi_count=len(self.composed),
            task_loss=float(self.task.detach()), reports=reports,
            losses={k: float(v) for k,v in runner.outputs['log_vars'].items()
                    if 'loss' in k or k in ('intraorth_support_pair_count','intraorth_support_margin_scale')},
            scope='Actual first train batch, detector cls+bbox gradients only, fixed RoI input, head-only tangent. CON/IntraOrth and backbone updates excluded. Adam uses actual LR/weight decay and empty initial moments; AMP overflow/step skips not simulated. Not AP causality.')
        path = Path(runner.work_dir)/'task_update_probe.json'
        with path.open('x') as f:
            json.dump(result, f, indent=2, allow_nan=False)
        for handle in self.handles:
            handle.remove()
        head.loss = self.original
        print(json.dumps(result, indent=2))
        raise SmokeComplete()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir', required=True)
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    output = Path(args.work_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg.work_dir = str(output)
    cfg.custom_hooks.append(dict(type='DualTaskUpdateProbe', priority='VERY_HIGH'))
    cfg.checkpoint_config = None
    snapshot = output/'probe_config.py'
    cfg.dump(str(snapshot))
    sys.argv = ['tools/train.py', str(snapshot), '--seed', '3407',
                '--deterministic', '--gpu-id', '0', '--no-validate']
    try:
        runpy.run_path('tools/train.py', run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Observer failed to stop before optimizer update')


if __name__ == '__main__':
    main()

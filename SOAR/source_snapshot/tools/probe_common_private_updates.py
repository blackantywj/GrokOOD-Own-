"""Diagnostic only: test feature-gradient isolation under shared MLP updates."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import runpy
import sys
import types
import torch
from torch.nn import functional as F
from mmcv import Config
from mmcv.runner import HOOKS, Hook
from smoke_prototype_split import SmokeComplete


@torch.no_grad()
def adamw_delta(parameter, gradient, state, group):
    """Next AdamW displacement; never mutate parameter, gradient or state."""
    if group.get('amsgrad', False) or group.get('maximize', False):
        raise ValueError('This observer supports the actual plain AdamW protocol')
    value, grad = parameter.detach().float(), gradient.detach().float()
    b1, b2 = group['betas']
    step = int(state.get('step', 0)) + 1
    old_m = state.get('exp_avg', torch.zeros_like(value))
    old_v = state.get('exp_avg_sq', torch.zeros_like(value))
    m = b1 * old_m + (1-b1) * grad
    v = b2 * old_v + (1-b2) * grad.square()
    denom = v.sqrt() / math.sqrt(1-b2**step) + group['eps']
    return -group['lr'] * group['weight_decay'] * value - group['lr']/(1-b1**step) * m/denom


@torch.no_grad()
def mlp_parameter_jvp(layer_records, parameters, directions):
    """Analytic shared-MLP tangent at observed activations and ReLU masks.

    Fixed RoI inputs. FP32 algebra with masks from the actual AMP forward.
    This excludes backbone and fc_cls/fc_reg parameter updates.
    """
    tangent = None
    with torch.autocast(device_type=parameters[0].device.type, enabled=False):
        for index, (activation, mask) in enumerate(layer_records):
            weight = parameters[2*index].detach().float()
            dw, db = [v.detach().float() for v in directions[2*index:2*index+2]]
            current = F.linear(activation.detach().float(), dw, db)
            if tangent is not None:
                current = current + F.linear(tangent, weight)
            tangent = current * mask
    return tangent


@torch.no_grad()
def fractions(value, common, bbox_basis):
    value = value.float()
    norm = value.norm()
    if norm == 0:
        return dict(norm=0., private_fraction=None, bbox_fraction=None)
    c = (value @ common) @ common.t()
    return dict(norm=float(norm),
                private_fraction=float((value-c).norm()/norm),
                bbox_fraction=float((value @ bbox_basis).norm()/norm))


@HOOKS.register_module()
class CommonPrivateUpdateProbe(Hook):
    def __init__(self):
        self.records = []
        self.layers = {}
        self.output = None
        self.intraorth = None

    def before_run(self, runner):
        self.head = runner.model.module.roi_head.bbox_head
        self.handles = []
        for index, layer in enumerate(self.head.shared_fcs):
            def observe(module, inputs, result, idx=index):
                self.layers[idx] = (inputs[0].detach(), (result.detach() > 0).float())
            self.handles.append(layer.register_forward_hook(observe))
        def observe_head(module, inputs, result):
            self.output = result
        self.handles.append(self.head.register_forward_hook(observe_head))
        original = self.head.loss_dosl
        def observed_loss(instance, *args, **kwargs):
            result = original(*args, **kwargs)
            self.intraorth = result['loss_dosl_intraorth']
            return result
        self.head.loss_dosl = types.MethodType(observed_loss, self.head)
        self.original_loss = original
        self.steps = 0
        self.handles.append(runner.optimizer.register_step_post_hook(
            lambda *args: setattr(self, 'steps', self.steps+1)))

    def after_train_iter(self, runner):
        # VERY_HIGH priority: graph is still alive, before ordinary backward.
        head = self.head
        parameters = list(head.shared_fcs.parameters())
        assert len(parameters) == 2*len(self.layers)
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state()
        existing_grads = [None if p.grad is None else p.grad.clone() for p in parameters]
        total = torch.autograd.grad(runner.outputs['loss'], parameters, retain_graph=True)
        intraorth = torch.autograd.grad(self.intraorth, parameters, retain_graph=True)
        local = torch.autograd.grad(self.intraorth, self.output[9], retain_graph=True)
        from mmdet.models.SLIP_RS.prototype_localnull_head import column_basis
        u = head._localnull_basis.detach().float()
        v = column_basis(head.fc_reg.weight.detach().double().t()).float()
        local_values = torch.cat(local)
        active = local_values.float().norm(dim=1) > 0
        actual = fractions(local_values, u, v)
        param_groups = {id(p): group for group in runner.optimizer.param_groups for p in group['params']}
        adam_directions = []
        for p, g, o in zip(parameters, total, intraorth):
            group = param_groups[id(p)]
            state = runner.optimizer.state.get(p, {})
            # Difference at identical current moments: isolate this batch's
            # IntraOrth contribution, not an attribution of accumulated history.
            adam_directions.append(adamw_delta(p, g, state, group) -
                                   adamw_delta(p, g-o, state, group))
        layer_records = [self.layers[i] for i in range(len(self.layers))]
        sgd_response = mlp_parameter_jvp(layer_records, parameters, [-g for g in intraorth])
        adam_response = mlp_parameter_jvp(layer_records, parameters, adam_directions)
        record = dict(iteration=runner.iter+1, prior_optimizer_steps=self.steps,
            loss_intraorth=float(self.intraorth.detach()), pair_count=runner.outputs['log_vars']['intraorth_support_pair_count'],
            roi_count=int(active.numel()), active_intraorth_roi_count=int(active.sum()),
            local_feature_gradient=actual,
            shared_mlp_sgd_response=fractions(sgd_response, u, v),
            shared_mlp_adam_marginal_response=fractions(adam_response, u, v),
            active_roi_sgd_response=fractions(sgd_response[active], u, v),
            active_roi_adam_marginal_response=fractions(adam_response[active], u, v))
        assert all(math.isfinite(d['norm']) for d in (
            actual, record['shared_mlp_sgd_response'], record['shared_mlp_adam_marginal_response']))
        assert torch.equal(cpu_rng, torch.random.get_rng_state())
        assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
        for p, g in zip(parameters, existing_grads):
            if g is None:
                assert p.grad is None
            else:
                torch.testing.assert_close(p.grad, g, atol=0, rtol=0, equal_nan=True)
        self.records.append(record)
        destination = Path(runner.work_dir)/'update_probe.json'
        destination.write_text(json.dumps(dict(
            timestamp=datetime.now().astimezone().isoformat(), command=' '.join(sys.argv),
            status='completed' if runner.iter==9 else 'running',
            scope='Training-only first 10 batches, fixed RoI inputs, shared MLP only; not test AP or full-backbone update.',
            caveat='Adam marginal response holds current moments fixed; masks are observed AMP masks; this does not attribute historical moments.',
            seed=3407, deterministic=True, records=self.records), indent=2, allow_nan=False))
        self.output = self.intraorth = None
        self.layers = {}
        if runner.iter == 9:
            for handle in self.handles:
                handle.remove()
            self.head.loss_dosl = self.original_loss
            # The tenth batch is observed pre-update. No extra formal run.
            raise SmokeComplete()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir', required=True)
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    output = Path(args.work_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output/'update_probe.json').exists():
        raise FileExistsError(output)
    cfg.work_dir = str(output)
    cfg.custom_hooks.append(dict(type='CommonPrivateUpdateProbe', priority='VERY_HIGH'))
    cfg.checkpoint_config = None
    cfg.log_config.interval = 1
    snapshot = output/'probe_config.py'
    cfg.dump(str(snapshot))
    sys.argv = ['tools/train.py', str(snapshot), '--seed', '3407',
                '--deterministic', '--gpu-id', '0', '--no-validate']
    try:
        runpy.run_path('tools/train.py', run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Probe did not complete its ten observed batches')


if __name__ == '__main__':
    main()

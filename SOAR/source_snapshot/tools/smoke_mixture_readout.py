"""Ten real AMP batches plus a smoke-only bank-refresh invariant audit."""
import argparse
import json
import math
from pathlib import Path
import runpy
import sys
import types
import torch
from mmcv import Config
from mmcv.runner import HOOKS
from smoke_prototype_even_readout import EvenReadoutGradientProbe
from smoke_prototype_orbit import PrototypeOrbitSmokeHook
from smoke_prototype_split import SmokeComplete


@HOOKS.register_module()
class MixtureGradientProbe(EvenReadoutGradientProbe):
    def before_run(self, runner):
        super().before_run(runner)
        head = runner.model.module.roi_head.bbox_head
        original = head.loss
        def observed(instance, *args, **kwargs):
            result = original(*args, **kwargs); self.cls = result['loss_cls']; return result
        head.loss = types.MethodType(observed, head)

    def after_train_iter(self, runner):
        head = runner.model.module.roi_head.bbox_head
        params = [head.mixture_weight, head.mixture_bias]
        for loss in (self.con, self.intraorth):
            assert all(g is None for g in torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True))
        grad = torch.autograd.grad(self.cls, params, retain_graph=True)
        assert all(torch.isfinite(g).all() for g in grad)
        head._mixture_gradient_norm = sum(float(g.norm()) for g in grad)
        assert head._mixture_gradient_norm > 0
        self.cls = None
        super().after_train_iter(runner)


@HOOKS.register_module()
class MixtureReadoutSmokeHook(PrototypeOrbitSmokeHook):
    def after_train_iter(self, runner):
        model = runner.model.module; head = model.roi_head.bbox_head
        v = {k:float(value) for k,value in runner.outputs['log_vars'].items()}
        assert all(math.isfinite(value) for value in v.values())
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert head._mixture_private is None and head._mixture_ids is None
        assert v['mixture_fg_count'] > 0 and v['mixture_bg_count'] > 0
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        if runner.iter == 0:
            ref = json.loads(Path('work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/smoke/smoke_results.json').read_text())['records'][0]
            keys = ('loss_rpn_cls','loss_rpn_bbox','loss_cls','loss_bbox','loss_dosl_con',
                    'loss_dosl_intraorth','intraorth_support_margin_scale','intraorth_support_pair_count')
            self.initial_differences = {k:v[k]-ref[k] for k in keys}
            assert all(abs(d) < 1e-5 for d in self.initial_differences.values()), self.initial_differences
            assert v['mixture_residual_abs'] == 0
        step = self.optimizer_steps > self.previous_steps; self.previous_steps = self.optimizer_steps
        scales = [float(h.loss_scaler.get_scale()) for h in runner.hooks if hasattr(h,'loss_scaler')]
        if not step: assert any(a < b for a,b in zip(scales, self.scales_before))
        for p in head.parameters():
            assert torch.isfinite(p).all()
            if step and p.grad is not None: assert torch.isfinite(p.grad).all()
        v.update(head._smoke_output_gradients, mixture_gradient_norm=head._mixture_gradient_norm,
                 amp_optimizer_step=step)
        self.records.append(v)
        (Path(runner.work_dir)/'smoke_records.json').write_text(json.dumps(self.records, indent=2))
        if runner.iter != 9: return
        assert self.optimizer_steps > 0 and head.mixture_weight.norm() > 0
        assert any(r['mixture_residual_abs'] > 0 for r in self.records)
        assert any(r['loss_dosl_intraorth'] > 0 and r['amp_optimizer_step'] for r in self.records)
        # Exercise the real refresh path after ten batches ONLY in this smoke.
        bank = next(h for h in runner.hooks if type(h).__name__ == 'MixturePrototypeBankHook')
        parameters = {k:p.detach().clone() for k,p in head.named_parameters()}
        old_scale = head.frozen_visual_task_axis.detach().clone()
        bank.install(runner, 'smoke_refresh')
        assert int(head.mixture_revision) == 2
        assert torch.equal(old_scale, head.frozen_visual_task_axis)
        assert all(torch.equal(p, parameters[k]) for k,p in head.named_parameters())
        result = dict(status='passed', iterations=10, seed=3407, deterministic=True,
            extra_parameters=3, initial_reference_differences=self.initial_differences,
            con_intraorth_route_unchanged=True, refresh_preserves_parameters_and_axis=True,
            successful_optimizer_steps=self.optimizer_steps,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(), records=self.records)
        (Path(runner.work_dir)/'smoke_results.json').write_text(json.dumps(result, indent=2))
        raise SmokeComplete()


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('config'); parser.add_argument('--work-dir', required=True)
    args = parser.parse_args(); cfg = Config.fromfile(args.config)
    out = Path(args.work_dir).resolve(); out.mkdir(parents=True, exist_ok=True); cfg.work_dir = str(out)
    cfg.custom_hooks.extend([dict(type='MixtureGradientProbe', priority='VERY_HIGH'),
                             dict(type='MixtureReadoutSmokeHook', priority='LOWEST')])
    cfg.log_config.interval = 1
    config = out/'smoke_config.py'; cfg.dump(str(config))
    sys.argv = ['tools/train.py', str(config), '--seed', '3407', '--deterministic', '--gpu-id', '0', '--no-validate']
    try:
        runpy.run_path('tools/train.py', run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Smoke ended before ten iterations')


if __name__ == '__main__': main()

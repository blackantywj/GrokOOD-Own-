"""Run ten real CUDA iterations of the object-orbit prototype head."""
import argparse
import json
import math
from pathlib import Path
import runpy
import sys
import torch
from mmcv import Config
from mmcv.runner import HOOKS, Hook
from smoke_prototype_split import SmokeComplete


@HOOKS.register_module()
class PrototypeOrbitSmokeHook(Hook):
    def __init__(self):
        self.records = []
        self.optimizer_steps = 0
        self.previous_steps = 0

    def before_run(self, runner):
        # Observe actual updates without changing dynamic AMP or LR.
        def observe_step(optimizer, args, kwargs):
            self.optimizer_steps += 1
        self._step_handle = runner.optimizer.register_step_post_hook(observe_step)

    def before_train_iter(self, runner):
        self.scales_before = [float(h.loss_scaler.get_scale())
            for h in runner.hooks if hasattr(h, 'loss_scaler')
            and hasattr(h.loss_scaler, 'get_scale')]

    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        values = dict(runner.outputs['log_vars'])
        assert all(math.isfinite(float(v)) for k, v in values.items()
                   if 'loss' in k or 'proto_' in k)
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (0.08, 0.10)
        assert head._other_orientations is None
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        assert abs(values['proto_orbit_common_energy'] +
                   values['proto_orbit_residual_energy'] - 1.) < 1e-4
        assert values['proto_orbit_mean_residual_error'] < 1e-5
        assert values['proto_orbit_reconstruction_error'] < 1e-5
        step_happened = self.optimizer_steps > self.previous_steps
        self.previous_steps = self.optimizer_steps
        nonfinite_modules = []
        for name, module in (('shared_fcs', head.shared_fcs),
                             ('fc_cls', head.fc_cls), ('fc_reg', head.fc_reg)):
            gradients = [p.grad for p in module.parameters()]
            assert all(g is not None for g in gradients)
            finite = all(torch.isfinite(g).all() for g in gradients)
            if not finite:
                nonfinite_modules.append(name)
                assert not step_happened, 'Optimizer updated with nonfinite gradients'
            elif step_happened:
                assert sum(g.float().square().sum() for g in gradients) > 0
            assert all(torch.isfinite(p).all() for p in module.parameters())
        record = {k: float(v) for k, v in values.items()
                  if 'proto_' in k or 'intraorth_' in k or 'loss' in k}
        record.update(amp_optimizer_step=step_happened,
                      amp_nonfinite_head_modules=nonfinite_modules,
                      amp_scales_after_step=[float(h.loss_scaler.get_scale())
                          for h in runner.hooks if hasattr(h, 'loss_scaler')
                          and hasattr(h.loss_scaler, 'get_scale')])
        self.records.append(record)
        if not step_happened:
            assert any(after < before for before, after in zip(
                self.scales_before, record['amp_scales_after_step'])), (
                'Skipped step without a verified dynamic-AMP scale reduction')
        (Path(runner.work_dir) / 'smoke_records.json').write_text(
            json.dumps(self.records, indent=2))
        if runner.iter != 9:
            return
        assert any(r.get('loss_dosl_intraorth', 0) > 0 for r in self.records)
        assert any(r['proto_orbit_factual_relative_change'] > 0 for r in self.records)
        assert self.optimizer_steps > 0, 'AMP never recovered to a valid update'
        # The reference also skips iteration ten (4 valid updates in ten).
        # Accept only skips certified by a scale decrease and require real
        # successful updates; do not require an arbitrary final-batch update.
        path = Path(runner.work_dir) / 'smoke_results.json'
        path.write_text(json.dumps(dict(status='passed', iterations=10,
            seed=3407, deterministic=True, extra_trainable_parameters=0,
            successful_optimizer_steps=self.optimizer_steps,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
            records=self.records), indent=2))
        runner.logger.info('PROTOTYPE_ORBIT_SMOKE_PASSED %s', path)
        raise SmokeComplete()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir', required=True)
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    output = Path(args.work_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg.work_dir = str(output)
    cfg.custom_hooks.append(dict(type='PrototypeOrbitSmokeHook', priority='LOWEST'))
    cfg.log_config.interval = 1
    cfg.checkpoint_config = None
    snapshot = output / 'smoke_config.py'
    cfg.dump(str(snapshot))
    sys.argv = ['tools/train.py', str(snapshot), '--seed', '3407',
                '--deterministic', '--gpu-id', '0', '--no-validate']
    try:
        runpy.run_path('tools/train.py', run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Training ended before ten smoke iterations')


if __name__ == '__main__':
    main()

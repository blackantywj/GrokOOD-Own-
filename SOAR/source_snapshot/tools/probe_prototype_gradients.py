"""Diagnose initial AMP scaling without changing any training hyperparameter."""
import argparse
import json
from pathlib import Path
import runpy
import sys
import torch
from mmcv import Config
from mmcv.runner import HOOKS, Hook
from smoke_prototype_split import SmokeComplete


@HOOKS.register_module()
class PrototypeGradientProbeHook(Hook):
    def __init__(self):
        self.records = []
        self.optimizer_steps = 0

    def before_run(self, runner):
        def observe_step(optimizer, args, kwargs):
            self.optimizer_steps += 1
        self._step_handle = runner.optimizer.register_step_post_hook(observe_step)

    def after_train_iter(self, runner):
        head = runner.model.module.roi_head.bbox_head
        gradient_stats = {}
        for name, parameter in head.named_parameters():
            if not name.startswith(('shared_fcs.', 'fc_cls.', 'fc_reg.')):
                continue
            gradient = parameter.grad
            gradient_stats[name] = dict(trainable=parameter.requires_grad,
                present=gradient is not None,
                finite=None if gradient is None else bool(torch.isfinite(gradient).all()),
                maximum=None if gradient is None else float(gradient.float().abs().max()))
        scales = [float(h.loss_scaler.get_scale()) for h in runner.hooks
                  if hasattr(h, 'loss_scaler') and hasattr(h.loss_scaler, 'get_scale')]
        self.records.append(dict(iteration=runner.iter+1, scaler_after_step=scales,
            optimizer_steps=self.optimizer_steps,
            losses={k: float(v) for k, v in runner.outputs['log_vars'].items() if 'loss' in k},
            gradients=gradient_stats))
        path = Path(runner.work_dir) / 'gradient_probe.json'
        path.write_text(json.dumps(self.records, indent=2))
        if runner.iter == 9:
            raise SmokeComplete()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir', required=True)
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    output = Path(args.work_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg.work_dir = str(output)
    cfg.custom_hooks.append(dict(type='PrototypeGradientProbeHook', priority='LOWEST'))
    cfg.checkpoint_config = None
    cfg.log_config.interval = 1
    snapshot = output / 'probe_config.py'
    cfg.dump(str(snapshot))
    sys.argv = ['tools/train.py', str(snapshot), '--seed', '3407',
                '--deterministic', '--gpu-id', '0', '--no-validate']
    try:
        runpy.run_path('tools/train.py', run_name='__main__')
    except SmokeComplete:
        pass

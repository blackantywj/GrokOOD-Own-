"""Ten-iteration GPU smoke test for the common/private auxiliary head."""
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
class CommonPrivateAuxSmokeHook(Hook):
    def __init__(self):
        self.records = []
        self.steps = 0

    def before_run(self, runner):
        def observed_step(*args, **kwargs):
            self.steps += 1
        self.handle = runner.optimizer.register_step_post_hook(observed_step)

    def before_train_iter(self, runner):
        self.previous_steps = self.steps
        self.scales = [float(h.loss_scaler.get_scale()) for h in runner.hooks
                       if hasattr(h, 'loss_scaler')]

    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        values = dict(runner.outputs['log_vars'])
        assert head.dosl_lambda_con == 0.08
        assert head.dosl_lambda_intraorth == 0.10
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert all(math.isfinite(float(v)) for k, v in values.items()
                   if 'loss' in k)
        assert 'loss_private_fine' in values
        assert float(values.get('private_fine_count', 0.0)) > 0
        assert bool(head._private_synced.item())
        # Fp16OptimizerHook performs backward, step and zero_grad inside one
        # hook call, so a post-hook gradient tensor is not retained.  The
        # head's parameter hook records that private CE actually backpropagated.
        assert head._private_grad_seen
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        assert float(values.get('loss_dosl_intraorth', 0.0)) >= 0.0
        self.records.append({k: float(v) for k, v in values.items()
                             if 'loss' in k or 'private_' in k or 'intraorth_' in k})
        if runner.iter != 9:
            return
        assert any(r.get('loss_dosl_intraorth', 0.) > 0 for r in self.records)
        assert self.steps > 0
        out = Path(runner.work_dir) / 'smoke_results.json'
        out.write_text(json.dumps(dict(status='passed', iterations=10,
                                       successful_optimizer_steps=self.steps,
                                       records=self.records,
                                       peak_gpu_memory_bytes=torch.cuda.max_memory_allocated()),
                                    indent=2))
        runner.logger.info('COMMON_PRIVATE_AUX_SMOKE_PASSED %s', out)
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
    cfg.custom_hooks.append(dict(type='CommonPrivateAuxSmokeHook', priority='LOWEST'))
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

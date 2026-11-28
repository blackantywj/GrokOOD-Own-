"""Run exactly ten real training iterations before permitting the experiment."""
import argparse
import json
import math
from pathlib import Path
import runpy
import sys

import torch
from mmcv import Config
from mmcv.runner import HOOKS, Hook


class SmokeComplete(Exception):
    pass


@HOOKS.register_module()
class PrototypeSplitSmokeHook(Hook):
    def __init__(self):
        self.records = []

    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        values = dict(runner.outputs['log_vars'])
        for name, value in values.items():
            if 'loss' in name:
                assert math.isfinite(float(value)), (name, value)
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert head.dosl_lambda_con == 0.08 and head.dosl_lambda_intraorth == 0.10
        assert head.prototype_gradient_split.ready.item()
        assert head.prototype_gradient_split.rank.item() == 2
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        self.records.append({k: float(v) for k, v in values.items()
                             if 'proto_' in k or 'intraorth_' in k or 'loss' in k})
        if runner.iter != 9:
            return
        assert any(r.get('loss_dosl_intraorth', 0) > 0 for r in self.records)
        assert any(r.get('proto_aux_grad_nonzero', 0) > 0 for r in self.records)
        assert all(r.get('proto_split_residual_energy', 0) > 0 for r in self.records)
        assert all(r.get('proto_split_reconstruction_error', 1) < 1e-5
                   for r in self.records)
        report = dict(status='passed', iterations=10, seed=3407, deterministic=True,
                      peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
                      records=self.records)
        path = Path(runner.work_dir) / 'smoke_results.json'
        path.write_text(json.dumps(report, indent=2))
        runner.logger.info('PROTOTYPE_SPLIT_SMOKE_PASSED %s', path)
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
    cfg.custom_hooks.append(dict(type='PrototypeSplitSmokeHook', priority='LOWEST'))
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

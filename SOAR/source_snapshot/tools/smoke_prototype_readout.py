"""Check ten real iterations and the learned common readout before training."""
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
class PrototypeReadoutSmokeHook(Hook):
    def __init__(self):
        self.records = []

    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        values = dict(runner.outputs['log_vars'])
        assert all(math.isfinite(float(value)) for name, value in values.items()
                   if 'loss' in name or 'proto_' in name)
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert head.dosl_lambda_con == 0.08 and head.dosl_lambda_intraorth == 0.10
        assert head.prototype_gradient_split is None
        assert head.prototype_common_gain.requires_grad
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        gain_gradient = head.prototype_common_gain.grad
        assert gain_gradient is not None and torch.isfinite(gain_gradient)
        record = {k: float(v) for k, v in values.items()
                  if 'proto_' in k or 'intraorth_' in k or 'loss' in k}
        record['gain_after_step'] = float(head.prototype_common_gain.detach())
        record['gain_gradient'] = float(gain_gradient)
        self.records.append(record)
        if runner.iter != 9:
            return
        assert any(r.get('loss_dosl_intraorth', 0) > 0 for r in self.records)
        assert any(r['gain_after_step'] != 0 for r in self.records)
        assert all(r['proto_residual_energy'] > 0 for r in self.records)
        assert all(r['proto_reconstruction_error'] < 1e-5 for r in self.records)
        path = Path(runner.work_dir) / 'smoke_results.json'
        path.write_text(json.dumps(dict(status='passed', iterations=10,
            seed=3407, deterministic=True,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
            records=self.records), indent=2))
        runner.logger.info('PROTOTYPE_READOUT_SMOKE_PASSED %s', path)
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
    cfg.custom_hooks.append(dict(type='PrototypeReadoutSmokeHook', priority='LOWEST'))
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

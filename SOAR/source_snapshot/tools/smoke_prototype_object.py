"""Ten real training iterations validating active, sum-preserving object IntraOrth."""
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
class PrototypeObjectSmokeHook(Hook):
    def __init__(self):
        self.records = []

    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        values = dict(runner.outputs['log_vars'])
        assert all(math.isfinite(float(v)) for k, v in values.items()
                   if 'loss' in k or 'proto_' in k)
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (0.08, 0.10)
        assert head.prototype_gradient_split is None
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        assert values['proto_gt_active'] == 1
        assert values['proto_gt_forward_error'] == 0
        assert values['proto_gt_grad_sum_error'] < 1e-5
        self.records.append({k: float(v) for k, v in values.items()
                             if 'proto_' in k or 'intraorth_' in k or 'loss' in k})
        if runner.iter != 9:
            return
        assert any(r.get('loss_dosl_intraorth', 0) > 0 for r in self.records)
        assert any(r.get('proto_gt_routed_grad_norm', 0) > 0 for r in self.records)
        assert any(r['proto_gt_rois_per_object'] > 1 for r in self.records)
        assert any(0 < r['proto_gt_grad_retained'] < 1 for r in self.records)
        assert all(r['proto_gt_residual_energy'] > 0 for r in self.records)
        path = Path(runner.work_dir) / 'smoke_results.json'
        path.write_text(json.dumps(dict(status='passed', iterations=10,
            seed=3407, deterministic=True,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
            records=self.records), indent=2))
        runner.logger.info('PROTOTYPE_OBJECT_SMOKE_PASSED %s', path)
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
    cfg.custom_hooks.append(dict(type='PrototypeObjectSmokeHook', priority='LOWEST'))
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

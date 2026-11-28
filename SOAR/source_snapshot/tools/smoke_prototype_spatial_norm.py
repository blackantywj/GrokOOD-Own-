"""Factual parity and fixed-length common gradients on ten real CUDA batches."""
import argparse
import json
import math
from pathlib import Path
import runpy
import sys

from mmcv import Config
from mmcv.runner import HOOKS
from smoke_prototype_split import SmokeComplete
from smoke_prototype_spatial_aux import PrototypeSpatialAuxSmokeHook


@HOOKS.register_module()
class PrototypeSpatialNormSmokeHook(PrototypeSpatialAuxSmokeHook):
    def __init__(self):
        super().__init__()
        self.projection_records = []

    def after_train_iter(self, runner):
        head = runner.model.module.roi_head.bbox_head
        stats = {k: float(v) for k, v in head._norm_projection_gradient_stats.items()}
        finite = all(math.isfinite(v) for v in stats.values())
        if finite and not stats['nonfinite_gradient']:
            assert stats['maximum_active_norm_relative_error'] < 1e-5, stats
            assert stats['private_leak_relative'] < 1e-5, stats
            assert stats['zero_projection_fraction'] == 0, stats
            assert abs(stats['output_norm']/max(stats['incoming_norm'], 1e-12)-1) < 1e-5, stats
        else:
            assert self.optimizer_steps == self.previous_steps
            stats = {k: v if math.isfinite(v) else None for k, v in stats.items()}
        self.projection_records.append(dict(iteration=runner.iter+1, **stats))
        try:
            super().after_train_iter(runner)
        except SmokeComplete:
            path = Path(runner.work_dir)/'smoke_results.json'
            result = json.loads(path.read_text())
            result['local_norm_projection_checks'] = self.projection_records
            result['projection_scope'] = 'Combined CON/IntraOrth RoI input gradient, not optimizer update'
            path.write_text(json.dumps(result, indent=2))
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir', required=True)
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    output = Path(args.work_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg.work_dir = str(output)
    cfg.custom_hooks.append(dict(type='PrototypeSpatialNormSmokeHook', priority='LOWEST'))
    cfg.log_config.interval = 1
    cfg.checkpoint_config = None
    snapshot = output/'smoke_config.py'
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

"""Reuse frozen-residual parity checks and verify the spatial projection."""
import argparse
from pathlib import Path
import runpy
import sys
from mmcv import Config
from mmcv.runner import HOOKS
from smoke_prototype_split import SmokeComplete
from smoke_prototype_orbit_residual import PrototypeOrbitResidualSmokeHook


@HOOKS.register_module()
class PrototypeSpatialResidualSmokeHook(PrototypeOrbitResidualSmokeHook):
    def after_train_iter(self, runner):
        original = runner.outputs['log_vars']
        assert abs(original['proto_spatial_common_energy']+
                   original['proto_spatial_detail_energy']-1.) < 1e-4
        assert original['proto_spatial_orth_error'] < 1e-5
        assert original['proto_spatial_reconstruction_error'] < 1e-5
        # The parent validates the same frozen-copy/initial-parity invariant.
        # These aliases exist in the smoke report only; no orbit transform
        # or production training-log change is made by this checker.
        checked = dict(original)
        for key in ('increment_relative_norm', 'factual_relative_change'):
            checked['proto_orbit_'+key] = original['proto_spatial_'+key]
        checked['proto_orbit_reconstruction_error'] = original[
            'proto_spatial_head_reconstruction_error']
        runner.outputs['log_vars'] = checked
        try:
            super().after_train_iter(runner)
        finally:
            runner.outputs['log_vars'] = original


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir', required=True)
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    output = Path(args.work_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg.work_dir = str(output)
    cfg.custom_hooks.append(dict(type='PrototypeSpatialResidualSmokeHook', priority='LOWEST'))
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

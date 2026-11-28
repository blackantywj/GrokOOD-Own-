"""Reuse exact protocol/AMP checks and add full-vector preservation checks."""
import argparse
import json
from pathlib import Path
import runpy
import sys
from mmcv import Config
from mmcv.runner import HOOKS
from smoke_prototype_radius import PrototypeRadiusSmokeHook
from smoke_prototype_split import SmokeComplete


@HOOKS.register_module()
class PrototypeReferencePrivateSmokeHook(PrototypeRadiusSmokeHook):
    def after_train_iter(self, runner):
        values = runner.outputs['log_vars']
        assert values['proto_reference_private_error'] < 1e-5
        assert values['proto_reference_increment_orth_error'] < 1e-5
        try:
            super().after_train_iter(runner)
        except SmokeComplete:
            assert any(r['proto_reference_increment_relative_norm'] > 0 for r in self.records)
            path = Path(runner.work_dir)/'smoke_results.json'
            result = json.loads(path.read_text())
            result['method'] = 'reference_private_vector_with_common_increment'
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
    cfg.custom_hooks.append(dict(type='PrototypeReferencePrivateSmokeHook', priority='LOWEST'))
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

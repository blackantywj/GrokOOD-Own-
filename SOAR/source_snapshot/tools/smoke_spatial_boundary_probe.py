"""Same audited ten-batch observation smoke, with boundary records enabled."""
import argparse
from pathlib import Path
import sys
import json
import numpy as np
from mmcv import Config
from smoke_detector_error_probe import FinalDetectorErrorSmoke
from smoke_prototype_even_readout import EvenReadoutGradientProbe, EvenReadoutSmokeHook
from smoke_prototype_split import SmokeComplete
from train_with_detector_error_probe_v2 import main as train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config'); parser.add_argument('--work-dir', required=True)
    args = parser.parse_args(); cfg = Config.fromfile(args.config)
    cfg.work_dir = args.work_dir
    for hook in cfg.custom_hooks:
        if hook.type == 'SpatialBoundaryObservationHook':
            hook.diagnostic_images = 4
    cfg.custom_hooks.extend([dict(type='EvenReadoutGradientProbe', priority='VERY_HIGH'),
        dict(type='FinalDetectorErrorSmoke', priority='VERY_LOW'),
        dict(type='EvenReadoutSmokeHook', priority='LOWEST')])
    cfg.log_config.interval = 1
    out = Path(args.work_dir); out.mkdir(parents=True, exist_ok=True)
    cfg.dump(str(out / 'smoke_config.py'))
    sys.argv = ['tools/train.py', str(out / 'smoke_config.py'), '--seed', '3407',
                '--deterministic', '--gpu-id', '0', '--no-validate']
    try:
        train()
    except SmokeComplete:
        report = json.loads((out / 'observer_smoke_checks.json').read_text())
        with np.load(report['feature_cache']) as cache:
            assert cache['boundary'].shape == (len(cache['status']), 6)
            assert np.isfinite(cache['boundary']).all() and cache['boundary'].max() > 0
        return
    raise RuntimeError('Smoke did not reach ten batches')


if __name__ == '__main__':
    main()

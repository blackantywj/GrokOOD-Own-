"""Ten ordinary reference AMP batches with the observation hook enabled."""
import argparse
import json
from pathlib import Path
import runpy
import sys
import numpy as np
from mmcv import Config
from mmcv.runner import HOOKS,Hook
from smoke_prototype_even_readout import EvenReadoutGradientProbe,EvenReadoutSmokeHook
from smoke_prototype_split import SmokeComplete
from train_with_prototype_drift_probe import PrototypeDriftObservationHook


@HOOKS.register_module()
class FinalDriftSmokeObservation(Hook):
    def after_train_iter(self,runner):
        if runner.iter!=9:
            return
        observer=next(h for h in runner.hooks if isinstance(h,PrototypeDriftObservationHook))
        final=observer.collect(runner,'smoke_final')
        for k in ('groups','positive_image_ids','negative_image_ids'):
            np.testing.assert_array_equal(observer.initial[k],final[k])
        assert np.isfinite(final['positives']).all() and np.isfinite(final['negatives']).all()
        assert np.max(np.abs(final['positives']-observer.initial['positives']))>0
        (Path(runner.work_dir)/'observer_smoke_checks.json').write_text(json.dumps(dict(
            status='passed',fixed_boxes=True,model_rng_and_state_restored=True,
            initial_final_collected=True,images=observer.diagnostic_images)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir',required=True)
    args=parser.parse_args()
    cfg=Config.fromfile(args.config)
    cfg.work_dir=args.work_dir
    for h in cfg.custom_hooks:
        if h.type=='PrototypeDriftObservationHook':
            h.diagnostic_images=4
    cfg.custom_hooks.extend([
        dict(type='EvenReadoutGradientProbe',priority='VERY_HIGH'),
        dict(type='FinalDriftSmokeObservation',priority='VERY_LOW'),
        dict(type='EvenReadoutSmokeHook',priority='LOWEST')])
    cfg.log_config.interval=1
    out=Path(args.work_dir)
    out.mkdir(parents=True,exist_ok=True)
    cfg.dump(str(out/'smoke_config.py'))
    sys.argv=['tools/train.py',str(out/'smoke_config.py'),'--seed','3407','--deterministic','--gpu-id','0','--no-validate']
    try:
        runpy.run_path('tools/train.py',run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Smoke did not reach ten iterations')


if __name__=='__main__':
    main()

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
from train_with_roi_geometry_probe import RoIGeometryObservationHook


@HOOKS.register_module()
class FinalGeometrySmokeObservation(Hook):
    def after_train_iter(self,runner):
        if runner.iter!=9:
            return
        observer=next(h for h in runner.hooks if isinstance(h,RoIGeometryObservationHook))
        final=observer.collect(runner,'smoke_final')
        for kind in (0,4,5):
            a,b=observer.initial['kind']==kind,final['kind']==kind
            for k in ('image_id','gt_index','group','boxes','iou'):
                np.testing.assert_array_equal(observer.initial[k][a],final[k][b])
        assert np.isfinite(final['factual']).all() and np.isfinite(final['logits']).all()
        a,b=observer.initial['kind']==0,final['kind']==0
        assert np.max(np.abs(final['factual'][b]-observer.initial['factual'][a]))>0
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
        if h.type=='RoIGeometryObservationHook':
            h.diagnostic_images=4
    cfg.custom_hooks.extend([
        dict(type='EvenReadoutGradientProbe',priority='VERY_HIGH'),
        dict(type='FinalGeometrySmokeObservation',priority='VERY_LOW'),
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

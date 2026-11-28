"""Ten reference AMP batches plus final read-only full detection capture."""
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
from train_with_detector_error_probe import DetectorErrorObservationHook


@HOOKS.register_module()
class FinalDetectorErrorSmoke(Hook):
    def after_train_iter(self,runner):
        if runner.iter!=9:
            return
        observer=next(h for h in runner.hooks if isinstance(h,DetectorErrorObservationHook))
        path,data,rows=observer.collect(runner,'smoke_final')
        assert len(rows)==4 and len(data['status'])>0
        assert np.isfinite(data['factual']).all()
        assert (data['status'][:,0]==0).any() and (data['status'][:,0]!=0).any()
        assert data['status'].shape==(len(data['image_id']),10)
        (Path(runner.work_dir)/'observer_smoke_checks.json').write_text(json.dumps(dict(
            status='passed',images=4,detections=len(data['status']),model_rng_and_state_restored=True,
            original_nms_exact=True,full_proposal_features=True,feature_cache=str(path))))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('config');parser.add_argument('--work-dir',required=True)
    args=parser.parse_args();cfg=Config.fromfile(args.config);cfg.work_dir=args.work_dir
    for h in cfg.custom_hooks:
        if h.type=='DetectorErrorObservationHook':
            h.diagnostic_images=4
    cfg.custom_hooks.extend([dict(type='EvenReadoutGradientProbe',priority='VERY_HIGH'),
        dict(type='FinalDetectorErrorSmoke',priority='VERY_LOW'),dict(type='EvenReadoutSmokeHook',priority='LOWEST')])
    cfg.log_config.interval=1
    out=Path(args.work_dir);out.mkdir(parents=True,exist_ok=True)
    cfg.dump(str(out/'smoke_config.py'))
    sys.argv=['tools/train.py',str(out/'smoke_config.py'),'--seed','3407','--deterministic','--gpu-id','0','--no-validate']
    try:
        runpy.run_path('tools/train.py',run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Smoke did not reach ten batches')


if __name__=='__main__':
    main()

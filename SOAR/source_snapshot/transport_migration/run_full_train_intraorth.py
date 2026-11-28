"""Build all-training prototypes, then launch baseline-architecture IntraOrth."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    os.chdir(REPO)
    from mmcv import Config
    suffix = '_smoke' if args.smoke else ''
    work = REPO / 'work_dirs' / ('transport_baseline_intraorth_fulltrain_axes_test5' + suffix + '_20261019')
    work.mkdir(exist_ok=True)
    status = work / 'pipeline_status.json'
    cache = work / 'all_train_axes'
    annotation = ROOT/'assets'/('smoke_train.json' if args.smoke else 'train.json')
    def write(stage, **extra):
        tmp = status.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(stage=stage, pid=os.getpid(), **extra), indent=2))
        tmp.replace(status)
    try:
        write('building_full_training_prototypes', annotation=str(annotation))
        subprocess.run([sys.executable, '-u', '-m', 'transport_migration.full_train_axes',
                        '--output', str(cache), '--annotation', str(annotation)], check=True)
        source = ROOT / ('baseline_structure_intraorth_test5' + suffix + '.py')
        cfg = Config.fromfile(str(source))
        config = work/'config.py'
        for name,roi in zip(('vehicle','ship','plane'), [cfg.model.roi_head,*cfg.model.extra_roi_heads]):
            assert roi.bbox_head.type == 'SLIP_RS_FCBBoxHead'
            assert roi.bbox_head.dosl_lambda_con == 0 and roi.bbox_head.dosl_lambda_intraorth == .1
            roi.bbox_head.dosl_visual_axis_path = str(cache / (name+'_axis.pth'))
        cfg.custom_imports.imports.append('transport_migration.full_train_axes')
        cfg.custom_hooks[-1] = dict(type='FullTrainingPairedAxisHook', cache=str(cache),
            config=str(config), refresh_iter=1 if args.smoke else 500, priority='LOWEST')
        cfg.work_dir = str(work/'train')
        assert not Path(cfg.work_dir).exists(), 'Refusing to overwrite an existing training run'
        cfg.dump(str(config))
        write('training', config=str(config), prototypes=str(cache/'complete.json'))
        subprocess.run([sys.executable, '-u', 'transport_migration/run_train.py', str(config),
                        '--seed','3407','--deterministic','--gpu-id','0'], check=True)
        assert (Path(cfg.work_dir)/'completed.json').exists()
        assert (Path(cfg.work_dir)/'paired_transport_refresh.json').exists()
        write('completed', config=str(config))
    except BaseException:
        write('failed', error=traceback.format_exc())
        raise

if __name__ == '__main__':
    main()

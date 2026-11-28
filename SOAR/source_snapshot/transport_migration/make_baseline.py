"""Create the matched detection-only three-branch baseline configuration."""
from pathlib import Path
from mmcv import Config

ROOT = Path(__file__).resolve().parent

def main():
    cfg = Config.fromfile(str(ROOT / 'train.py'))
    cfg.work_dir = str(ROOT.parent / 'work_dirs' /
                       'transport_baseline_polyak_eval1000_20261019')
    heads = [cfg.model.roi_head] + list(cfg.model.extra_roi_heads)
    for roi in heads:
        head = roi.bbox_head
        head.type = 'SLIP_RS_FCBBoxHead'
        head.use_dosl = False
        head.dosl_intraorth_mode = 'matched_square'
        for key in ('private_group_basis_path', 'dosl_visual_axis_path'):
            head.pop(key, None)
    cfg.custom_hooks = [
        dict(type='SetEpochInfoHook'),
        dict(type='TransportPolyakAverageHook', start_iter=500,
             priority='ABOVE_NORMAL')]
    cfg.custom_imports = dict(
        imports=['transport_migration.model'], allow_failed_imports=False)
    cfg.dump(str(ROOT / 'baseline.py'))
    print(ROOT / 'baseline.py')

if __name__ == '__main__':
    main()

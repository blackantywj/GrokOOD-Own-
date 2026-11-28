"""Keep baseline inference architecture and add only the visual-axis IntraOrth loss."""
from pathlib import Path
from mmcv import Config

ROOT = Path(__file__).resolve().parent

def main():
    for smoke in (False, True):
        source = 'intraorth_only_test5_smoke.py' if smoke else 'intraorth_only_test5.py'
        name = 'baseline_structure_intraorth_test5' + ('_smoke' if smoke else '')
        path = ROOT / (name + '.py')
        cfg = Config.fromfile(str(ROOT / source))
        for roi in [cfg.model.roi_head, *cfg.model.extra_roi_heads]:
            head = roi.bbox_head
            head.type = 'SLIP_RS_FCBBoxHead'
            head.pop('private_group_basis_path')
            head.use_dosl = True
            head.dosl_lambda_con = 0.0
            head.dosl_lambda_intraorth = 0.1
        for hook in cfg.custom_hooks:
            if hook.type == 'TransportPairedAxisHook':
                hook.config = str(path)
        cfg.work_dir = str(ROOT.parent / 'work_dirs' / ('transport_' + name + '_20261019'))
        cfg.resume_from = None
        cfg.auto_resume = False
        assert not Path(cfg.work_dir).exists(), 'Output already exists; preserve previous run'
        cfg.dump(str(path))
        print(path)

if __name__ == '__main__':
    main()

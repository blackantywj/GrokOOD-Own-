"""Exercise coherent refresh plus a real backward; formal schedule untouched."""
import argparse
import json
from pathlib import Path
import runpy
import sys
from mmcv import Config
from mmcv.runner import HOOKS
from smoke_prototype_even_readout import EvenReadoutGradientProbe,EvenReadoutSmokeHook
from smoke_prototype_split import SmokeComplete


@HOOKS.register_module()
class PairedPartitionSmokeHook(EvenReadoutSmokeHook):
    def after_train_iter(self,runner):
        if runner.iter==8:
            hooks=[h for h in runner.hooks if type(h).__name__=='PairedPartitionTransportHook']
            assert len(hooks)==1 and hooks[0].refresh_iter==500
            hooks[0].refresh(runner)
        return super().after_train_iter(runner)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('config');parser.add_argument('--work-dir',required=True)
    args=parser.parse_args();cfg=Config.fromfile(args.config)
    output=Path(args.work_dir).resolve();output.mkdir(parents=True,exist_ok=True);cfg.work_dir=str(output)
    assert cfg.custom_hooks[-1].type=='PairedPartitionTransportHook'
    cfg.custom_hooks[-1].diagnostic_images=8
    cfg.custom_hooks.extend([dict(type='EvenReadoutGradientProbe',priority='VERY_HIGH'),
                            dict(type='PairedPartitionSmokeHook',priority='LOWEST')])
    cfg.log_config.interval=1
    snapshot=output/'smoke_config.py';cfg.dump(str(snapshot))
    sys.argv=['tools/train.py',str(snapshot),'--seed','3407','--deterministic','--gpu-id','0','--no-validate']
    try:runpy.run_path('tools/train.py',run_name='__main__')
    except SmokeComplete:
        refresh=json.loads((output/'paired_transport_refresh.json').read_text())
        result=json.loads((output/'smoke_results.json').read_text())
        assert result['status']=='passed' and refresh['refresh_after_iteration']==9
        for key in ('anchor_gram_error','orthogonality_error','common_orth_error',
                    'private_orth_error','common_private_overlap','fixed_text_outside_common'):
            assert refresh[key]<1e-6,(key,refresh[key])
        assert refresh['no_scale_reset'] and refresh['parameters_unchanged']
        assert abs(refresh['axis_common_plane_energy']-1)<1e-6
        result.update(coherent_refresh_smoke_verified=True,smoke_only_refresh_after_iteration=9,
                      formal_refresh_after_iteration=500,smoke_anchor_images=8,formal_anchor_images=512)
        (output/'smoke_results.json').write_text(json.dumps(result,indent=2));return
    raise RuntimeError('Ten smoke iterations not reached')


if __name__=='__main__':main()

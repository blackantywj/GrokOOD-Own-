"""Ten original training batches, then a restored no-grad RoI replay gate."""
import argparse
import json
from pathlib import Path
import runpy
import sys
import types
import torch
from mmcv import Config
from mmcv.runner import HOOKS, Hook
from smoke_prototype_split import SmokeComplete
from smoke_prototype_even_readout import EvenReadoutGradientProbe, EvenReadoutSmokeHook
from train_with_private_readout_export import observe_private_readout


@HOOKS.register_module()
class PrivateReadoutReplaySmoke(Hook):
    def before_run(self, runner):
        head = runner.model.module.roi_head.bbox_head
        original = head.forward
        def capture(instance, x, texts, rois, *args, **kwargs):
            if runner.iter == 9:
                self.inputs = (x.detach().clone(),texts[0].detach().clone(),rois.detach().clone())
            return original(x,texts,rois,*args,**kwargs)
        head.forward = types.MethodType(capture,head)

    def after_train_iter(self, runner):
        if runner.iter != 9:
            return
        head = runner.model.module.roi_head.bbox_head
        modes = {m:m.training for m in head.modules()}
        stats = head._dual_stats
        before = head.private_task_readout.detach().clone()
        records = []
        try:
            head.eval()
            wrapped = observe_private_readout(type(head).forward_test,records)
            with torch.no_grad(),torch.autocast('cuda'):
                expected = head.forward_test(*self.inputs)
                actual = wrapped(head,*self.inputs)
            for a,b in zip(actual,expected):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
            torch.testing.assert_close(head.private_task_readout,before,atol=0,rtol=0)
            assert len(records) == 1 and records[0]['parameter_restored'] and records[0]['bbox_identical']
            head._smoke_output_gradients.update(counterfactual_checked=True,
                counterfactual_max_logit_change=records[0]['max_abs_logit_change'])
            self.inputs = None
        finally:
            head._dual_stats = stats
            for module,flag in modes.items():
                module.training = flag


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir',required=True)
    args=parser.parse_args()
    cfg=Config.fromfile(args.config)
    output=Path(args.work_dir).resolve()
    output.mkdir(parents=True,exist_ok=True)
    cfg.work_dir=str(output)
    cfg.custom_hooks.extend([
        dict(type='EvenReadoutGradientProbe',priority='VERY_HIGH'),
        dict(type='PrivateReadoutReplaySmoke',priority='VERY_LOW'),
        dict(type='EvenReadoutSmokeHook',priority='LOWEST')])
    cfg.log_config.interval=1
    cfg.checkpoint_config=None
    snapshot=output/'smoke_config.py'
    cfg.dump(str(snapshot))
    sys.argv=['tools/train.py',str(snapshot),'--seed','3407','--deterministic','--gpu-id','0','--no-validate']
    try:
        runpy.run_path('tools/train.py',run_name='__main__')
    except SmokeComplete:
        result=json.loads((output/'smoke_results.json').read_text())
        assert result['records'][-1]['counterfactual_checked']
        return
    raise RuntimeError('Training ended before readout replay smoke completed')


if __name__=='__main__':
    main()

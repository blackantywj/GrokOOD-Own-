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
from train_with_common_increment_export import observe_common_increment


@HOOKS.register_module()
class CommonIncrementReplaySmoke(Hook):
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
            wrapped = observe_common_increment(type(head).forward_test,records)
            with torch.no_grad(),torch.autocast('cuda'):
                expected = head.forward_test(*self.inputs)
                actual = wrapped(head,*self.inputs)
            for a,b in zip(actual,expected):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
            torch.testing.assert_close(head.private_task_readout,before,atol=0,rtol=0)
            assert len(records) == 1 and records[0]['method_restored'] and records[0]['bbox_identical']
            head._smoke_output_gradients.update(counterfactual_checked=True,
                counterfactual_max_logit_change=records[0]['max_abs_logit_change'])
            self.inputs = None
        finally:
            head._dual_stats = stats
            for module,flag in modes.items():
                module.training = flag

"""Ten real fold-local iterations, observing the unchanged paired objectives."""
import argparse
import json
import math
from pathlib import Path
import runpy
import sys
import types

import torch
from mmcv import Config
from mmcv.runner import HOOKS, Hook
from smoke_prototype_orbit import PrototypeOrbitSmokeHook
from smoke_prototype_split import SmokeComplete


def assert_intraorth_private_gradients(gradients):
    """A graph-connected zero is harmless; nonzero/nonfinite leakage is not."""
    for gradient in gradients:
        assert gradient is None or (
            torch.isfinite(gradient).all() and torch.count_nonzero(gradient) == 0
        ), 'IntraOrth reached private parameters with a nonzero or nonfinite gradient'


@HOOKS.register_module()
class LOOSourceGradientProbe(Hook):
    def before_run(self, runner):
        head = runner.model.module.roi_head.bbox_head
        original = head.loss_dosl

        def observe(instance, *args, **kwargs):
            result = original(*args, **kwargs)
            self.intraorth = result['loss_dosl_intraorth']
            self.con = result['loss_dosl_con']
            return result

        head.loss_dosl = types.MethodType(observe, head)

    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        params = [head.common_fc_cls.weight, head.fc_cls.weight,
                  head.private_task_readout, list(model.backbone.parameters())[-1]]
        detector = runner.outputs['loss'] - self.intraorth - self.con
        grads = torch.autograd.grad(detector, params, retain_graph=True, allow_unused=True)
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        stats = dict(detector_common_norm=float(grads[0].float().norm()),
                     detector_private_norm=float(grads[1].float().norm()),
                     detector_readout_norm=float(grads[2].float().norm()),
                     detector_backbone_norm=float(grads[3].float().norm()))
        assert stats['detector_common_norm'] > 0 and stats['detector_private_norm'] > 0
        if head.dosl_lambda_intraorth:
            intraorth = torch.autograd.grad(self.intraorth, params, retain_graph=True, allow_unused=True)
            assert_intraorth_private_gradients(intraorth[1:3])
            assert intraorth[0] is not None and intraorth[3] is not None
            assert torch.isfinite(intraorth[0]).all() and torch.isfinite(intraorth[3]).all()
            stats.update(intraorth_common_norm=float(intraorth[0].float().norm()),
                         intraorth_backbone_norm=float(intraorth[3].float().norm()),
                         intraorth_private_norm=0. if intraorth[1] is None else float(intraorth[1].float().norm()),
                         intraorth_readout_norm=0. if intraorth[2] is None else float(intraorth[2].float().norm()))
            if float(self.intraorth.detach()) > 0:
                assert intraorth[1] is None and intraorth[2] is None, 'Active IntraOrth connected to private parameters'
                assert stats['intraorth_common_norm'] > 0 and stats['intraorth_backbone_norm'] > 0
        else:
            assert float(self.intraorth.detach()) == float(self.con.detach()) == 0
        head._loo_gradient_stats = stats
        self.intraorth = self.con = None


@HOOKS.register_module()
class LOOSourceSmokeHook(PrototypeOrbitSmokeHook):
    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        values = {k: float(v) for k, v in runner.outputs['log_vars'].items()}
        assert all(math.isfinite(v) for v in values.values()), values
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) in ((.08, .10), (0., 0.))
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        assert head.private_group_means.shape == (3, 512)
        assert head.private_group_basis.shape == (512, 2)
        assert head.private_task_readout.shape == (4, 2)
        assert values['proto_dual_rank'] == 4 and values['proto_private_group_rank'] == 2
        assert values['proto_private_group_task_overlap'] < 1e-5
        assert values['proto_dual_orth_error'] < 1e-5
        step = self.optimizer_steps > self.previous_steps
        self.previous_steps = self.optimizer_steps
        scales = [float(h.loss_scaler.get_scale()) for h in runner.hooks
                  if hasattr(h, 'loss_scaler') and hasattr(h.loss_scaler, 'get_scale')]
        if not step:
            assert any(a < b for a, b in zip(scales, self.scales_before))
        for module in (head.shared_fcs, head.fc_cls, head.fc_reg,
                       head.common_shared_fcs, head.common_fc_cls):
            assert all(p.grad is not None and torch.isfinite(p).all() for p in module.parameters())
            if step:
                assert all(torch.isfinite(p.grad).all() for p in module.parameters())
        record = {k: v for k, v in values.items() if 'loss' in k or k.startswith(('intraorth_', 'proto_', 'loo_'))}
        record.update(head._loo_gradient_stats)
        record.update(amp_optimizer_step=step, amp_scales_after_step=scales)
        self.records.append(record)
        output = Path(runner.work_dir)
        (output/'smoke_records.json').write_text(json.dumps(self.records, indent=2, allow_nan=False))
        if runner.iter != 9:
            return
        assert self.optimizer_steps > 0
        if head.dosl_lambda_intraorth:
            assert any(r['loss_dosl_intraorth'] > 0 and r['amp_optimizer_step'] for r in self.records)
        else:
            assert all(r['loss_dosl_intraorth'] == r['loss_dosl_con'] == 0 for r in self.records)
        result = dict(status='passed', iterations=10, seed=3407, deterministic=True,
                      successful_optimizer_steps=self.optimizer_steps,
                      peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
                      records=self.records)
        (output/'smoke_results.json').write_text(json.dumps(result, indent=2, allow_nan=False))
        runner.logger.info('LOO_SOURCE_SMOKE_PASSED %s', output)
        raise SmokeComplete()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir', required=True)
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    output = Path(args.work_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg.work_dir = str(output)
    cfg.custom_hooks.extend([dict(type='LOOSourceGradientProbe', priority='VERY_HIGH'),
                             dict(type='LOOSourceSmokeHook', priority='LOWEST')])
    cfg.log_config.interval = 1
    cfg.checkpoint_config = None
    snapshot = output/'smoke_config.py'
    cfg.dump(str(snapshot))
    sys.argv = ['tools/train.py', str(snapshot), '--seed', '3407', '--deterministic',
                '--gpu-id', '0', '--no-validate']
    try:
        runpy.run_path('tools/train.py', run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Training ended before ten smoke iterations')


if __name__ == '__main__':
    main()

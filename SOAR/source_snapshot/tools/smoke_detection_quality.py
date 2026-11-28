"""Ten real AMP iterations, with quality and unchanged IntraOrth gradient audits."""
import argparse
import json
import math
from pathlib import Path
import runpy
import sys
import types
import torch
from mmcv import Config
from mmcv.runner import HOOKS
from smoke_prototype_even_readout import EvenReadoutGradientProbe
from smoke_prototype_orbit import PrototypeOrbitSmokeHook
from smoke_prototype_split import SmokeComplete


@HOOKS.register_module()
class DetectionQualityGradientProbe(EvenReadoutGradientProbe):
    def before_run(self, runner):
        super().before_run(runner)
        head = runner.model.module.roi_head.bbox_head
        original = head.loss
        def observed(instance, *args, **kwargs):
            result = original(*args, **kwargs)
            self.cls = result.get('loss_validity_quality', result['loss_cls'])
            return result
        head.loss = types.MethodType(observed, head)

    def after_train_iter(self, runner):
        head = runner.model.module.roi_head.bbox_head
        params = [head.validity_weight, head.validity_bias]
        intraorth_grad = torch.autograd.grad(self.intraorth, params, allow_unused=True, retain_graph=True)
        con_grad = torch.autograd.grad(self.con, params, allow_unused=True, retain_graph=True)
        assert all(g is None for g in intraorth_grad + con_grad)
        grad = torch.autograd.grad(self.cls, params, retain_graph=True)
        assert all(torch.isfinite(g).all() for g in grad)
        assert sum(float(g.norm()) for g in grad) > 0
        head._quality_gradient_norm = sum(float(g.norm()) for g in grad)
        head._quality_original_gradient_tensors = None
        if head.validity_detach_scores:
            old = [p for p in runner.model.module.parameters()
                   if p.requires_grad and all(p is not new for new in params)]
            old_grad = torch.autograd.grad(self.cls, old, allow_unused=True,
                                          retain_graph=True)
            assert all(g is None for g in old_grad), 'Quality gradient leaked into detector'
            head._quality_original_gradient_tensors = sum(g is not None for g in old_grad)
        self.cls = None
        super().after_train_iter(runner)


@HOOKS.register_module()
class DetectionQualitySmokeHook(PrototypeOrbitSmokeHook):
    def after_train_iter(self, runner):
        head = runner.model.module.roi_head.bbox_head
        values = {k: float(v) for k, v in runner.outputs['log_vars'].items()}
        assert all(math.isfinite(v) for v in values.values())
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
        assert head._validity_context is None and head._validity_hidden is None
        assert values['validity_positive_count'] > 0
        assert 0 <= values['validity_target_mean'] <= 1
        assert all(p.requires_grad for p in runner.model.module.backbone.parameters())
        assert not any(p.requires_grad for p in runner.model.module.text_encoder.parameters())
        if runner.iter == 0:
            ref = json.loads(Path('work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/smoke/smoke_results.json').read_text())['records'][0]
            keys = ('loss_rpn_cls', 'loss_rpn_bbox', 'loss_bbox', 'loss_dosl_con',
                    'loss_dosl_intraorth', 'intraorth_support_margin_scale', 'intraorth_support_pair_count')
            if not head.validity_replace_cls:
                keys += ('loss_cls',)
            self.initial_differences = {k: values[k] - ref[k] for k in keys}
            assert all(abs(v) < 1e-5 for v in self.initial_differences.values()), self.initial_differences
            assert values['validity_residual_abs'] == 0
        step = self.optimizer_steps > self.previous_steps
        self.previous_steps = self.optimizer_steps
        scales = [float(h.loss_scaler.get_scale()) for h in runner.hooks
                  if hasattr(h, 'loss_scaler') and hasattr(h.loss_scaler, 'get_scale')]
        if not step:
            assert any(a < b for a, b in zip(scales, self.scales_before))
        for p in head.parameters():
            assert torch.isfinite(p).all()
            if step and p.grad is not None:
                assert torch.isfinite(p.grad).all()
        values.update(head._smoke_output_gradients,
            quality_gradient_norm=head._quality_gradient_norm, amp_optimizer_step=step)
        values['quality_original_gradient_tensors'] = head._quality_original_gradient_tensors
        self.records.append(values)
        (Path(runner.work_dir)/'smoke_records.json').write_text(json.dumps(self.records, indent=2))
        if runner.iter != 9:
            return
        assert self.optimizer_steps > 0
        assert any(r['loss_dosl_intraorth'] > 0 and r['amp_optimizer_step'] for r in self.records)
        assert any(r['validity_residual_abs'] > 0 for r in self.records)
        assert head.validity_weight.norm() > 0
        report = dict(status='passed', iterations=10, seed=3407, deterministic=True,
            actual_intraorth_gradient_route_verified=True, no_quality_con_intraorth_gradient=True,
            auxiliary_isolation_verified=head.validity_detach_scores,
            optimizer_trajectory_identical_claimed=False,
            successful_optimizer_steps=self.optimizer_steps,
            initial_reference_differences_excluding_intentionally_changed_cls=self.initial_differences,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(), records=self.records)
        (Path(runner.work_dir)/'smoke_results.json').write_text(json.dumps(report, indent=2))
        runner.logger.info('DETECTION_QUALITY_SMOKE_PASSED')
        raise SmokeComplete()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config'); parser.add_argument('--work-dir', required=True)
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    output = Path(args.work_dir).resolve(); output.mkdir(parents=True, exist_ok=True)
    cfg.work_dir = str(output)
    cfg.custom_hooks.extend([dict(type='DetectionQualityGradientProbe', priority='VERY_HIGH'),
                             dict(type='DetectionQualitySmokeHook', priority='LOWEST')])
    cfg.log_config.interval = 1
    snapshot = output/'smoke_config.py'; cfg.dump(str(snapshot))
    sys.argv = ['tools/train.py', str(snapshot), '--seed', '3407', '--deterministic',
                '--gpu-id', '0', '--no-validate']
    try:
        runpy.run_path('tools/train.py', run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Did not reach ten smoke iterations')


if __name__ == '__main__':
    main()

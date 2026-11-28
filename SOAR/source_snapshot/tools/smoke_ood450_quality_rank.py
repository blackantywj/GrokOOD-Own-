"""Ten reference-protocol GPU iterations; only the approved rank loss is new."""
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
class QualityRankGradientProbe(EvenReadoutGradientProbe):
    def before_run(self, runner):
        super().before_run(runner)
        roi = runner.model.module.roi_head
        original = roi._bbox_forward_train

        def observe(instance, *args, **kwargs):
            result = original(*args, **kwargs)
            self.rank = result['loss_bbox']['loss_roi_quality_rank']
            self.cls = result['loss_bbox']['loss_cls']
            return result

        roi._bbox_forward_train = types.MethodType(observe, roi)

    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        params = [head.common_fc_cls.weight, head.fc_cls.weight,
                  list(model.backbone.parameters())[-1], head.fc_reg.weight]
        rank = torch.autograd.grad(self.rank, params, retain_graph=True, allow_unused=True)
        assert rank[-1] is None, 'Detached rank geometry must not reach bbox regressor'
        stats = {}
        for name, grad in zip(('common', 'private', 'backbone'), rank[:3]):
            assert grad is not None and torch.isfinite(grad).all()
            stats['rank_'+name+'_gradient_norm'] = float(grad.float().norm())
        # This is a local gradient diagnostic, not a PCGrad modification.
        cls_grad = torch.autograd.grad(self.cls, params[:2], retain_graph=True)
        r = torch.cat([g.float().flatten() for g in rank[:2]])
        c = torch.cat([g.float().flatten() for g in cls_grad])
        stats['rank_cls_head_gradient_cos'] = float(
            torch.dot(r, c)/(r.norm()*c.norm()).clamp_min(1e-30))
        super().after_train_iter(runner)
        head._smoke_output_gradients.update(stats)
        self.rank = self.cls = None


@HOOKS.register_module()
class QualityRankSmokeHook(PrototypeOrbitSmokeHook):
    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        values = dict(runner.outputs['log_vars'])
        assert type(model.roi_head).__name__ == 'PrototypeQualityRankRoIHead'
        assert type(head).__name__ == 'PrototypeEvenReadoutBBoxHead'
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        assert all(math.isfinite(float(v)) for v in values.values())
        assert values['loss_roi_quality_rank'] >= 0
        if runner.iter == 0:
            ref = json.loads(Path('work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/smoke/smoke_results.json').read_text())['records'][0]
            keys = ('loss_rpn_cls', 'loss_rpn_bbox', 'loss_cls', 'loss_bbox',
                    'loss_dosl_con', 'loss_dosl_intraorth', 'intraorth_support_margin_scale',
                    'intraorth_support_pair_count')
            self.initial_differences = {k:float(values[k])-ref[k] for k in keys}
            assert all(abs(v) < 1e-5 for v in self.initial_differences.values()), self.initial_differences
            assert values['rank_edge_count'] == 489
            assert values['rank_reversed_edge_count'] == 164
            assert values['rank_rpn_only_edge_count'] == 326
            assert values['rank_mixed_injected_rpn_edge_count'] == 163
            assert values['rank_positive_roi_count'] == 203
        step = self.optimizer_steps > self.previous_steps
        assert values['rank_edge_count'] == (values['rank_gt_injected_edge_count']
            + values['rank_rpn_only_edge_count'] + values['rank_mixed_injected_rpn_edge_count'])
        self.previous_steps = self.optimizer_steps
        scales = [float(h.loss_scaler.get_scale()) for h in runner.hooks
                  if hasattr(h, 'loss_scaler') and hasattr(h.loss_scaler, 'get_scale')]
        if not step:
            assert any(a < b for a,b in zip(scales,self.scales_before))
        for module in (head.shared_fcs, head.fc_cls, head.fc_reg,
                       head.common_shared_fcs, head.common_fc_cls):
            assert all(p.grad is not None and torch.isfinite(p).all() for p in module.parameters())
            if step:
                assert all(torch.isfinite(p.grad).all() for p in module.parameters())
        record = {k:float(v) for k,v in values.items()
                  if 'loss' in k or k.startswith(('rank_', 'intraorth_', 'proto_'))}
        record.update(head._smoke_output_gradients)
        record.update(amp_optimizer_step=step, amp_scales_after_step=scales)
        self.records.append(record)
        (Path(runner.work_dir)/'smoke_records.json').write_text(json.dumps(self.records, indent=2, allow_nan=False))
        if runner.iter != 9:
            return
        assert self.optimizer_steps > 0
        assert any(r['loss_roi_quality_rank'] > 0 and r['rank_common_gradient_norm'] > 0
                   and r['rank_private_gradient_norm'] > 0 and r['rank_backbone_gradient_norm'] > 0
                   for r in self.records)
        assert any(r['loss_dosl_intraorth'] > 0 and r['amp_optimizer_step'] for r in self.records)
        result = dict(status='passed', iterations=10, seed=3407, deterministic=True,
            actual_intraorth_gradient_route_verified=True, actual_rank_gradient_verified=True,
            extra_trainable_parameters=0, rank_coefficient=1.,
            initial_reference_signed_differences=self.initial_differences,
            successful_optimizer_steps=self.optimizer_steps,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(), records=self.records)
        path = Path(runner.work_dir)/'smoke_results.json'
        path.write_text(json.dumps(result, indent=2, allow_nan=False))
        runner.logger.info('OOD450_QUALITY_RANK_SMOKE_PASSED %s', path)
        raise SmokeComplete()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir', required=True)
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    output = Path(args.work_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg.work_dir = str(output)
    cfg.custom_hooks.extend([
        dict(type='QualityRankGradientProbe', priority='VERY_HIGH'),
        dict(type='QualityRankSmokeHook', priority='LOWEST')])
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

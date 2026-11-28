"""Observe actual IntraOrth gradients before backward, then ten ordinary AMP updates."""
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
from smoke_prototype_split import SmokeComplete
from smoke_prototype_orbit import PrototypeOrbitSmokeHook
from smoke_common_increment_export import CommonIncrementReplaySmoke


@HOOKS.register_module()
class AnchoredIncrementGradientProbe(Hook):
    def before_run(self, runner):
        head = runner.model.module.roi_head.bbox_head
        original = head.loss_dosl
        def observed(instance, *args, **kwargs):
            result = original(*args, **kwargs)
            self.intraorth = result['loss_dosl_intraorth']
            self.con = result['loss_dosl_con']
            return result
        head.loss_dosl = types.MethodType(observed, head)

    def after_train_iter(self, runner):
        head = runner.model.module.roi_head.bbox_head
        common_params = list(head.common_shared_fcs.parameters())+list(head.common_fc_cls.parameters())
        private_params = list(head.shared_fcs.parameters())+list(head.fc_cls.parameters())+[head.private_task_readout]
        params = common_params+private_params
        grads = torch.autograd.grad(self.intraorth, params, retain_graph=True, allow_unused=True)
        common = sum(float(g.norm()) for g in grads[:len(common_params)] if g is not None)
        private = sum(float(g.norm()) for g in grads[len(common_params):] if g is not None)
        assert math.isfinite(common) and private == 0
        assert all(g is None for g in grads[len(common_params):])
        if float(self.intraorth.detach()) > 0:
            assert common > 0
        backbone_name, backbone_param = list(runner.model.module.backbone.named_parameters())[-1]
        backbone_grad = torch.autograd.grad(self.intraorth, backbone_param,
            retain_graph=True, allow_unused=True)[0]
        assert backbone_grad is not None and torch.isfinite(backbone_grad).all()
        backbone_norm = float(backbone_grad.norm())
        if float(self.intraorth.detach()) > 0:
            assert backbone_norm > 0
        detector = torch.autograd.grad(runner.outputs['loss']-self.intraorth-self.con,
                                      params, retain_graph=True, allow_unused=True)
        assert all(g is not None and torch.isfinite(g).all() and g.norm()>0 for g in detector)
        private_cls_index = len(common_params)+len(list(head.shared_fcs.parameters()))
        private_task_grad = head.dual_basis.float().T@detector[private_cls_index].float()
        assert private_task_grad.norm() > 0
        head._smoke_output_gradients = dict(private_task_classifier_gradient_norm=float(private_task_grad.norm()),intraorth_common_norm=common,
            intraorth_private_norm=private, intraorth_backbone_norm=backbone_norm,
            intraorth_backbone_parameter=backbone_name, detector_private_norm=sum(
                float(g.norm()) for g in detector[len(common_params):]))
        self.intraorth = self.con = None


@HOOKS.register_module()
class AnchoredIncrementSmokeHook(PrototypeOrbitSmokeHook):
    def after_train_iter(self, runner):
        head = runner.model.module.roi_head.bbox_head
        values = dict(runner.outputs['log_vars'])
        assert type(head).__name__ == 'PrototypeAnchoredIncrementBBoxHead'
        anchors = list(head.anchor_shared_fcs.parameters())+list(head.anchor_fc_cls.parameters())
        assert all(not p.requires_grad and p.grad is None for p in anchors)
        if runner.iter == 0:
            self.anchor_before = [p.detach().clone() for p in anchors]
            assert values['proto_common_increment_relative_norm'] == 0
        for a,b in zip(self.anchor_before,anchors):
            torch.testing.assert_close(a,b,atol=0,rtol=0)
        assert all(math.isfinite(float(v)) for k, v in values.items() if 'loss' in k or 'proto_' in k)
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
        model = runner.model.module
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        assert values['proto_dual_rank'] == 4
        assert values['proto_dual_orth_error'] < 1e-5
        assert abs(values['proto_dual_common_energy']+values['proto_dual_private_energy']-1) < 1e-5
        if runner.iter == 0:
            reference = json.loads(Path('work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/smoke/smoke_results.json').read_text())['records'][0]
            keys = ('loss_rpn_cls', 'loss_rpn_bbox', 'loss_cls', 'loss_bbox',
                    'loss_dosl_con', 'loss_dosl_intraorth', 'intraorth_support_margin_scale', 'intraorth_support_pair_count')
            self.initial_differences = {k: float(values[k])-reference[k] for k in keys}
            assert all(abs(v) < 1e-5 for v in self.initial_differences.values()), self.initial_differences
        step = self.optimizer_steps > self.previous_steps
        self.previous_steps = self.optimizer_steps
        scales = [float(h.loss_scaler.get_scale()) for h in runner.hooks
                  if hasattr(h, 'loss_scaler') and hasattr(h.loss_scaler, 'get_scale')]
        for module in (head.shared_fcs, head.fc_cls, head.fc_reg, head.common_shared_fcs, head.common_fc_cls):
            grads = [p.grad for p in module.parameters()]
            assert all(g is not None for g in grads)
            if step:
                assert all(torch.isfinite(g).all() for g in grads)
            assert all(torch.isfinite(p).all() for p in module.parameters())
        if not step:
            assert any(a < b for a, b in zip(scales, self.scales_before))
        record = {k: float(v) for k, v in values.items() if 'proto_' in k or 'intraorth_' in k or 'loss' in k}
        record.update(head._smoke_output_gradients)
        record.update(amp_optimizer_step=step, amp_scales_after_step=scales)
        self.records.append(record)
        (Path(runner.work_dir)/'smoke_records.json').write_text(json.dumps(self.records, indent=2, allow_nan=False))
        if runner.iter != 9:
            return
        assert self.optimizer_steps > 0
        assert self.records[-1]['counterfactual_checked']
        assert any(r['proto_common_increment_relative_norm'] > 0 for r in self.records)
        assert any(r['loss_dosl_intraorth'] > 0 and r['amp_optimizer_step'] for r in self.records)
        result = dict(status='passed', iterations=10, seed=3407, deterministic=True,
            actual_intraorth_gradient_route_verified=True, common_only=True, upstream_intraorth=True,
            initial_reference_signed_differences=self.initial_differences,
            successful_optimizer_steps=self.optimizer_steps,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(), records=self.records)
        path = Path(runner.work_dir)/'smoke_results.json'
        path.write_text(json.dumps(result, indent=2, allow_nan=False))
        runner.logger.info('OUTPUT_COORDINATE_SMOKE_PASSED %s', path)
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
        dict(type='AnchoredIncrementGradientProbe', priority='VERY_HIGH'),
        dict(type='CommonIncrementReplaySmoke', priority='VERY_LOW'),
        dict(type='AnchoredIncrementSmokeHook', priority='LOWEST')])
    cfg.log_config.interval = 1
    cfg.checkpoint_config = None
    snapshot = output/'smoke_config.py'
    cfg.dump(str(snapshot))
    sys.argv = ['tools/train.py', str(snapshot), '--seed', '3407',
                '--deterministic', '--gpu-id', '0', '--no-validate']
    try:
        runpy.run_path('tools/train.py', run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Training ended before ten smoke iterations')


if __name__ == '__main__':
    main()

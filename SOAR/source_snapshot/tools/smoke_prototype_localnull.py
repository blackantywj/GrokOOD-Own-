"""Ten real batches proving live IntraOrth and local bbox-subspace protection."""
import argparse
import json
import math
from pathlib import Path
import runpy
import sys
import torch
from mmcv import Config
from mmcv.runner import HOOKS
from smoke_prototype_split import SmokeComplete
from smoke_prototype_orbit import PrototypeOrbitSmokeHook


@HOOKS.register_module()
class PrototypeLocalNullSmokeHook(PrototypeOrbitSmokeHook):
    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        values = dict(runner.outputs['log_vars'])
        assert type(head).__name__ == 'PrototypeLocalNullBBoxHead'
        assert all(math.isfinite(float(v)) for k, v in values.items()
                   if 'loss' in k or 'proto_' in k)
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        assert values['proto_localnull_reconstruction_error'] < 1e-5
        assert values['proto_localnull_orth_error'] < 1e-5
        assert values['proto_localnull_bbox_basis_leak'] < 1e-5
        assert values['proto_localnull_rank'] > 0
        if runner.iter == 0:
            reference = json.loads(Path(
                'work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/'
                'smoke/smoke_results.json').read_text())['records'][0]
            keys = ('loss_rpn_cls', 'loss_rpn_bbox', 'loss_bbox', 'loss_cls',
                    'loss_dosl_con', 'loss_dosl_intraorth', 'intraorth_support_margin_scale',
                    'intraorth_support_pair_count')
            self.initial_differences = {k: float(values[k])-reference[k] for k in keys}
            assert all(abs(v) < 1e-6 for v in self.initial_differences.values()), self.initial_differences
        step = self.optimizer_steps > self.previous_steps
        self.previous_steps = self.optimizer_steps
        scales = [float(h.loss_scaler.get_scale()) for h in runner.hooks
                  if hasattr(h, 'loss_scaler') and hasattr(h.loss_scaler, 'get_scale')]
        for module in (head.shared_fcs, head.fc_cls, head.fc_reg):
            gradients = [p.grad for p in module.parameters()]
            assert all(g is not None for g in gradients)
            if step:
                assert all(torch.isfinite(g).all() for g in gradients)
                assert sum(g.float().square().sum() for g in gradients) > 0
            assert all(torch.isfinite(p).all() for p in module.parameters())
        if not step:
            assert any(a < b for a, b in zip(scales, self.scales_before))
        observed = {k: float(v) for k, v in head._localnull_gradient_stats.items()}
        if values['loss_dosl_intraorth'] > 0:
            assert set(observed) == {'incoming_sq', 'outgoing_sq', 'bbox_leak_sq'}
            if step:
                assert all(math.isfinite(v) for v in observed.values())
                assert observed['incoming_sq'] > 0 and observed['outgoing_sq'] > 0
                assert observed['outgoing_sq'] <= observed['incoming_sq'] * (1 + 1e-5)
                assert observed['bbox_leak_sq'] / observed['outgoing_sq'] < 1e-8
        record = {k: float(v) for k, v in values.items()
                  if 'proto_' in k or 'intraorth_' in k or 'loss' in k}
        # NaN/Inf on AMP-skipped steps is explicitly recorded, not serialized as JSON NaN.
        record.update(amp_optimizer_step=step, amp_scales_before_step=self.scales_before,
            amp_scales_after_step=scales, localnull_gradient_squares_scaled={
                k: v if math.isfinite(v) else str(v) for k, v in observed.items()})
        self.records.append(record)
        (Path(runner.work_dir)/'smoke_records.json').write_text(
            json.dumps(self.records, indent=2, allow_nan=False))
        if runner.iter != 9:
            return
        assert any(r.get('loss_dosl_intraorth', 0) > 0 and r['amp_optimizer_step']
                   for r in self.records)
        assert self.optimizer_steps > 0
        path = Path(runner.work_dir)/'smoke_results.json'
        path.write_text(json.dumps(dict(status='passed', iterations=10,
            seed=3407, deterministic=True, extra_trainable_parameters=0,
            extra_frozen_parameters=0,
            actual_intraorth_gradient_route_verified=True,
            initial_reference_signed_differences=self.initial_differences,
            successful_optimizer_steps=self.optimizer_steps,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
            records=self.records), indent=2, allow_nan=False))
        runner.logger.info('LOCALNULL_SMOKE_PASSED %s', path)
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
    cfg.custom_hooks.append(dict(type='PrototypeLocalNullSmokeHook', priority='LOWEST'))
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

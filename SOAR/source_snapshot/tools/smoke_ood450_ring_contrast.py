"""Ten fresh reference-protocol updates; real new-parameter/IntraOrth gradient gates."""
import argparse
import json
import math
from pathlib import Path
import runpy
import sys

import torch
from mmcv import Config
from mmcv.runner import HOOKS
from smoke_prototype_even_readout import EvenReadoutGradientProbe
from smoke_prototype_orbit import PrototypeOrbitSmokeHook
from smoke_prototype_split import SmokeComplete


@HOOKS.register_module()
class RingContrastGradientProbe(EvenReadoutGradientProbe):
    def after_train_iter(self, runner):
        head = runner.model.module.roi_head.bbox_head
        terms = dict(detector=runner.outputs['loss']-self.intraorth-self.con,
                     con=self.con, intraorth=self.intraorth)
        extra = {}
        for name, term in terms.items():
            gradient = torch.autograd.grad(term, head.ring_gain,
                retain_graph=True, allow_unused=False)[0]
            assert torch.isfinite(gradient).all()
            norm = float(gradient.float().norm())
            if name != 'intraorth' or float(self.intraorth.detach()) > 0:
                assert norm > 0, f'{name} does not reach the new input adapter'
            extra['ring_'+name+'_gradient_norm'] = norm
        super().after_train_iter(runner)
        head._smoke_output_gradients.update(extra)


@HOOKS.register_module()
class RingContrastSmokeHook(PrototypeOrbitSmokeHook):
    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        values = dict(runner.outputs['log_vars'])
        assert type(head).__name__ == 'PrototypeRingContrastBBoxHead'
        assert type(model.roi_head).__name__ == 'PrototypeRingContrastRoIHead'
        assert head._ring_context is None
        assert head.ring_gain.numel() == 256
        assert all(math.isfinite(float(v)) for k, v in values.items()
                   if 'loss' in k or k.startswith(('proto_', 'ring_')))
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        assert values['ring_roi_count'] > 0
        assert values['ring_contrast_relative_rms'] > 0
        assert 0 <= values['ring_outside_fraction'] <= 1
        assert values['proto_dual_orth_error'] < 1e-5
        if runner.iter == 0:
            reference = json.loads(Path('work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/smoke/smoke_results.json').read_text())['records'][0]
            keys = ('loss_rpn_cls', 'loss_rpn_bbox', 'loss_cls', 'loss_bbox',
                    'loss_dosl_con', 'loss_dosl_intraorth', 'intraorth_support_margin_scale', 'intraorth_support_pair_count')
            self.initial_differences = {k: float(values[k])-reference[k] for k in keys}
            assert all(abs(v) < 1e-5 for v in self.initial_differences.values()), self.initial_differences
            assert values['ring_correction_precast_ratio'] == 0
        step = self.optimizer_steps > self.previous_steps
        self.previous_steps = self.optimizer_steps
        scales = [float(h.loss_scaler.get_scale()) for h in runner.hooks
                  if hasattr(h, 'loss_scaler') and hasattr(h.loss_scaler, 'get_scale')]
        assert head.ring_gain.grad is not None
        assert torch.isfinite(head.ring_gain).all()
        if step:
            assert torch.isfinite(head.ring_gain.grad).all()
        else:
            assert any(a < b for a, b in zip(scales, self.scales_before))
        for module in (head.shared_fcs, head.fc_cls, head.fc_reg,
                       head.common_shared_fcs, head.common_fc_cls):
            assert all(p.grad is not None for p in module.parameters())
            assert all(torch.isfinite(p).all() for p in module.parameters())
            if step:
                assert all(torch.isfinite(p.grad).all() for p in module.parameters())
        record = {k: float(v) for k, v in values.items()
                  if 'loss' in k or k.startswith(('ring_', 'proto_', 'intraorth_'))}
        record.update(head._smoke_output_gradients)
        record.update(amp_optimizer_step=step, amp_scales_after_step=scales)
        self.records.append(record)
        (Path(runner.work_dir)/'smoke_records.json').write_text(json.dumps(self.records, indent=2, allow_nan=False))
        if runner.iter != 9:
            return
        assert self.optimizer_steps > 0 and head.ring_gain.norm() > 0
        assert any(r['ring_correction_postcast_ratio'] > 0 for r in self.records)
        assert any(r['loss_dosl_intraorth'] > 0 and r['amp_optimizer_step'] for r in self.records)
        result = dict(status='passed', iterations=10, seed=3407, deterministic=True,
            actual_intraorth_gradient_route_verified=True, actual_ring_gradient_verified=True,
            initial_reference_signed_differences=self.initial_differences,
            successful_optimizer_steps=self.optimizer_steps,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(), records=self.records)
        path = Path(runner.work_dir)/'smoke_results.json'
        path.write_text(json.dumps(result, indent=2, allow_nan=False))
        runner.logger.info('OOD450_RING_SMOKE_PASSED %s', path)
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
        dict(type='RingContrastGradientProbe', priority='VERY_HIGH'),
        dict(type='RingContrastSmokeHook', priority='LOWEST')])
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

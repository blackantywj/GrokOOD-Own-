"""Ten real AMP batches with exact initial reference and radius checks."""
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
class PrototypeRadiusSmokeHook(PrototypeOrbitSmokeHook):
    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        values = dict(runner.outputs['log_vars'])
        assert all(math.isfinite(float(v)) for k, v in values.items()
                   if 'loss' in k or 'proto_' in k)
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (0.08, 0.10)
        assert head.radius_reference_ready.item() and head.radius_basis_ready.item()
        assert head._radius_reference_embedding is None
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        frozen = (tuple(head.reference_shared_fcs.parameters()) +
                  tuple(head.reference_fc_cls.parameters()))
        assert all(not p.requires_grad and p.grad is None for p in frozen)
        if runner.iter == 0:
            self.reference_weights = [p.detach().clone() for p in frozen]
            self.basis = head.radius_basis.detach().clone()
            reference = json.loads(Path(
                'work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/'
                'smoke/smoke_results.json').read_text())['records'][0]
            keys = ['loss_rpn_cls', 'loss_rpn_bbox', 'loss_cls', 'loss_bbox',
                    'loss_dosl_con', 'loss_dosl_intraorth', 'intraorth_support_margin_scale',
                    'intraorth_support_pair_count', 'intraorth_label_hit_rate']
            self.initial_parity = {k: abs(float(values[k])-reference[k]) for k in keys}
            assert all(delta < 1e-6 for delta in self.initial_parity.values()), self.initial_parity
            assert values['proto_radius_factual_relative_change'] == 0
        for expected, actual in zip(self.reference_weights, frozen):
            assert torch.equal(expected, actual), 'Frozen reference weights changed'
        assert torch.equal(self.basis, head.radius_basis), 'Frozen basis changed'
        assert values['proto_radius_basis_rank'] == 4
        assert values['proto_radius_degenerate_fraction'] == 0
        for key in ('orth_error', 'reconstruction_error', 'retention_error'):
            assert values['proto_radius_'+key] < 1e-5, (key, values)
        assert abs(values['proto_radius_common_energy'] +
                   values['proto_radius_private_energy'] - 1.) < 1e-4
        step_happened = self.optimizer_steps > self.previous_steps
        self.previous_steps = self.optimizer_steps
        nonfinite_modules = []
        for name, module in (('shared_fcs', head.shared_fcs),
                             ('fc_cls', head.fc_cls), ('fc_reg', head.fc_reg)):
            gradients = [p.grad for p in module.parameters()]
            assert all(g is not None for g in gradients)
            if not all(torch.isfinite(g).all() for g in gradients):
                nonfinite_modules.append(name)
                assert not step_happened
            elif step_happened:
                assert sum(g.float().square().sum() for g in gradients) > 0
            assert all(torch.isfinite(p).all() for p in module.parameters())
        scales_after = [float(h.loss_scaler.get_scale()) for h in runner.hooks
                        if hasattr(h, 'loss_scaler') and hasattr(h.loss_scaler, 'get_scale')]
        if not step_happened:
            assert any(after < before for before, after in zip(self.scales_before, scales_after))
        record = {k: float(v) for k, v in values.items()
                  if 'proto_' in k or 'intraorth_' in k or 'loss' in k}
        record.update(amp_optimizer_step=step_happened,
                      amp_nonfinite_head_modules=nonfinite_modules,
                      amp_scales_after_step=scales_after)
        self.records.append(record)
        (Path(runner.work_dir)/'smoke_records.json').write_text(json.dumps(self.records, indent=2))
        if runner.iter != 9:
            return
        assert any(r.get('loss_dosl_intraorth', 0) > 0 for r in self.records)
        assert any(r['proto_radius_factual_relative_change'] > 0 for r in self.records)
        assert self.optimizer_steps > 0
        path = Path(runner.work_dir)/'smoke_results.json'
        path.write_text(json.dumps(dict(status='passed', iterations=10,
            seed=3407, deterministic=True, extra_trainable_parameters=0,
            extra_frozen_parameters=sum(p.numel() for p in frozen),
            initial_reference_absolute_differences=self.initial_parity,
            successful_optimizer_steps=self.optimizer_steps,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
            records=self.records), indent=2))
        runner.logger.info('PROTOTYPE_RADIUS_SMOKE_PASSED %s', path)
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
    cfg.custom_hooks.append(dict(type='PrototypeRadiusSmokeHook', priority='LOWEST'))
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

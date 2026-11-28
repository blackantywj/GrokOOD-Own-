"""Ten real batches with coherent prototype/detail and original box path."""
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
class PrototypeCoherentAlignedSmokeHook(PrototypeOrbitSmokeHook):
    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        values = dict(runner.outputs['log_vars'])
        assert all(math.isfinite(float(v)) for k, v in values.items()
                   if 'loss' in k or 'proto_' in k)
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        assert head._aligned_map is None and head._aligned_feature is None
        assert head._coherent_common is None
        assert not model.roi_head._align_active
        assert model.roi_head._image_shapes is None
        assert values['proto_boxalign_roi_count'] > 0
        assert values['proto_saliency_orth_error'] < 1e-5
        assert values['proto_saliency_reconstruction_error'] < 1e-5
        assert abs(values['proto_saliency_common_energy']+
                   values['proto_saliency_private_energy']-1.) < 1e-4
        frozen = tuple(head.reference_shared_fcs.parameters())
        assert all(not p.requires_grad and p.grad is None for p in frozen)
        if runner.iter == 0:
            self.frozen_values = [p.detach().clone() for p in frozen]
            self.attribution_weight = head.coherent_classifier_weight.clone()
            reference = json.loads(Path(
                'work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/'
                'smoke/smoke_results.json').read_text())['records'][0]
            keys = ('loss_rpn_cls', 'loss_rpn_bbox', 'loss_bbox', 'loss_cls',
                    'loss_dosl_con', 'loss_dosl_intraorth', 'intraorth_support_margin_scale')
            self.initial_differences = {k: float(values[k])-reference[k] for k in keys}
            assert all(abs(self.initial_differences[k]) < 1e-6
                       for k in ('loss_rpn_cls', 'loss_rpn_bbox', 'loss_bbox'))
        for a, b in zip(self.frozen_values, frozen):
            assert torch.equal(a, b), 'Frozen attribution changed'
        assert torch.equal(self.attribution_weight, head.coherent_classifier_weight)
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
        auxiliary_norm = float(head._coherent_gradient_stats['common_input_norm'])
        assert not step or math.isfinite(auxiliary_norm)
        record = {k: float(v) for k, v in values.items()
                  if 'proto_' in k or 'intraorth_' in k or 'loss' in k}
        record.update(amp_optimizer_step=step, amp_scales_after_step=scales,
            auxiliary_common_gradient_norm=auxiliary_norm if math.isfinite(auxiliary_norm) else None)
        self.records.append(record)
        (Path(runner.work_dir)/'smoke_records.json').write_text(json.dumps(self.records, indent=2))
        if runner.iter != 9:
            return
        assert any(r.get('loss_dosl_intraorth', 0) > 0 for r in self.records)
        assert any(r['proto_coherent_crop_change'] > 0 for r in self.records)
        assert any((r['auxiliary_common_gradient_norm'] or 0) > 0 for r in self.records
                   if r['amp_optimizer_step'])
        assert self.optimizer_steps > 0
        path = Path(runner.work_dir)/'smoke_results.json'
        path.write_text(json.dumps(dict(status='passed', iterations=10,
            seed=3407, deterministic=True, extra_trainable_parameters=0,
            extra_frozen_parameters=sum(p.numel() for p in frozen),
            initial_reference_signed_differences=self.initial_differences,
            successful_optimizer_steps=self.optimizer_steps,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(), records=self.records), indent=2))
        runner.logger.info('PROTOTYPE_COHERENT_ALIGNED_SMOKE_PASSED %s', path)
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
    cfg.custom_hooks.append(dict(type='PrototypeCoherentAlignedSmokeHook', priority='LOWEST'))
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

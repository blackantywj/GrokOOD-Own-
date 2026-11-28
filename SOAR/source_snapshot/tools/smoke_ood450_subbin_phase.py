"""Fixed TRAIN-prefix observability plus ten unchanged-protocol AMP updates."""
import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import runpy
import sys
import types

import torch
from mmcv import Config
from mmcv.runner import HOOKS
from ood450_subbin_observability import analyze_subbin_observability
from smoke_prototype_even_readout import EvenReadoutGradientProbe
from smoke_prototype_orbit import PrototypeOrbitSmokeHook
from smoke_prototype_split import SmokeComplete


@HOOKS.register_module()
class SubbinPhaseGradientProbe(EvenReadoutGradientProbe):
    def before_run(self, runner):
        super().before_run(runner)
        roi_head = runner.model.module.roi_head
        head = roi_head.bbox_head
        self.layer_contract = [dict(spatial_scale=layer.spatial_scale,
            aligned=layer.aligned, sampling_ratio=layer.sampling_ratio,
            output_size=tuple(layer.output_size), pool_mode=layer.pool_mode)
            for layer in roi_head.subbin_roi_layers]
        assert all(row['aligned'] and row['sampling_ratio'] == 0
                   and row['pool_mode'] == 'avg' for row in self.layer_contract)
        self.observations = []
        self.bbox = self.cls = None
        self.prefix_phase = []
        self.private_input = None
        original = head.loss

        def observed(instance, *args, **kwargs):
            result = original(*args, **kwargs)
            self.bbox, self.cls = result['loss_bbox'], result['loss_cls']
            return result

        head.loss = types.MethodType(observed, head)

        def capture_private_input(module, inputs):
            if runner.iter == 0:
                self.private_input = inputs[0]

        head.shared_fcs[0].register_forward_pre_hook(capture_private_input)

        def inspect_prefix(extractor, inputs, coarse):
            if runner.iter != 0 or self.observations:
                return None
            features, rois = inputs[:2]
            fine = head._subbin_context
            assert fine is not None and len(rois) >= 4
            levels = extractor.map_roi_levels(rois.float(), len(features))
            # Fixed prefix, no search for favorable geometry or labels.
            for index in range(4):
                level = int(levels[index])
                layer = roi_head.subbin_roi_layers[level]
                image_id = int(rois[index, 0])
                analysis = analyze_subbin_observability(
                    features[level][image_id], rois[index, 1:],
                    spatial_scale=layer.spatial_scale, bins=roi_head.subbin_bins,
                    aligned=layer.aligned, sampling_ratio=layer.sampling_ratio)
                # SingleRoIExtractor applies out_fp16=True after FP32 pooling.
                # Compare the analytic operator to the underlying FP32 kernel,
                # then prove its FP16 cast equals the actual model input.
                with torch.no_grad(), torch.autocast('cuda', enabled=False):
                    pooled7 = extractor.roi_layers[level](
                        features[level].float(), rois[index:index+1].float())[0]
                torch.testing.assert_close(pooled7.to(coarse.dtype), coarse[index],
                                           atol=0, rtol=0)
                actual7 = pooled7.detach().double().cpu()
                actual14 = fine[index].detach().double().cpu()
                error7 = (analysis['pooled7']-actual7).square().mean().sqrt().item()
                error14 = (analysis['pooled14']-actual14).square().mean().sqrt().item()
                stats = dict(analysis['metrics'], roi_index=index, image_index=image_id,
                    fpn_level=level, roi=rois[index].detach().cpu().tolist(),
                    replay7_rms_error=error7, replay14_rms_error=error14,
                    original_coarse_dtype=str(coarse.dtype),
                    coarse_cast_exactly_matches=True,
                    coarse_quantization_rms=float((actual7-
                        coarse[index].detach().double().cpu()).square().mean().sqrt()))
                scale = max(stats['coarse_rms'], stats['detail_rms'], 1e-12)
                assert max(error7, error14) < 1e-4*scale, stats
                # This gate separates algebraic residual from FP32 replay
                # error. It does NOT show semantic or generalization value.
                stats['nonredundant_above_numeric_error'] = (
                    stats['new_detail_rms'] > max(10*max(error7, error14), 1e-6*scale))
                self.observations.append(stats)
                self.prefix_phase.append({key: analysis[key] for key in
                    ('phase', 'new_phase', 'recoverable_phase')})
            payload = dict(date=datetime.now().astimezone().isoformat(),
                dataset=runner.data_loader.dataset.ann_file,
                scope='first four sampled RoIs, first TRAIN batch, no cherry-picking',
                interpretation='Linear-sampling observability, not semantic/OOD evidence',
                layers=self.layer_contract, records=self.observations)
            (Path(runner.work_dir)/'train_observability.json').write_text(
                json.dumps(payload, indent=2, allow_nan=False))
            assert any(x['nonredundant_above_numeric_error'] for x in self.observations), (
                'No identifiable extra signal in fixed TRAIN prefix; do not train automatically')
            return None

        roi_head.bbox_roi_extractor.register_forward_hook(inspect_prefix)

    def after_train_iter(self, runner):
        head = runner.model.module.roi_head.bbox_head
        extra = {}
        if runner.iter == 0:
            gradient = torch.autograd.grad(self.bbox, self.private_input,
                retain_graph=True, allow_unused=False)[0]
            gradient = gradient[:4].detach().double().cpu().reshape(
                4, head.in_channels, head.roi_feat_size[0], head.roi_feat_size[1])
            pieces = {}
            for key in ('phase', 'new_phase', 'recoverable_phase'):
                phase = torch.stack([item[key] for item in self.prefix_phase])
                pieces[key] = torch.einsum('nchw,ndhw->cd', gradient, phase)
            torch.testing.assert_close(pieces['phase'],
                pieces['new_phase']+pieces['recoverable_phase'], atol=1e-10, rtol=1e-8)
            assert pieces['new_phase'].norm() > 0, 'Extra signal has no prefix bbox gradient'
            for key, value in pieces.items():
                extra['subbin_prefix_bbox_'+key+'_gradient_norm'] = float(value.norm())
            total, new = pieces['phase'].flatten(), pieces['new_phase'].flatten()
            extra['subbin_prefix_bbox_new_total_cos'] = float(
                torch.dot(new, total)/(new.norm()*total.norm()).clamp_min(1e-30))
            report = Path(runner.work_dir)/'train_observability.json'
            payload = json.loads(report.read_text())
            payload['prefix_bbox_weight_gradient_decomposition'] = extra.copy()
            payload['gradient_interpretation'] = (
                'First-four-RoI contribution to bbox dL/dW, not full batch; '
                'new/recoverable components may cancel, even on a constant field; '
                'this is an unrestricted pixel-space sampling decomposition, '
                'not unpredictability under the actual feature distribution or proof of useful learning')
            report.write_text(json.dumps(payload, indent=2, allow_nan=False))
            self.prefix_phase = []
            self.private_input = None
        for name, term in dict(cls=self.cls, bbox=self.bbox, con=self.con,
                               intraorth=self.intraorth).items():
            gradient = torch.autograd.grad(term, head.phase_weight,
                retain_graph=True, allow_unused=True)[0]
            if name == 'intraorth':
                assert gradient is None, 'IntraOrth must not directly update private phase'
                norm = 0.
            else:
                assert gradient is not None and torch.isfinite(gradient).all()
                norm = float(gradient.float().norm())
                if name == 'con':
                    # At zero private readout, CON has only a small radial
                    # private derivative. The unscaled probe can underflow at
                    # FP16 intermediates although real AMP backward is scaled.
                    # Observe the actual scaler, do not modify any training
                    # loss, its weight, parameter gradients or optimizer step.
                    scales = [float(h.loss_scaler.get_scale()) for h in runner.hooks
                              if hasattr(h, 'loss_scaler') and hasattr(h.loss_scaler, 'get_scale')]
                    assert scales and len(set(scales)) == 1
                    probe_scale = scales[0]
                    scaled = torch.autograd.grad(term*probe_scale, head.phase_weight,
                        retain_graph=True, allow_unused=False)[0].float()/probe_scale
                    assert torch.isfinite(scaled).all()
                    extra['subbin_con_scaled_gradient_norm'] = float(scaled.norm())
                    extra['subbin_con_diagnostic_amp_scale'] = probe_scale
                else:
                    assert norm > 0, f'{name} does not reach private phase'
            extra['subbin_'+name+'_gradient_norm'] = norm
        super().after_train_iter(runner)
        head._smoke_output_gradients.update(extra)
        self.bbox = self.cls = None


@HOOKS.register_module()
class SubbinPhaseSmokeHook(PrototypeOrbitSmokeHook):
    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        values = dict(runner.outputs['log_vars'])
        assert type(head).__name__ == 'PrototypeSubbinPhaseBBoxHead'
        assert type(model.roi_head).__name__ == 'PrototypeSubbinPhaseRoIHead'
        assert head._subbin_context is None and head._subbin_original is None
        assert head.phase_weight.numel() == 196608
        assert all(math.isfinite(float(v)) for k, v in values.items()
                   if 'loss' in k or k.startswith(('proto_', 'subbin_')))
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        assert values['subbin_roi_count'] > 0 and values['subbin_detail_relative_rms'] > 0
        assert values['proto_dual_orth_error'] < 1e-5
        if runner.iter == 0:
            reference = json.loads(Path('work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/smoke/smoke_results.json').read_text())['records'][0]
            keys = ('loss_rpn_cls', 'loss_rpn_bbox', 'loss_cls', 'loss_bbox',
                    'loss_dosl_con', 'loss_dosl_intraorth', 'intraorth_support_margin_scale', 'intraorth_support_pair_count')
            self.initial_differences = {k: float(values[k])-reference[k] for k in keys}
            assert all(abs(v) < 1e-5 for v in self.initial_differences.values()), self.initial_differences
            assert values['subbin_correction_precast_ratio'] == 0
        step = self.optimizer_steps > self.previous_steps
        self.previous_steps = self.optimizer_steps
        scales = [float(h.loss_scaler.get_scale()) for h in runner.hooks
                  if hasattr(h, 'loss_scaler') and hasattr(h.loss_scaler, 'get_scale')]
        assert head.phase_weight.grad is not None and torch.isfinite(head.phase_weight).all()
        if step:
            assert torch.isfinite(head.phase_weight.grad).all()
        else:
            assert any(a < b for a, b in zip(scales, self.scales_before))
        for module in (head.shared_fcs, head.fc_cls, head.fc_reg,
                       head.common_shared_fcs, head.common_fc_cls):
            assert all(p.grad is not None and torch.isfinite(p).all() for p in module.parameters())
            if step:
                assert all(torch.isfinite(p.grad).all() for p in module.parameters())
        record = {k: float(v) for k, v in values.items()
                  if 'loss' in k or k.startswith(('subbin_', 'proto_', 'intraorth_'))}
        record.update(head._smoke_output_gradients)
        record.update(amp_optimizer_step=step, amp_scales_after_step=scales)
        self.records.append(record)
        (Path(runner.work_dir)/'smoke_records.json').write_text(json.dumps(self.records, indent=2, allow_nan=False))
        if runner.iter != 9:
            return
        assert self.optimizer_steps > 0 and head.phase_weight.norm() > 0
        assert any(r['subbin_correction_postcast_ratio'] > 0 for r in self.records)
        assert any(r['loss_dosl_intraorth'] > 0 and r['amp_optimizer_step'] for r in self.records)
        result = dict(status='passed', iterations=10, seed=3407, deterministic=True,
            actual_intraorth_gradient_route_verified=True, actual_subbin_gradient_verified=True,
            con_gradient_connected=True,
            con_scaled_nonzero_iterations=sum(
                row['subbin_con_scaled_gradient_norm'] > 0 for row in self.records),
            initial_reference_signed_differences=self.initial_differences,
            successful_optimizer_steps=self.optimizer_steps,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(), records=self.records)
        path = Path(runner.work_dir)/'smoke_results.json'
        path.write_text(json.dumps(result, indent=2, allow_nan=False))
        runner.logger.info('OOD450_SUBBIN_SMOKE_PASSED %s', path)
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
        dict(type='SubbinPhaseGradientProbe', priority='VERY_HIGH'),
        dict(type='SubbinPhaseSmokeHook', priority='LOWEST')])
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

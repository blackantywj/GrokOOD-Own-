"""Ten real batches; fixed task coordinates and live private-geometry path."""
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
class PrototypeGeometryPrivateSmokeHook(PrototypeOrbitSmokeHook):
    def before_run(self, runner):
        super().before_run(runner)
        roi = runner.model.module.roi_head
        def observe_map(module, args, output):
            if output.requires_grad:
                name = 'aligned' if roi._extracting_aligned else 'original'
                def observe_gradient(gradient):
                    self.map_gradient_norms[name] = float(gradient.float().norm())
                output.register_hook(observe_gradient)
        self._map_handle = roi.bbox_roi_extractor.register_forward_hook(observe_map)

    def before_train_iter(self, runner):
        super().before_train_iter(runner)
        self.map_gradient_norms = {}

    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        values = dict(runner.outputs['log_vars'])
        assert all(math.isfinite(float(v)) for k,v in values.items()
                   if 'loss' in k or 'proto_' in k)
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        assert head._aligned_map is None and head._aligned_feature is None
        assert head._geometry_aligned_embedding is None
        assert not model.roi_head._align_active
        assert model.roi_head._image_shapes is None
        assert values['proto_boxalign_roi_count'] > 0
        assert values['proto_geometry_basis_rank'] == 4
        for name in ('orth_error','reconstruction_error','task_coordinate_error'):
            assert values['proto_geometry_'+name] < 1e-5
        # FP16 rounding is measured AFTER conversion, not hidden by FP32 stats.
        assert values['proto_geometry_output_task_error'] < 1e-3
        if runner.iter == 0:
            self.basis = head.geometry_basis.clone()
            reference = json.loads(Path(
                'work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/'
                'smoke/smoke_results.json').read_text())['records'][0]
            keys = ('loss_rpn_cls','loss_rpn_bbox','loss_bbox','loss_cls',
                    'loss_dosl_con','loss_dosl_intraorth','intraorth_support_margin_scale')
            self.initial_differences = {k:float(values[k])-reference[k] for k in keys}
            assert all(abs(self.initial_differences[k]) < 1e-6
                       for k in ('loss_rpn_cls','loss_rpn_bbox','loss_bbox'))
        assert torch.equal(self.basis, head.geometry_basis)
        step = self.optimizer_steps > self.previous_steps
        self.previous_steps = self.optimizer_steps
        scales = [float(h.loss_scaler.get_scale()) for h in runner.hooks
                  if hasattr(h,'loss_scaler') and hasattr(h.loss_scaler,'get_scale')]
        for module in (head.shared_fcs,head.fc_cls,head.fc_reg):
            gradients = [p.grad for p in module.parameters()]
            assert all(g is not None for g in gradients)
            if step:
                assert all(torch.isfinite(g).all() for g in gradients)
                assert sum(g.float().square().sum() for g in gradients) > 0
            assert all(torch.isfinite(p).all() for p in module.parameters())
        if not step:
            assert any(a < b for a,b in zip(scales,self.scales_before))
        for name in ('original','aligned'):
            assert name in self.map_gradient_norms
            if step:
                assert math.isfinite(self.map_gradient_norms[name])
                assert self.map_gradient_norms[name] > 0
        record = {k:float(v) for k,v in values.items()
                  if 'proto_' in k or 'intraorth_' in k or 'loss' in k}
        record.update(amp_optimizer_step=step,amp_scales_after_step=scales,
            map_gradient_norms={k:v if math.isfinite(v) else None
                                for k,v in self.map_gradient_norms.items()})
        self.records.append(record)
        (Path(runner.work_dir)/'smoke_records.json').write_text(json.dumps(self.records,indent=2))
        if runner.iter != 9:
            return
        assert any(r.get('loss_dosl_intraorth',0)>0 for r in self.records)
        assert any(r['proto_geometry_relative_change']>0 for r in self.records)
        assert self.optimizer_steps > 0
        path = Path(runner.work_dir)/'smoke_results.json'
        path.write_text(json.dumps(dict(status='passed',iterations=10,
            seed=3407,deterministic=True,extra_trainable_parameters=0,
            extra_frozen_parameters=0,
            initial_reference_signed_differences=self.initial_differences,
            successful_optimizer_steps=self.optimizer_steps,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),records=self.records),indent=2))
        runner.logger.info('PROTOTYPE_GEOMETRY_PRIVATE_SMOKE_PASSED %s',path)
        raise SmokeComplete()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir',required=True)
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    output = Path(args.work_dir).resolve()
    output.mkdir(parents=True,exist_ok=True)
    cfg.work_dir = str(output)
    cfg.custom_hooks.append(dict(type='PrototypeGeometryPrivateSmokeHook',priority='LOWEST'))
    cfg.log_config.interval = 1
    cfg.checkpoint_config = None
    snapshot = output/'smoke_config.py'
    cfg.dump(str(snapshot))
    sys.argv = ['tools/train.py',str(snapshot),'--seed','3407',
                '--deterministic','--gpu-id','0','--no-validate']
    try:
        runpy.run_path('tools/train.py',run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Training ended before ten smoke iterations')


if __name__ == '__main__':
    main()


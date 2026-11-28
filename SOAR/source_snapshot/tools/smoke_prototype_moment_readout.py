"""Ten real AMP batches: exact initial reference and all gradient routes."""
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
from smoke_prototype_even_readout import EvenReadoutGradientProbe


@HOOKS.register_module()
class MomentReadoutGradientProbe(EvenReadoutGradientProbe):
    def after_train_iter(self, runner):
        head = runner.model.module.roi_head.bbox_head
        factor = head.private_moments.factors
        grad = torch.autograd.grad(self.intraorth, factor, retain_graph=True, allow_unused=True)[0]
        assert grad is None, 'IntraOrth must not directly train moment factors'
        norms = {}
        for name, loss in [('detector',runner.outputs['loss']-self.intraorth-self.con),('con',self.con)]:
            grad = torch.autograd.grad(loss, factor, retain_graph=True)[0]
            assert torch.isfinite(grad).all() and grad.norm() > 0
            norms['moment_'+name+'_grad_norm'] = float(grad.norm())
        super().after_train_iter(runner)
        head._smoke_output_gradients.update(norms)


@HOOKS.register_module()
class MomentReadoutSmokeHook(PrototypeOrbitSmokeHook):
    def after_train_iter(self, runner):
        head = runner.model.module.roi_head.bbox_head
        assert type(head).__name__ == 'PrototypeMomentReadoutBBoxHead'
        values = dict(runner.outputs['log_vars'])
        assert all(math.isfinite(float(v)) for k,v in values.items() if 'loss' in k or 'proto_' in k)
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert (head.dosl_lambda_con,head.dosl_lambda_intraorth) == (.08,.10)
        assert all(p.requires_grad for p in runner.model.module.backbone.parameters())
        assert not any(p.requires_grad for p in runner.model.module.text_encoder.parameters())
        if runner.iter == 0:
            reference = json.loads(Path('work_dirs/sliprs_l_vehicle_freight_protoevenreadout_polyak_e1_20260927/smoke/smoke_results.json').read_text())['records'][0]
            keys = ('loss_rpn_cls','loss_rpn_bbox','loss_cls','loss_bbox','loss_dosl_con','loss_dosl_intraorth','intraorth_support_margin_scale','intraorth_support_pair_count')
            self.initial_differences = {k:float(values[k])-reference[k] for k in keys}
            assert all(abs(v)<1e-5 for v in self.initial_differences.values()), self.initial_differences
            assert values['proto_moment_relative_change'] == 0
        step = self.optimizer_steps > self.previous_steps
        self.previous_steps = self.optimizer_steps
        scales = [float(h.loss_scaler.get_scale()) for h in runner.hooks if hasattr(h,'loss_scaler') and hasattr(h.loss_scaler,'get_scale')]
        for p in head.parameters():
            assert torch.isfinite(p).all()
        assert head.private_moments.factors.grad is not None
        if step:
            assert torch.isfinite(head.private_moments.factors.grad).all()
        else:
            assert any(a<b for a,b in zip(scales,self.scales_before))
        record = {k:float(v) for k,v in values.items() if 'loss' in k or 'proto_' in k or 'intraorth_' in k}
        record.update(head._smoke_output_gradients)
        record.update(amp_optimizer_step=step,amp_scales_after_step=scales)
        self.records.append(record)
        (Path(runner.work_dir)/'smoke_records.json').write_text(json.dumps(self.records,indent=2,allow_nan=False))
        if runner.iter != 9:
            return
        assert self.optimizer_steps > 0
        assert any(r['loss_dosl_intraorth']>0 and r['amp_optimizer_step'] for r in self.records)
        assert any(r['proto_moment_relative_change']>0 for r in self.records)
        result = dict(status='passed',iterations=10,seed=3407,deterministic=True,
            successful_optimizer_steps=self.optimizer_steps,
            initial_reference_signed_differences=self.initial_differences,
            extra_trainable_parameters=head.private_moments.factors.numel(),
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),records=self.records)
        (Path(runner.work_dir)/'smoke_results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        raise SmokeComplete()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir',required=True)
    args=parser.parse_args()
    cfg=Config.fromfile(args.config)
    output=Path(args.work_dir).resolve()
    output.mkdir(parents=True,exist_ok=True)
    cfg.work_dir=str(output)
    cfg.custom_hooks.extend([dict(type='MomentReadoutGradientProbe',priority='VERY_HIGH'),dict(type='MomentReadoutSmokeHook',priority='LOWEST')])
    cfg.log_config.interval=1
    snapshot=output/'smoke_config.py'
    cfg.dump(str(snapshot))
    sys.argv=['tools/train.py',str(snapshot),'--seed','3407','--deterministic','--gpu-id','0','--no-validate']
    try:
        runpy.run_path('tools/train.py',run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Training ended before ten batches')


if __name__=='__main__':
    main()

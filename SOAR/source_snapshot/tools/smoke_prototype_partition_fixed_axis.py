"""Ten real reference AMP batches, moving partition gradients and geometry checked."""
import argparse
import json
import math
from pathlib import Path
import runpy
import sys
import types
import torch
from mmcv import Config
from mmcv.runner import HOOKS,Hook
from smoke_prototype_even_readout import EvenReadoutGradientProbe
from smoke_prototype_orbit import PrototypeOrbitSmokeHook
from smoke_prototype_split import SmokeComplete
from train_with_partition_export import observe_partition


@HOOKS.register_module()
class FixedAxisPartitionReplaySmoke(Hook):
    def before_run(self,runner):
        head=runner.model.module.roi_head.bbox_head
        forward=head.forward
        def capture(instance,x,texts,rois,*args,**kwargs):
            if runner.iter==9:
                self.inputs=(x.detach().clone(),texts[0].detach().clone(),rois.detach().clone())
            return forward(x,texts,rois,*args,**kwargs)
        head.forward=types.MethodType(capture,head)

    def after_train_iter(self,runner):
        if runner.iter!=9:
            return
        head=runner.model.module.roi_head.bbox_head
        modes={m:m.training for m in head.modules()}
        records=[]
        parameter=head.partition_transport.detach().clone()
        try:
            head.eval()
            with torch.no_grad(),torch.autocast('cuda'):
                expected=head.forward_test(*self.inputs)
                actual=observe_partition(type(head).forward_test,records)(head,*self.inputs)
            for a,b in zip(actual,expected):
                torch.testing.assert_close(a,b,atol=0,rtol=0)
            torch.testing.assert_close(head.partition_transport,parameter,atol=0,rtol=0)
            assert len(records)==1
            head._smoke_output_gradients['counterfactual_checked']=True
        finally:
            for m,flag in modes.items():
                m.training=flag
            self.inputs=None


@HOOKS.register_module()
class FixedAxisPartitionGradientProbe(EvenReadoutGradientProbe):
    def after_train_iter(self,runner):
        head=runner.model.module.roi_head.bbox_head
        p=head.partition_transport
        assert torch.autograd.grad(self.intraorth,p,retain_graph=True,allow_unused=True)[0] is None
        gradients={}
        for name,term in (('detector',runner.outputs['loss']-self.intraorth-self.con),('con',self.con)):
            grad=torch.autograd.grad(term,p,retain_graph=True)[0]
            assert torch.isfinite(grad).all()
            gradients['partition_'+name+'_grad_norm']=float(grad.norm())
        super().after_train_iter(runner)
        head._smoke_output_gradients.update(gradients)


@HOOKS.register_module()
class FixedAxisPartitionSmokeHook(PrototypeOrbitSmokeHook):
    def after_train_iter(self,runner):
        model=runner.model.module
        head=model.roi_head.bbox_head
        values=dict(runner.outputs['log_vars'])
        assert type(head).__name__=='PrototypePartitionFixedAxisBBoxHead'
        assert head.dosl_intraorth_mode=='instance_topquality_frozenvisualaxis_margin'
        assert (head.dosl_lambda_con,head.dosl_lambda_intraorth)==(.08,.10)
        assert head.partition_transport.numel()==2048
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        assert all(math.isfinite(float(v)) for k,v in values.items() if 'loss' in k or 'proto_' in k)
        assert values['proto_partition_orth_error']<1e-5
        assert values['proto_private_group_task_overlap']<1e-5
        assert values['intraorth_adaptive_axis_active']==0
        anchors=torch.stack((head.frozen_visual_pos_proto,head.frozen_visual_neg_proto,head.frozen_visual_task_axis))
        if runner.iter==0:
            self.original_intraorth_anchors=anchors.detach().clone()
        torch.testing.assert_close(anchors,self.original_intraorth_anchors,atol=0,rtol=0)
        if runner.iter==0:
            ref=json.loads(Path('work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/smoke/smoke_results.json').read_text())['records'][0]
            keys=('loss_rpn_cls','loss_rpn_bbox','loss_cls','loss_bbox','loss_dosl_con',
                  'loss_dosl_intraorth','intraorth_support_margin_scale','intraorth_support_pair_count')
            self.initial_differences={k:float(values[k])-ref[k] for k in keys}
            assert all(abs(v)<1e-5 for v in self.initial_differences.values()),self.initial_differences
        step=self.optimizer_steps>self.previous_steps
        self.previous_steps=self.optimizer_steps
        scales=[float(h.loss_scaler.get_scale()) for h in runner.hooks
                if hasattr(h,'loss_scaler') and hasattr(h.loss_scaler,'get_scale')]
        parameters=[head.partition_transport,head.private_task_readout]
        for module in (head.shared_fcs,head.fc_cls,head.fc_reg,head.common_shared_fcs,head.common_fc_cls):
            parameters+=list(module.parameters())
        for p in parameters:
            assert p.grad is not None and torch.isfinite(p).all()
            if step:
                assert torch.isfinite(p.grad).all()
        if not step:
            assert any(a<b for a,b in zip(scales,self.scales_before))
        record={k:float(v) for k,v in values.items() if 'proto_' in k or 'intraorth_' in k or 'loss' in k}
        record.update(head._smoke_output_gradients)
        record.update(amp_optimizer_step=step,amp_scales_after_step=scales)
        self.records.append(record)
        (Path(runner.work_dir)/'smoke_records.json').write_text(json.dumps(self.records,indent=2,allow_nan=False))
        if runner.iter!=9:
            return
        assert record['counterfactual_checked']
        assert self.optimizer_steps>0 and head.partition_transport.norm()>0
        assert any(r['loss_dosl_intraorth']>0 and r['amp_optimizer_step'] for r in self.records)
        assert any(r['proto_partition_basis_change']>0 for r in self.records)
        effective=head.adaptive_prototypes()
        original=torch.stack((head.frozen_visual_pos_proto,head.frozen_visual_neg_proto,head.frozen_visual_task_axis))
        assert not torch.equal(effective,original)
        result=dict(status='passed',iterations=10,seed=3407,deterministic=True,
            initial_reference_signed_differences=self.initial_differences,
            successful_optimizer_steps=self.optimizer_steps,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),records=self.records)
        (Path(runner.work_dir)/'smoke_results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        runner.logger.info('FIXED_AXIS_PARTITION_SMOKE_PASSED')
        raise SmokeComplete()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir',required=True)
    args=parser.parse_args()
    cfg=Config.fromfile(args.config)
    cfg.work_dir=args.work_dir
    cfg.custom_hooks.extend([dict(type='FixedAxisPartitionGradientProbe',priority='VERY_HIGH'),
                             dict(type='FixedAxisPartitionReplaySmoke',priority='VERY_LOW'),
                             dict(type='FixedAxisPartitionSmokeHook',priority='LOWEST')])
    cfg.log_config.interval=1
    out=Path(args.work_dir)
    out.mkdir(parents=True,exist_ok=True)
    cfg.dump(str(out/'smoke_config.py'))
    sys.argv=['tools/train.py',str(out/'smoke_config.py'),'--seed','3407','--deterministic','--gpu-id','0','--no-validate']
    try:
        runpy.run_path('tools/train.py',run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Smoke did not reach ten iterations')


if __name__=='__main__':
    main()

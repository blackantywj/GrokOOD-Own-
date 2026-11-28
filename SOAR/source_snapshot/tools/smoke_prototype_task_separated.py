"""Ten real AMP batches: separate detector/common gradients, intact auxiliaries."""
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
from smoke_prototype_split import SmokeComplete
from smoke_prototype_orbit import PrototypeOrbitSmokeHook
from smoke_prototype_anchored_increment import AnchoredIncrementGradientProbe
from smoke_common_increment_export import CommonIncrementReplaySmoke


@HOOKS.register_module()
class TaskSeparatedGradientProbe(AnchoredIncrementGradientProbe):
    def before_run(self,runner):
        super().before_run(runner)
        head=runner.model.module.roi_head.bbox_head
        original=head.loss
        def observed(instance,*args,**kwargs):
            result=original(*args,**kwargs)
            self.detector=result['loss_cls']+result['loss_bbox']
            return result
        head.loss=types.MethodType(observed,head)

    def after_train_iter(self,runner):
        head=runner.model.module.roi_head.bbox_head
        common=list(head.common_shared_fcs.parameters())+list(head.common_fc_cls.parameters())
        private=list(head.shared_fcs.parameters())+list(head.fc_cls.parameters())+[head.private_task_readout]
        params=common+private
        detector=torch.autograd.grad(self.detector,params,allow_unused=True,retain_graph=True)
        assert all(g is None for g in detector[:len(common)])
        assert all(g is not None and torch.isfinite(g).all() and g.norm()>0 for g in detector[len(common):])
        intraorth=torch.autograd.grad(self.intraorth,params,allow_unused=True,retain_graph=True)
        assert all(g is None for g in intraorth[len(common):])
        con=torch.autograd.grad(self.con,params,allow_unused=True,retain_graph=True)
        assert all(g is not None and torch.isfinite(g).all() and g.norm()>0 for g in con)
        norm=lambda gs: sum(float(g.float().norm()) for g in gs if g is not None)
        if float(self.intraorth.detach())>0:
            assert norm(intraorth[:len(common)])>0
        p=list(runner.model.module.backbone.parameters())[-1]
        upstream=torch.autograd.grad(self.intraorth,p,allow_unused=True,retain_graph=True)[0]
        assert upstream is not None and torch.isfinite(upstream).all()
        head._smoke_output_gradients=dict(detector_common_gradient_norm=0.,
            detector_private_gradient_norm=norm(detector[len(common):]),
            con_common_gradient_norm=norm(con[:len(common)]),
            intraorth_common_gradient_norm=norm(intraorth[:len(common)]),
            intraorth_private_gradient_norm=0.,intraorth_upstream_gradient_norm=float(upstream.float().norm()))
        self.detector=self.intraorth=self.con=None


@HOOKS.register_module()
class TaskSeparatedSmokeHook(PrototypeOrbitSmokeHook):
    def after_train_iter(self,runner):
        model=runner.model.module
        head=model.roi_head.bbox_head
        values=dict(runner.outputs['log_vars'])
        assert type(head).__name__=='PrototypeTaskSeparatedBBoxHead'
        assert (head.dosl_lambda_con,head.dosl_lambda_intraorth)==(.08,.10)
        assert head.dosl_intraorth_mode=='instance_topquality_frozenvisualaxis_margin'
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        assert head._con_observation is None
        assert all(math.isfinite(float(v)) for k,v in values.items() if 'loss' in k or 'proto_' in k)
        anchors=list(head.anchor_shared_fcs.parameters())+list(head.anchor_fc_cls.parameters())
        if runner.iter==0:
            self.anchors=[p.detach().clone() for p in anchors]
            ref=json.loads(Path('work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/smoke/smoke_results.json').read_text())['records'][0]
            keys=('loss_rpn_cls','loss_rpn_bbox','loss_cls','loss_bbox','loss_dosl_con','loss_dosl_intraorth','intraorth_support_margin_scale','intraorth_support_pair_count')
            self.differences={k:float(values[k])-ref[k] for k in keys}
            assert all(abs(v)<1e-5 for v in self.differences.values())
        for before,p in zip(self.anchors,anchors):
            assert not p.requires_grad and p.grad is None
            torch.testing.assert_close(before,p,atol=0,rtol=0)
        step=self.optimizer_steps>self.previous_steps
        self.previous_steps=self.optimizer_steps
        scales=[float(h.loss_scaler.get_scale()) for h in runner.hooks if hasattr(h,'loss_scaler') and hasattr(h.loss_scaler,'get_scale')]
        params=list(head.shared_fcs.parameters())+list(head.fc_cls.parameters())+list(head.fc_reg.parameters())+list(head.common_shared_fcs.parameters())+list(head.common_fc_cls.parameters())+[head.private_task_readout]
        assert all(torch.isfinite(p).all() and p.grad is not None for p in params)
        if step:
            assert all(torch.isfinite(p.grad).all() for p in params)
        else:
            assert any(a<b for a,b in zip(scales,self.scales_before))
        record={k:float(v) for k,v in values.items() if 'proto_' in k or 'intraorth_' in k or 'loss' in k}
        record.update(head._smoke_output_gradients,amp_optimizer_step=step)
        self.records.append(record)
        (Path(runner.work_dir)/'smoke_records.json').write_text(json.dumps(self.records,indent=2,allow_nan=False))
        if runner.iter!=9:
            return
        assert self.optimizer_steps>0 and self.records[-1]['counterfactual_checked']
        assert any(r['loss_dosl_intraorth']>0 and r['amp_optimizer_step'] for r in self.records)
        result=dict(status='passed',iterations=10,seed=3407,deterministic=True,
            initial_reference_signed_differences=self.differences,
            successful_optimizer_steps=self.optimizer_steps,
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
    cfg.custom_hooks.extend([dict(type='TaskSeparatedGradientProbe',priority='VERY_HIGH'),
        dict(type='CommonIncrementReplaySmoke',priority='VERY_LOW'),
        dict(type='TaskSeparatedSmokeHook',priority='LOWEST')])
    cfg.log_config.interval=1
    cfg.checkpoint_config=None
    snapshot=output/'smoke_config.py'
    cfg.dump(str(snapshot))
    sys.argv=['tools/train.py',str(snapshot),'--seed','3407','--deterministic','--gpu-id','0','--no-validate']
    try:
        runpy.run_path('tools/train.py',run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Smoke did not complete')


if __name__=='__main__':
    main()

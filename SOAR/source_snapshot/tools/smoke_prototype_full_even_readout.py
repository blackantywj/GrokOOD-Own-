"""Ten unchanged AMP training batches with actual-loss and eval-replay checks."""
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
from smoke_prototype_common_upstream import CommonUpstreamGradientProbe
from smoke_private_readout_export import PrivateReadoutReplaySmoke


@HOOKS.register_module()
class FullEvenReadoutSmokeHook(PrototypeOrbitSmokeHook):
    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        values = dict(runner.outputs['log_vars'])
        assert type(head).__name__ == 'PrototypeFullEvenReadoutBBoxHead'
        assert all(math.isfinite(float(v)) for k,v in values.items() if 'loss' in k or 'proto_' in k)
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert (head.dosl_lambda_con,head.dosl_lambda_intraorth) == (.08,.10)
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        assert head.private_task_readout.shape == (4,512)
        assert values['proto_private_readout_input_dim'] == 512
        assert values['proto_dual_rank'] == 4 and values['proto_dual_orth_error'] < 1e-5
        assert abs(values['proto_dual_common_energy']+values['proto_dual_private_energy']-1) < 1e-5
        if runner.iter == 0:
            ref = json.loads(Path('work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/smoke/smoke_results.json').read_text())['records'][0]
            keys = ('loss_rpn_cls','loss_rpn_bbox','loss_cls','loss_bbox','loss_dosl_con',
                    'loss_dosl_intraorth','intraorth_support_margin_scale','intraorth_support_pair_count')
            self.initial_differences = {k:float(values[k])-ref[k] for k in keys}
            assert all(abs(v)<1e-5 for v in self.initial_differences.values()), self.initial_differences
        stepped = self.optimizer_steps > self.previous_steps
        self.previous_steps = self.optimizer_steps
        scales = [float(h.loss_scaler.get_scale()) for h in runner.hooks
                  if hasattr(h,'loss_scaler') and hasattr(h.loss_scaler,'get_scale')]
        params = [p for m in (head.shared_fcs,head.fc_cls,head.fc_reg,head.common_shared_fcs,
                             head.common_fc_cls) for p in m.parameters()]+[head.private_task_readout]
        assert all(p.grad is not None and torch.isfinite(p).all() for p in params)
        if stepped:
            assert all(torch.isfinite(p.grad).all() for p in params)
        else:
            assert any(a<b for a,b in zip(scales,self.scales_before))
        record = {k:float(v) for k,v in values.items() if 'loss' in k or 'proto_' in k or 'intraorth_' in k}
        record.update(head._smoke_output_gradients)
        record.update(amp_optimizer_step=stepped,amp_scales_after_step=scales)
        self.records.append(record)
        (Path(runner.work_dir)/'smoke_records.json').write_text(json.dumps(self.records,indent=2,allow_nan=False))
        if runner.iter != 9:
            return
        assert self.optimizer_steps > 0
        assert any(r['loss_dosl_intraorth']>0 and r['amp_optimizer_step'] for r in self.records)
        assert record['counterfactual_checked']
        result = dict(status='passed',iterations=10,seed=3407,deterministic=True,
            actual_intraorth_gradient_route_verified=True,upstream_intraorth=True,
            initial_reference_signed_differences=self.initial_differences,
            successful_optimizer_steps=self.optimizer_steps,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),records=self.records)
        (Path(runner.work_dir)/'smoke_results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        runner.logger.info('FULL_EVEN_READOUT_SMOKE_PASSED')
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
    cfg.custom_hooks.extend([dict(type='CommonUpstreamGradientProbe',priority='VERY_HIGH'),
        dict(type='PrivateReadoutReplaySmoke',priority='VERY_LOW'),
        dict(type='FullEvenReadoutSmokeHook',priority='LOWEST')])
    cfg.log_config.interval = 1
    cfg.checkpoint_config = None
    snapshot = output/'smoke_config.py'
    cfg.dump(str(snapshot))
    sys.argv = ['tools/train.py',str(snapshot),'--seed','3407','--deterministic','--gpu-id','0','--no-validate']
    try:
        runpy.run_path('tools/train.py',run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Training ended before the smoke gate')


if __name__ == '__main__':
    main()

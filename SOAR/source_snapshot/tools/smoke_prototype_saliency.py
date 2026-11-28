"""Check real visual attribution, exact initialization and frozen references."""
import argparse
import json
from pathlib import Path
import runpy
import sys
import torch
from mmcv import Config
from mmcv.runner import HOOKS
from smoke_prototype_split import SmokeComplete
from smoke_prototype_spatial_residual import PrototypeSpatialResidualSmokeHook


@HOOKS.register_module()
class PrototypeSaliencySmokeHook(PrototypeSpatialResidualSmokeHook):
    def after_train_iter(self,runner):
        head=runner.model.module.roi_head.bbox_head
        values=runner.outputs['log_vars']
        assert head.saliency_reference_ready.item()
        if runner.iter==0:
            self.attribution_weight=head.saliency_classifier_weight.clone()
        assert torch.equal(self.attribution_weight,head.saliency_classifier_weight)
        assert not head.saliency_classifier_weight.requires_grad
        assert 0 <= values['proto_saliency_uniform_fallback'] <= 1
        assert 1-1e-4 <= values['proto_saliency_effective_locations'] <= 49+1e-4
        assert values['proto_saliency_orth_error'] < 1e-5
        if runner.iter==9:
            assert any(r['proto_saliency_positive_fraction'] > 0 for r in self.records)
            assert any(r['proto_saliency_uniform_fallback'] < 1 for r in self.records)
        try:
            super().after_train_iter(runner)
        except SmokeComplete:
            path=Path(runner.work_dir)/'smoke_results.json'
            result=json.loads(path.read_text())
            result['attribution_weight_buffer_unchanged']=True
            result['attribution_weight_buffer_elements']=head.saliency_classifier_weight.numel()
            path.write_text(json.dumps(result,indent=2))
            raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir',required=True)
    args=parser.parse_args()
    cfg=Config.fromfile(args.config)
    output=Path(args.work_dir).resolve()
    output.mkdir(parents=True,exist_ok=True)
    cfg.work_dir=str(output)
    cfg.custom_hooks.append(dict(type='PrototypeSaliencySmokeHook',priority='LOWEST'))
    cfg.log_config.interval=1
    cfg.checkpoint_config=None
    snapshot=output/'smoke_config.py'
    cfg.dump(str(snapshot))
    sys.argv=['tools/train.py',str(snapshot),'--seed','3407',
              '--deterministic','--gpu-id','0','--no-validate']
    try:
        runpy.run_path('tools/train.py',run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Training ended before ten smoke iterations')


if __name__=='__main__':
    main()

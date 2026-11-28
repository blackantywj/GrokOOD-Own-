"""Ten original training batches plus real full-proposal GPU consensus checks."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from mmcv import Config
from mmcv.runner import HOOKS,Hook
from smoke_prototype_even_readout import EvenReadoutGradientProbe,EvenReadoutSmokeHook
from smoke_prototype_split import SmokeComplete
from proposal_consensus_observation import ProposalConsensusObservationHook,paired_consensus_inference
from train_with_prototype_drift_probe import preserved_observation
from train_with_final_calibration import main as train


@HOOKS.register_module()
class ProposalConsensusSmoke(Hook):
    def after_train_iter(self,runner):
        if runner.iter!=9:return
        import mmcv
        from build_hard_negative_visual_axis import load_coco_boxes,resize_norm_pad
        observer=next(h for h in runner.hooks if isinstance(h,ProposalConsensusObservationHook))
        path,data,rows,extra_path,extra=observer.collect(runner,'smoke_final')
        assert len(rows)==4 and len(extra['pre_boxes'])==len(extra['pre_common'])
        assert (extra['voter_count']>=1).all() and (extra['voter_count']>1).any()
        assert extra['voted_boxes'].shape==data['boxes'].shape and np.isfinite(extra['voted_boxes']).all()
        cfg=Config.fromfile(observer.source_config); images,_=load_coco_boxes(cfg.data.train.ann_file)
        img=mmcv.imread(str(Path(cfg.data.train.img_prefix)/images[0]['file_name']))
        tensor,scale,resized,padded=resize_norm_pad(img,cfg)
        meta=dict(img_shape=(*resized,3),pad_shape=(*padded,3),ori_shape=img.shape,
            scale_factor=np.array([scale]*4,dtype=np.float32),flip=False)
        model=runner.model.module;device=next(model.parameters()).device
        with preserved_observation(model),torch.autocast(device_type='cuda'):
            features=model.extract_feat(tensor.to(device));proposals=model.rpn_head.simple_test_rpn(features,[meta])
            texts=model.roi_head.bbox_head.dual_texts.detach().clone()
            ordinary=model.roi_head.simple_test(features,proposals,texts,[meta],rescale=True)
            with paired_consensus_inference(model.roi_head) as (raw,counts):
                voted=model.roi_head.simple_test(features,proposals,texts,[meta],rescale=True)
            for a,b,c in zip(ordinary[0],raw[0],voted[0]):
                np.testing.assert_array_equal(a,b)
                np.testing.assert_array_equal(b[:,4],c[:,4])
                assert a.shape==c.shape and np.isfinite(c).all()
        (Path(runner.work_dir)/'consensus_smoke_checks.json').write_text(json.dumps(dict(status='passed',
            images=len(rows),cache=str(path),consensus_cache=str(extra_path),
            nms_winners_scores_exact=True,model_state_rng_restored=True,mean_voters=float(np.mean(counts))),indent=2))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('config');parser.add_argument('--work-dir',required=True)
    args=parser.parse_args();cfg=Config.fromfile(args.config);cfg.work_dir=args.work_dir
    for hook in cfg.custom_hooks:
        if hook.type=='ProposalConsensusObservationHook':hook.diagnostic_images=4
    cfg.custom_hooks.extend([dict(type='EvenReadoutGradientProbe',priority='VERY_HIGH'),
        dict(type='ProposalConsensusSmoke',priority='VERY_LOW'),dict(type='EvenReadoutSmokeHook',priority='LOWEST')])
    cfg.log_config.interval=1
    out=Path(args.work_dir);out.mkdir(parents=True,exist_ok=True);cfg.dump(str(out/'smoke_config.py'))
    sys.argv=['tools/train.py',str(out/'smoke_config.py'),'--seed','3407','--deterministic','--gpu-id','0','--no-validate']
    try:train()
    except SmokeComplete:
        assert json.loads((out/'consensus_smoke_checks.json').read_text())['status']=='passed'
        return
    raise RuntimeError('Smoke did not finish ten iterations')


if __name__=='__main__':main()

"""Unchanged training plus same-weight no-moment readout evaluation."""
import hashlib
import json
from pathlib import Path
import pickle
import sys
import numpy as np
import torch


def observe_moment(original, records):
    def forward(head, x, texts, rois, dosl_text_anchors=None):
        if head.training:
            return original(head,x,texts,rois,dosl_text_anchors)
        assert not torch.is_grad_enabled()
        capture=[]
        add=head._add_moment
        assert '_add_moment' not in head.__dict__
        def observed(private,base):
            result=add(private,base)
            capture.append((base.detach().clone(),result.detach().clone()))
            return result
        head._add_moment=observed
        try:
            scores,boxes=original(head,x,texts,rois,dosl_text_anchors)
        finally:
            del head._add_moment
        assert len(capture)==2
        for a,b in zip(capture[0],capture[1]):
            torch.testing.assert_close(a,b,atol=0,rtol=0)
        t=texts/texts.norm(dim=1,keepdim=True).clamp_min(1e-6)
        def logits(f):
            return head.logit_scale.exp()*(f/f.norm(dim=1,keepdim=True).clamp_min(1e-6))@t.T
        factual=logits(capture[0][1])
        torch.testing.assert_close(factual,scores,atol=0,rtol=0)
        disabled=logits(capture[0][0])
        records.append(dict(factual_scores=scores.float().sigmoid().cpu().numpy().copy(),
            disabled_scores=disabled.float().sigmoid().cpu().numpy().copy(),
            factor_drift=float((head.private_moments.factors-head.private_moments.initial_factors).norm())))
        return scores,boxes
    return forward


def main():
    from mmcv import Config
    from mmdet.core import multiclass_nms
    from mmdet.datasets.rs_dataset import RS_Dataset
    from mmdet.models.SLIP_RS.prototype_moment_readout_head import PrototypeMomentReadoutBBoxHead
    from train_with_stage_export import main as unchanged_training
    cfg=Config.fromfile(sys.argv[1])
    records,evaluations=[],[]
    forward,evaluate=PrototypeMomentReadoutBBoxHead.forward_test,RS_Dataset.evaluate
    def evaluation(dataset,results,*args,**kwargs):
        evaluations.append((dataset,args,kwargs))
        return evaluate(dataset,results,*args,**kwargs)
    PrototypeMomentReadoutBBoxHead.forward_test=observe_moment(forward,records)
    RS_Dataset.evaluate=evaluation
    try:
        unchanged_training()
    finally:
        PrototypeMomentReadoutBBoxHead.forward_test=forward
        RS_Dataset.evaluate=evaluate
    root=Path(cfg.work_dir)
    manifest=json.loads((root/'validation_export.json').read_text())
    stage_manifest=json.loads((root/'validation_stages_export.json').read_text())
    assert len(evaluations)==1 and len(records)==manifest['images']==1503
    with Path(stage_manifest['stages']).open('rb') as f:
        stages=pickle.load(f)
    with Path(manifest['predictions']).open('rb') as f:
        predictions=pickle.load(f)
    alternatives=[]
    for record,stage,prediction in zip(records,stages,predictions):
        np.testing.assert_array_equal(record['factual_scores'],stage['scores'])
        boxes=torch.from_numpy(stage['boxes']).cuda()
        scores=torch.from_numpy(record['factual_scores']).cuda()
        full,labels=multiclass_nms(boxes,scores,stage['score_thr'],stage['nms_config'],stage['max_num'])
        np.testing.assert_array_equal(full.cpu().numpy(),stage['retained_boxes'])
        np.testing.assert_array_equal(labels.cpu().numpy(),stage['retained_labels'])
        cf,labels=multiclass_nms(boxes,torch.from_numpy(record['disabled_scores']).cuda(),stage['score_thr'],stage['nms_config'],stage['max_num'])
        alternatives.append([cf[labels==label].cpu().numpy() for label in range(len(prediction))])
    dest=root/'validation_no_moment_predictions_epoch1.pkl'
    with dest.open('xb') as f:
        pickle.dump(alternatives,f,protocol=pickle.HIGHEST_PROTOCOL)
    dataset,args,kwargs=evaluations[0]
    assert kwargs.get('jsonfile_prefix') is None
    print('MOMENT_READOUT_SAME_WEIGHTS_COUNTERFACTUAL_EVALUATION',flush=True)
    metrics=evaluate(dataset,alternatives,*args,**kwargs)
    exported=dict(manifest,predictions=str(dest),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        original_evaluator_called=True,original_metrics=metrics,
        counterfactual='same weights; second-moment correction disabled; original even readout retained; not retrained baseline')
    (root/'validation_no_moment_export.json').write_text(json.dumps(exported,indent=2))
    result=dict(images=len(records),factual_metrics=manifest['original_metrics'],disabled_metrics=metrics,
        parameters_never_mutated=True,factual_pre_nms_and_nms_exact=True,factor_drift=records[0]['factor_drift'])
    (root/'moment_counterfactual.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()

"""Original detector evaluation and fixed-partition same-weight diagnostic."""
import hashlib
import json
from pathlib import Path
import pickle
import sys
import numpy as np
import torch


def observe_partition(original,records):
    def forward(head,x,texts,rois,dosl_text_anchors=None):
        if head.training:
            return original(head,x,texts,rois,dosl_text_anchors)
        if torch.is_grad_enabled():
            raise RuntimeError('Observation requires no-grad inference')
        capture=[]
        compose=head._compose_with_basis
        had_override='_compose_with_basis' in head.__dict__
        previous=head.__dict__.get('_compose_with_basis')
        def captured(private,u,b):
            factual=compose(private,u,b)
            disabled=compose(private,head.dual_basis,head.private_group_basis)
            capture.append((disabled[0].detach().clone(),factual[0].detach().clone()))
            return factual
        head._compose_with_basis=captured
        try:
            scores,boxes=original(head,x,texts,rois,dosl_text_anchors)
        finally:
            if had_override:
                head._compose_with_basis=previous
            else:
                del head._compose_with_basis
        assert len(capture)==2 and torch.equal(capture[0][0],capture[1][0])
        t=texts/texts.norm(dim=1,keepdim=True).clamp_min(1e-6)
        def logits(f):
            unit=f/f.norm(dim=1,keepdim=True).clamp_min(1e-6)
            return head.logit_scale.exp()*unit@t.T
        factual=logits(capture[0][1])
        torch.testing.assert_close(factual,scores,atol=0,rtol=0)
        disabled=logits(capture[0][0])
        records.append(dict(factual_scores=scores.float().sigmoid().cpu().numpy().copy(),
            disabled_scores=disabled.float().sigmoid().cpu().numpy().copy(),
            max_abs_logit_change=float((scores.float()-disabled.float()).abs().max()),
            effective_prototypes=head.adaptive_prototypes().cpu().numpy().copy()))
        return scores,boxes
    return forward


def main():
    from mmcv import Config
    from mmdet.core import multiclass_nms
    from mmdet.datasets.rs_dataset import RS_Dataset
    from mmdet.models.SLIP_RS.prototype_adaptive_partition_head import PrototypeAdaptivePartitionBBoxHead
    from train_with_stage_export import main as unchanged_training
    cfg=Config.fromfile(sys.argv[1])
    records,evaluations=[],[]
    forward,evaluate=PrototypeAdaptivePartitionBBoxHead.forward_test,RS_Dataset.evaluate
    def capture_evaluation(dataset,results,*args,**kwargs):
        evaluations.append((dataset,args,kwargs))
        return evaluate(dataset,results,*args,**kwargs)
    PrototypeAdaptivePartitionBBoxHead.forward_test=observe_partition(forward,records)
    RS_Dataset.evaluate=capture_evaluation
    try:
        unchanged_training()
    finally:
        PrototypeAdaptivePartitionBBoxHead.forward_test=forward
        RS_Dataset.evaluate=evaluate
    root=Path(cfg.work_dir)
    manifest=json.loads((root/'validation_export.json').read_text())
    stage_manifest=json.loads((root/'validation_stages_export.json').read_text())
    assert len(evaluations)==1 and len(records)==manifest['images']==1503
    with Path(stage_manifest['stages']).open('rb') as f:
        stages=pickle.load(f)
    with Path(manifest['predictions']).open('rb') as f:
        original_predictions=pickle.load(f)
    alternatives=[]
    changed,total,delta_sum,max_delta=0,0,0.,0.
    for record,stage in zip(records,stages):
        np.testing.assert_array_equal(record['factual_scores'],stage['scores'])
        np.testing.assert_array_equal(record['effective_prototypes'],records[0]['effective_prototypes'])
        boxes=torch.from_numpy(stage['boxes']).to('cuda:0')
        full_scores=torch.from_numpy(record['factual_scores']).to('cuda:0')
        disabled=torch.from_numpy(record['disabled_scores']).to('cuda:0')
        full_boxes,full_labels=multiclass_nms(boxes,full_scores,stage['score_thr'],stage['nms_config'],stage['max_num'])
        np.testing.assert_array_equal(full_boxes.cpu().numpy(),stage['retained_boxes'])
        np.testing.assert_array_equal(full_labels.cpu().numpy(),stage['retained_labels'])
        cf_boxes,cf_labels=multiclass_nms(boxes,disabled,stage['score_thr'],stage['nms_config'],stage['max_num'])
        alternatives.append([cf_boxes[cf_labels==label].cpu().numpy()
                             for label in range(len(original_predictions[len(alternatives)]))])
        delta=np.abs(record['factual_scores'][:,0]-record['disabled_scores'][:,0])
        changed+=int(np.count_nonzero(delta));total+=delta.size
        delta_sum+=float(delta.sum(dtype=np.float64));max_delta=max(max_delta,float(delta.max(initial=0)))
    dest=root/'validation_fixed_partition_predictions_epoch1.pkl'
    with dest.open('xb') as f:
        pickle.dump(alternatives,f,protocol=pickle.HIGHEST_PROTOCOL)
    dataset,args,kwargs=evaluations[0]
    assert kwargs.get('jsonfile_prefix') is None
    print('PARTITION_SAME_WEIGHTS_COUNTERFACTUAL_EVALUATION',flush=True)
    metrics=evaluate(dataset,alternatives,*args,**kwargs)
    exported=dict(manifest,predictions=str(dest),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        original_evaluator_called=True,original_metrics=metrics,
        counterfactual='same trained weights, fixed original partition; even readout retained; not a retrained baseline')
    (root/'validation_fixed_partition_export.json').write_text(json.dumps(exported,indent=2))
    result=dict(images=len(records),factual_metrics=manifest['original_metrics'],disabled_metrics=metrics,
        factual_pre_nms_and_nms_exact=True,parameters_never_mutated=True,
        effective_prototypes=records[0]['effective_prototypes'].tolist(),vehicle_score_count=total,
        vehicle_scores_changed=changed,mean_abs_vehicle_score_change=delta_sum/max(total,1),
        max_abs_vehicle_score_change=max_delta,
        max_abs_logit_change=max(r['max_abs_logit_change'] for r in records),
        scope='Direct final partition effect at identical features and regressed boxes, not its training effect.')
    (root/'partition_counterfactual.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='effective_prototypes'},indent=2),flush=True)


if __name__=='__main__':
    main()

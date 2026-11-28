"""Original training/evaluation plus a same-weights common-increment ablation.

Only eval-mode, no-grad RoI heads are replayed. Returned detector outputs
are always the original outputs. The common encoder method and diagnostic state
are restored before returning, including on failure. No checkpoint is saved.
"""
import hashlib
import json
from pathlib import Path
import pickle
import sys
import numpy as np
import torch


def observe_common_increment(original, records):
    def forward(head, *args, **kwargs):
        factual = original(head, *args, **kwargs)
        if head.training:
            return factual
        if torch.is_grad_enabled():
            raise RuntimeError('Common increment ablation requires no-grad inference')
        import types
        sentinel = object()
        saved = head.__dict__.get('_encode_common', sentinel)
        stats = head._dual_stats
        device = head.dual_basis.device
        cpu_rng = torch.random.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(device) if device.type == 'cuda' else None
        def anchor_encoder(instance, x):
            h = x.flatten(1)
            for layer in instance.anchor_shared_fcs:
                h = instance.relu(layer(h))
            return instance.anchor_fc_cls(h)
        try:
            # With common==anchor, the added increment is exactly zero.
            # No parameter is mutated and the linear common increment stays on.
            head._encode_common = types.MethodType(anchor_encoder, head)
            counterfactual = original(head, *args, **kwargs)
            equal_rng = torch.equal(cpu_rng, torch.random.get_rng_state())
            if cuda_rng is not None:
                equal_rng &= torch.equal(cuda_rng, torch.cuda.get_rng_state(device))
            if not equal_rng:
                raise RuntimeError('Unexpected stochastic inference')
        finally:
            if saved is sentinel:
                del head._encode_common
            else:
                head._encode_common = saved
            head._dual_stats = stats
            torch.random.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng, device)
        if not torch.equal(factual[1], counterfactual[1]):
            raise RuntimeError('Increment ablation changed bbox regression')
        with torch.autocast(device_type=device.type, enabled=False):
            full_scores = factual[0].float().sigmoid()
            disabled_scores = counterfactual[0].float().sigmoid()
        if not torch.isfinite(full_scores).all() or not torch.isfinite(disabled_scores).all():
            raise ValueError('Nonfinite common increment scores')
        records.append(dict(factual_scores=full_scores.cpu().numpy().copy(),
            disabled_scores=disabled_scores.cpu().numpy().copy(),
            max_abs_logit_change=(float((factual[0].float()-counterfactual[0].float()).abs().max())
                                  if factual[0].numel() else 0.),
            method_restored=head.__dict__.get('_encode_common',sentinel) is saved,
            bbox_identical=True))
        return factual
    return forward


def main():
    from mmcv import Config
    from mmdet.core import multiclass_nms
    from mmdet.datasets.rs_dataset import RS_Dataset
    from mmdet.models.SLIP_RS.prototype_dual_output_head import PrototypeDualOutputBBoxHead
    from train_with_stage_export import main as unchanged_training
    cfg = Config.fromfile(sys.argv[1])
    records, evaluations = [], []
    forward = PrototypeDualOutputBBoxHead.forward_test
    evaluate = RS_Dataset.evaluate

    def capture_evaluation(dataset, results, *args, **kwargs):
        evaluations.append((dataset,args,kwargs))
        return evaluate(dataset,results,*args,**kwargs)

    PrototypeDualOutputBBoxHead.forward_test = observe_common_increment(forward, records)
    RS_Dataset.evaluate = capture_evaluation
    try:
        unchanged_training()
    finally:
        PrototypeDualOutputBBoxHead.forward_test = forward
        RS_Dataset.evaluate = evaluate
    root = Path(cfg.work_dir)
    manifest = json.loads((root/'validation_export.json').read_text())
    stage_manifest = json.loads((root/'validation_stages_export.json').read_text())
    if len(evaluations) != 1 or len(records) != manifest['images']:
        raise ValueError('Expected one epoch and one counterfactual record per image')
    with Path(stage_manifest['stages']).open('rb') as f:
        stages = pickle.load(f)
    with Path(manifest['predictions']).open('rb') as f:
        predictions = pickle.load(f)
    alternatives = []
    changed_scores, total_scores, score_change_sum, max_change = 0, 0, 0., 0.
    for record, stage, original in zip(records,stages,predictions):
        np.testing.assert_array_equal(record['factual_scores'],stage['scores'])
        boxes = torch.from_numpy(stage['boxes']).to('cuda:0')
        full_scores = torch.from_numpy(record['factual_scores']).to('cuda:0')
        disabled_scores = torch.from_numpy(record['disabled_scores']).to('cuda:0')
        full_boxes, full_labels = multiclass_nms(boxes,full_scores,
            stage['score_thr'],stage['nms_config'],stage['max_num'])
        np.testing.assert_array_equal(full_boxes.cpu().numpy(),stage['retained_boxes'])
        np.testing.assert_array_equal(full_labels.cpu().numpy(),stage['retained_labels'])
        cf_boxes, cf_labels = multiclass_nms(boxes,disabled_scores,
            stage['score_thr'],stage['nms_config'],stage['max_num'])
        result = [cf_boxes[cf_labels==label].cpu().numpy() for label in range(len(original))]
        alternatives.append(result)
        delta = np.abs(record['factual_scores'][:,0]-record['disabled_scores'][:,0])
        total_scores += delta.size
        changed_scores += int(np.count_nonzero(delta))
        score_change_sum += float(delta.sum(dtype=np.float64))
        max_change = max(max_change,float(delta.max(initial=0)))
    destination = root/'validation_no_common_increment_predictions_epoch1.pkl'
    with destination.open('xb') as f:
        pickle.dump(alternatives,f,protocol=pickle.HIGHEST_PROTOCOL)
    dataset,args,kwargs = evaluations[0]
    if kwargs.get('jsonfile_prefix') is not None:
        raise ValueError('Counterfactual requires original temporary evaluator outputs')
    # Same dataset object and exactly captured evaluation options. This is not
    # reported as another runner epoch or substituted for its original result.
    print('COMMON_INCREMENT_SAME_WEIGHTS_COUNTERFACTUAL_EVALUATION',flush=True)
    if hasattr(kwargs.get('logger'), 'info'):
        kwargs['logger'].info('COMMON_INCREMENT_COUNTERFACTUAL: same weights, readout disabled; not official epoch metrics')
    metrics = evaluate(dataset,alternatives,*args,**kwargs)
    exported = dict(manifest, predictions=str(destination),
        sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        original_evaluator_called=True,original_metrics=metrics,
        counterfactual='same trained weights, common increment disabled; not a trained baseline')
    (root/'validation_no_common_increment_export.json').write_text(json.dumps(exported,indent=2))
    result = dict(images=len(records),factual_metrics=manifest['original_metrics'],
        disabled_readout_metrics=metrics,
        common_encoder_method_restored=all(r['method_restored'] for r in records),
        bbox_predictions_identical=all(r['bbox_identical'] for r in records),
        original_pre_nms_scores_and_retained_boxes_exact=True,
        vehicle_score_count=total_scores,vehicle_scores_changed=changed_scores,
        mean_abs_vehicle_score_change=score_change_sum/max(total_scores,1),
        max_abs_vehicle_score_change=max_change,
        max_abs_logit_change=max(r['max_abs_logit_change'] for r in records),
        scope='Direct final-model common-increment contribution only; excludes its indirect influence during training. Private readout stays enabled. Not a retrained baseline.')
    (root/'common_increment_counterfactual.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()

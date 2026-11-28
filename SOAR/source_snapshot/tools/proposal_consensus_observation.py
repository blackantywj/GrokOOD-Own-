"""Read-only proposal consensus screen with one preregistered voting rule."""
from contextlib import contextmanager
import json
from pathlib import Path
import types
import numpy as np
import torch
from mmcv.runner import HOOKS
from train_with_detector_error_probe import DetectorErrorObservationHook
from train_with_prototype_drift_probe import preserved_observation
from train_with_validation_export import export_evaluator
from diagnose_calibration_train_ap import detection_ap
from probe_prototype_bbox_residual import isolated


def suppression_consensus(boxes, scores, keep, score_threshold, nms_threshold):
    """One box per ORIGINAL greedy-NMS winner; scores NEVER change.

    Assign a voter only once, to its first suppressor. No transitive clustering,
    nearest-GT selection or additional overlap/similarity/score threshold.
    """
    from mmdet.core import bbox_overlaps
    if boxes.shape != (len(scores), 4) or scores.ndim != 1 or keep.ndim != 1:
        raise ValueError('Single-class class-agnostic boxes required')
    if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
        raise ValueError('Finite boxes/scores required')
    if len(keep) and ((scores[keep] <= score_threshold).any() or len(keep.unique()) != len(keep)):
        raise ValueError('Winners must be unique and above original threshold')
    available = scores > score_threshold
    owners = torch.full((len(scores),), -1, dtype=torch.long, device=boxes.device)
    voted, counts = [], []
    for cluster, winner in enumerate(keep):
        if not available[winner]:
            raise RuntimeError('An original winner was suppressed by an earlier cluster')
        overlaps = bbox_overlaps(boxes[winner:winner+1].float(), boxes.float())[0]
        use = available & (overlaps > nms_threshold)
        use[winner] = True  # Also retain a zero-area winner as its own voter.
        available[use] = False; owners[use] = cluster
        weight = scores[use].double()
        value = (weight[:, None]*boxes[use].double()).sum(0)/weight.sum()
        voted.append(value.to(boxes.dtype)); counts.append(use.sum())
    if not voted:
        return boxes.new_empty((0, 4)), keep.new_empty((0,)), owners
    return torch.stack(voted), torch.stack(counts), owners


def vote_from_nms(boxes, scores, dets, labels, keep, score_thr, nms_cfg):
    from detector_error_observation import checked_nms_indices
    checked_nms_indices(boxes, scores, dets, labels, keep)
    if scores.shape[1] != 2 or (labels != 0).any() or nms_cfg.get('type', 'nms') != 'nms':
        raise ValueError('Requires original single-vehicle hard NMS')
    threshold = nms_cfg.get('iou_threshold', nms_cfg.get('iou_thr'))
    if threshold is None or nms_cfg.get('offset', 0) != 0:
        raise ValueError('Expected the original offset-zero NMS')
    return suppression_consensus(boxes, scores[:, 0], keep, score_thr, threshold)


@contextmanager
def paired_consensus_inference(roi_head):
    """Same forward, original scores/NMS winners; paired raw/voted exports."""
    from mmdet.core import bbox2result, multiclass_nms
    head = roi_head.bbox_head
    old_decode, old_simple = head.get_bboxes, roi_head.simple_test
    prior = [(obj,key,key in obj.__dict__,obj.__dict__.get(key))
             for obj,key in ((head,'get_bboxes'),(roi_head,'simple_test'))]
    per_image = {}; raw_results = []; all_counts = []

    def decode(instance, rois, cls_score, bbox_pred, img_shape, scale_factor, rescale=False, cfg=None):
        if cfg is None:
            return old_decode(rois, cls_score, bbox_pred, img_shape, scale_factor, rescale=rescale, cfg=cfg)
        with torch.autocast(device_type=rois.device.type, enabled=False):
            boxes, scores = old_decode(rois.float(), cls_score.float(), bbox_pred.float(),
                img_shape, scale_factor, rescale=rescale, cfg=None)
            dets, labels, keep = multiclass_nms(boxes, scores, cfg.score_thr, cfg.nms, cfg.max_per_img, return_inds=True)
            ordinary, ordinary_labels = old_decode(rois, cls_score, bbox_pred, img_shape, scale_factor, rescale=rescale, cfg=cfg)
            torch.testing.assert_close(ordinary, dets, atol=0, rtol=0)
            torch.testing.assert_close(ordinary_labels, labels, atol=0, rtol=0)
            vote, count, _ = vote_from_nms(boxes, scores, dets, labels, keep, cfg.score_thr, cfg.nms)
        per_image[int(rois[0,0])] = (dets.clone(), labels.clone())
        result = dets.clone(); result[:,:4] = vote
        all_counts.extend(count.cpu().tolist())
        return result, labels

    def simple(instance, *args, **kwargs):
        per_image.clear()
        results = old_simple(*args, **kwargs)
        for i, item in enumerate(results):
            if i in per_image:
                b,l = per_image[i]; raw_results.append(bbox2result(b,l,len(item)))
            else:
                assert not any(len(a) for a in item)
                raw_results.append([a.copy() for a in item])
        return results

    head.get_bboxes = types.MethodType(decode, head)
    roi_head.simple_test = types.MethodType(simple, roi_head)
    try:
        yield raw_results, all_counts
    finally:
        for obj,key,existed,value in prior:
            if existed: setattr(obj,key,value)
            else: delattr(obj,key)


@HOOKS.register_module()
class ProposalConsensusObservationHook(DetectorErrorObservationHook):
    def collect(self, runner, phase):
        import mmdet.core as core
        import train_with_detector_error_probe as collector
        original = core.multiclass_nms; observations = []; compact = []
        original_capture = collector.capture_components
        def capture(head,roi,texts,rois):
            result=original_capture(head,roi,texts,rois)
            p,c,f=[np.asarray(result[k],dtype=float) for k in ('private_raw','common_raw','factual')]
            u=head.dual_basis.detach().float().cpu().numpy(); b=head.private_group_basis.detach().float().cpu().numpy()
            norm=np.maximum(np.linalg.norm(f,axis=1,keepdims=True),1e-12)
            compact.append(dict(pre_common=((c@u)/norm).astype(np.float32),
                pre_private_even=(np.abs((p-(p@u)@u.T)@b)/norm).astype(np.float32),
                pre_delta=result['bbox_delta'],pre_raw_boxes=rois[:,1:].detach().float().cpu().numpy()))
            return result
        def observed(boxes, scores, score_thr, nms_cfg, max_num=-1, *args, **kwargs):
            result = original(boxes, scores, score_thr, nms_cfg, max_num, *args, **kwargs)
            if len(result) != 3:
                raise RuntimeError('Collector requires NMS retained indices')
            vote, count, owner = vote_from_nms(boxes, scores, *result, score_thr, nms_cfg)
            observations.append(dict(voted=vote.cpu().numpy(), count=count.cpu().numpy(),
                raw=result[0].cpu().numpy(), pre_boxes=boxes.cpu().numpy(),
                pre_scores=scores[:,0].cpu().numpy(), owner=owner.cpu().numpy()))
            return result
        core.multiclass_nms = observed
        collector.capture_components = capture
        try:
            path, data, rows = super().collect(runner, phase)
        finally:
            core.multiclass_nms = original
            collector.capture_components = original_capture
        assert len(observations) == len(rows) == len(compact)
        np.testing.assert_array_equal(np.concatenate([r['raw'][:,:4] for r in observations]), data['boxes'])
        vote = np.concatenate([r['voted'] for r in observations]); count=np.concatenate([r['count'] for r in observations])
        extra=dict(voted_boxes=vote,voter_count=count,
            pre_boxes=np.concatenate([r['pre_boxes'] for r in observations]),
            pre_scores=np.concatenate([r['pre_scores'] for r in observations]),
            owner=np.concatenate([r['owner'] for r in observations]),
            pre_image_id=np.concatenate([np.full(len(r['pre_boxes']),row['image_id']) for r,row in zip(observations,rows)]))
        extra.update({key:np.concatenate([r[key] for r in compact]) for key in compact[0]})
        extra_path=Path(runner.work_dir)/(phase+'_consensus.npz')
        assert not extra_path.exists(); np.savez_compressed(extra_path,**extra)
        return path,data,rows,extra_path,extra

    def after_run(self, runner):
        from mmcv import Config
        from mmdet.apis import single_gpu_test
        from diagnose_prototype_predictions import sha256
        average=next(h for h in runner.hooks if type(h).__name__=='WarmupPolyakAverageHook')
        assert average.count==988 and average._original is not None
        path,data,rows,extra_path,extra=self.collect(runner,'polyak_final')
        voted=dict(data,boxes=extra['voted_boxes'])
        train_metrics={name:dict(vehicle=detection_ap(d,d['score']),groups={g:isolated(d,g) for g in range(4)})
                       for name,d in (('raw',data),('consensus',voted))}
        a,b=train_metrics['raw'],train_metrics['consensus']
        passed=b['vehicle']['map']>a['vehicle']['map'] and all(b['groups'][g]['map']>=a['groups'][g]['map'] for g in (0,1))
        report=dict(train=train_metrics,gate_passed=bool(passed),images=len(rows),gt=len(data['gt_group']),
            counts={g:dict(gt=int((data['gt_group']==g).sum()),images=len(np.unique(data['gt_image_id'][data['gt_group']==g]))) for g in range(4)},
            cache=str(path),cache_sha256=sha256(path),consensus_cache=str(extra_path),consensus_cache_sha256=sha256(extra_path),
            mean_voters=float(extra['voter_count'].mean()),singleton_fraction=float((extra['voter_count']==1).mean()),
            mean_coordinate_change=float(np.abs(extra['voted_boxes']-data['boxes']).mean()),
            scores_unchanged=True,nms_membership_unchanged=True,
            caveat='Train screen on already-seen images, no new fitted parameter. Original NMS/score threshold/cap precede box voting; no second NMS. Added inference method, not unchanged postprocessing.')
        (Path(runner.work_dir)/'consensus_train_screen.json').write_text(json.dumps(report,indent=2))
        runner.logger.info('CONSENSUS_TRAIN_GATE %s',json.dumps(report))
        if not passed:
            return
        evaluation=next(h for h in runner.hooks if hasattr(h,'dataloader') and hasattr(h,'eval_kwargs'))
        model=runner.model.module if hasattr(runner.model,'module') else runner.model
        with preserved_observation(model),paired_consensus_inference(model.roi_head) as (raw,counts):
            corrected=single_gpu_test(runner.model,evaluation.dataloader)
        for aa,bb in zip(raw,corrected):
            for a,b in zip(aa,bb):
                np.testing.assert_array_equal(a[:,4],b[:,4])
        cfg=Config.fromfile(self.source_config); dataset=evaluation.dataloader.dataset
        original=dataset.__class__._calibration_original_evaluate
        metrics={}
        for name,results in (('paired_raw',raw),('paired_consensus',corrected)):
            export=export_evaluator(original,Path(runner.work_dir)/name,cfg.data.val.ann_file)
            metrics[name]=export(dataset,results,logger=runner.logger,**evaluation.eval_kwargs)
        (Path(runner.work_dir)/'paired_consensus_results.json').write_text(json.dumps(dict(
            metrics=metrics,same_weights_same_forward=True,scores_unchanged=True,
            nms_membership_unchanged=True,mean_voters=float(np.mean(counts))),indent=2))

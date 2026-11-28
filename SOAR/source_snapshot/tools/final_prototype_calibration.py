"""Train-only convex score calibration after unchanged detector training.

No subclass label, GT, or image-ID lookup is used during deployment scoring.
Original threshold/NMS/candidate cap precede calibration; no second cutoff.
"""
from contextlib import contextmanager
import json
from pathlib import Path
import types
import numpy as np
from scipy.special import expit
import torch
from torch.nn import functional as F
from mmcv.runner import HOOKS
from train_with_detector_error_probe import DetectorErrorObservationHook
from train_with_prototype_drift_probe import preserved_observation
from probe_multimodal_private_prototypes import unit, image_group_bank, mixture_evidence
from probe_matched_mixture_objective import fit_offset
from probe_loso_prototype_evidence import balanced_weights
from train_with_validation_export import export_evaluator


def private_vectors(raw, basis):
    raw = np.asarray(raw, dtype=float)
    return unit(raw - (raw @ basis) @ basis.T)


class FinalPrototypeCalibrator:
    """Three coefficients, original vehicle-logit coefficient fixed at one."""
    @classmethod
    def fit(cls, cache):
        result = cls()
        result.basis = np.asarray(cache['task_basis'], dtype=float).copy()
        result.concentration = float(cache['logit_scale'])
        x = private_vectors(cache['private_raw'], result.basis)
        ids = cache['image_id']; status = cache['status'][:, 0]
        p, n = status == 0, np.isin(status, [1, 2])
        if not p.any() or not n.any():
            raise ValueError('Both actual TP and errors required')
        result.fg = image_group_bank(x[p], ids[p], cache['matched_group'][p, 0])
        result.bg = image_group_bank(x[n], ids[n])
        evidence, counts = mixture_evidence(x, ids, result.fg, result.bg, result.concentration)
        wp, wn = balanced_weights(cache['matched_group'][p, 0], ids[p], ids[n])
        ix = np.r_[np.flatnonzero(p), np.flatnonzero(n)]
        _, report = fit_offset(evidence[ix], cache['logits'][ix, 0], p[ix].astype(float),
                               np.r_[wp, wn], evidence[ix], cache['logits'][ix, 0])
        result.theta = np.asarray(report['coefficients'])
        # Train/test COCO IDs can overlap: deployment IDs must NEVER exclude a
        # training prototype merely because their numeric IDs happen to match.
        result.sentinel = int(min(result.fg['images'].min(), result.bg['images'].min())) - 1
        report.update(images=len(np.unique(ids)), positives=int(p.sum()), negatives=int(n.sum()),
            foreground_prototypes=len(result.fg['images']), error_prototypes=len(result.bg['images']),
            own_image_excluded_during_fit=True, own_image_counts=counts,
            groups=np.unique(result.fg['groups']).tolist(), concentration=result.concentration,
            inference_metadata_required=False)
        return result, report

    def scores(self, raw_private, original_logit):
        if not len(original_logit):
            return np.empty(0)
        x = private_vectors(raw_private, self.basis)
        e, _ = mixture_evidence(x, np.full(len(x), self.sentinel), self.fg, self.bg, self.concentration)
        corrected = np.asarray(original_logit, dtype=float) + np.c_[e, np.ones(len(e))] @ self.theta
        if not np.isfinite(corrected).all():
            raise ValueError('Nonfinite calibrated logits')
        return expit(corrected)


@contextmanager
def paired_post_nms(roi_head, calibrator):
    """Instance-local, temporary wrapper; keep original boxes AND NMS choices.

    Capture the real full-proposal private output in its native AMP context.
    Batch row IDs handle split get_bboxes calls and empty images explicitly.
    """
    from mmdet.core import bbox2result, multiclass_nms
    from detector_error_observation import checked_nms_indices
    head = roi_head.bbox_head
    original_forward, original_decode, original_simple = head.forward_test, head.get_bboxes, roi_head.simple_test
    patches = [(head, 'forward_test'), (head, 'get_bboxes'), (roi_head, 'simple_test')]
    prior = [(obj, key, key in obj.__dict__, obj.__dict__.get(key)) for obj, key in patches]
    state = {}; raw_results = []; corrections = []

    def forward(instance, roi, texts, rois, *args, **kwargs):
        captures = []
        handle = head.fc_cls.register_forward_hook(
            lambda module, inputs, output: captures.append(F.linear(inputs[0], module.weight, module.bias).detach().clone()))
        try:
            result = original_forward(roi, texts, rois, *args, **kwargs)
        finally:
            handle.remove()
        if len(captures) != 2:
            raise RuntimeError('Expected exactly two historical fc_cls calls')
        torch.testing.assert_close(captures[0], captures[1], atol=0, rtol=0)
        state['private'] = captures[0]; state['rois'] = rois
        return result

    def decode(instance, rois, cls_score, bbox_pred, img_shape, scale_factor, rescale=False, cfg=None):
        if cfg is None:
            return original_decode(rois, cls_score, bbox_pred, img_shape, scale_factor, rescale=rescale, cfg=None)
        with torch.autocast(device_type=rois.device.type, enabled=False):
            boxes, scores = original_decode(rois.float(), cls_score.float(), bbox_pred.float(),
                img_shape, scale_factor, rescale=rescale, cfg=None)
            dets, labels, keep = multiclass_nms(boxes, scores, cfg.score_thr, cfg.nms, cfg.max_per_img, return_inds=True)
            checked_nms_indices(boxes, scores, dets, labels, keep)
            ordinary, ordinary_labels = original_decode(rois, cls_score, bbox_pred,
                img_shape, scale_factor, rescale=rescale, cfg=cfg)
            torch.testing.assert_close(ordinary, dets, atol=0, rtol=0)
            torch.testing.assert_close(ordinary_labels, labels, atol=0, rtol=0)
        if scores.shape[1] != 2 or (labels != 0).any():
            raise ValueError('This experiment supports single-class vehicle only')
        image_id = int(rois[0, 0]); mask = state['rois'][:, 0] == image_id
        torch.testing.assert_close(state['rois'][mask], rois, atol=0, rtol=0)
        state['raw'][image_id] = (dets.detach().clone(), labels.detach().clone())
        out = dets.clone()
        corrected = calibrator.scores(state['private'][mask][keep].float().cpu().numpy(),
                                      cls_score[keep, 0].float().cpu().numpy())
        out[:, 4] = torch.as_tensor(corrected, device=out.device, dtype=out.dtype)
        if not torch.isfinite(out).all():
            raise ValueError('Nonfinite calibrated detections')
        corrections.extend((out[:, 4] - dets[:, 4]).cpu().tolist())
        return out, labels

    def simple(instance, *args, **kwargs):
        state['raw'] = {}
        result = original_simple(*args, **kwargs)
        for i, item in enumerate(result):
            if i in state['raw']:
                dets, labels = state['raw'][i]
                raw_results.append(bbox2result(dets, labels, len(item)))
            else:
                if any(len(rows) for rows in item):
                    raise RuntimeError('Missing raw image output')
                raw_results.append([rows.copy() for rows in item])
        return result

    head.forward_test = types.MethodType(forward, head)
    head.get_bboxes = types.MethodType(decode, head)
    roi_head.simple_test = types.MethodType(simple, roi_head)
    try:
        yield raw_results, corrections
    finally:
        for obj, key, existed, value in prior:
            if existed:
                setattr(obj, key, value)
            else:
                delattr(obj, key)


@HOOKS.register_module()
class FinalPrototypeCalibrationHook(DetectorErrorObservationHook):
    def fit(self, runner, phase):
        path, data, rows = self.collect(runner, phase)
        calibrator, report = FinalPrototypeCalibrator.fit(data)
        report.update(cache=str(path), gt=len(data['gt_group']))
        (Path(runner.work_dir) / (phase + '_calibration.json')).write_text(json.dumps(report, indent=2))
        runner.logger.info('FINAL_PROTOTYPE_CALIBRATION %s', json.dumps({k:v for k,v in report.items() if k != 'own_image_counts'}))
        return calibrator, report

    def after_run(self, runner):
        from mmcv import Config
        from mmdet.apis import single_gpu_test
        average = next(h for h in runner.hooks if type(h).__name__ == 'WarmupPolyakAverageHook')
        assert average.count == 988 and average._original is not None
        calibrator, fit_report = self.fit(runner, 'polyak_final')
        eval_hooks = [h for h in runner.hooks if hasattr(h, 'dataloader') and hasattr(h, 'eval_kwargs')]
        assert len(eval_hooks) == 1
        evaluation = eval_hooks[0]; loader = evaluation.dataloader
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        with preserved_observation(model), paired_post_nms(model.roi_head, calibrator) as (raw, correction):
            corrected = single_gpu_test(runner.model, loader)
        assert len(raw) == len(corrected) == len(loader.dataset)
        for a, b in zip(raw, corrected):
            assert len(a) == len(b)
            for aa, bb in zip(a, b):
                np.testing.assert_array_equal(aa[:, :4], bb[:, :4])
        cfg = Config.fromfile(self.source_config)
        # Call the unwrapped evaluator retained by our entry point, rather than
        # overwriting the primary validation export from ordinary EvalHook.
        original = loader.dataset.__class__._calibration_original_evaluate
        metrics = {}
        for name, predictions in (('paired_raw', raw), ('paired_calibrated', corrected)):
            evaluate = export_evaluator(original, Path(runner.work_dir) / name, cfg.data.val.ann_file)
            metrics[name] = evaluate(loader.dataset, predictions, logger=runner.logger, **evaluation.eval_kwargs)
        summary = dict(metrics=metrics, fit=fit_report, same_weights_same_forward=True,
            original_candidates_and_boxes_unchanged=True, mean_abs_probability_change=float(np.mean(np.abs(correction))),
            post_nms=True, second_score_threshold=False, test_fit=False,
            protocol_change='Extra train-only convex fit and post-NMS calibration; base optimization unchanged')
        (Path(runner.work_dir) / 'paired_calibration_results.json').write_text(json.dumps(summary, indent=2))

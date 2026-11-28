"""Observe original pre-NMS boxes/scores without changing a detector operation.

Used only with the single-GPU, rescale=True evaluation protocol. Copies the
actual arguments and output of the existing NMS call, never recomputes boxes
or rescoring. The proposal and final-evaluation observers remain unchanged.
"""
import hashlib
import importlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np


def observe_nms(original, records):
    def nms(boxes, scores, score_thr, nms_cfg, max_num=-1, *args, **kwargs):
        copied_boxes = boxes.detach().cpu().numpy().copy()
        copied_scores = scores.detach().cpu().numpy().copy()
        if (copied_boxes.ndim != 2 or copied_boxes.shape[1] != 4 or
                copied_scores.shape != (len(copied_boxes), 2)):
            raise ValueError('Expected one vehicle class and class-agnostic decoded boxes')
        if not (np.isfinite(copied_boxes).all() and np.isfinite(copied_scores).all()):
            raise ValueError('Nonfinite pre-NMS observation')
        output = original(boxes, scores, score_thr, nms_cfg, max_num, *args, **kwargs)
        if len(output) != 2:
            raise ValueError('Unexpected NMS output contract')
        records.append(dict(boxes=copied_boxes, scores=copied_scores,
            score_thr=float(score_thr), nms_config=dict(nms_cfg), max_num=int(max_num),
            retained_boxes=output[0].detach().cpu().numpy().copy(),
            retained_labels=output[1].detach().cpu().numpy().copy()))
        return output
    return nms


def require_original_coordinates(original):
    def get_bboxes(head, rois, cls_score, bbox_pred, img_shape, scale_factor,
                   rescale=False, cfg=None):
        if cfg is not None and not head.training and not rescale:
            raise ValueError('Stage export requires original-image evaluation coordinates')
        return original(head, rois, cls_score, bbox_pred, img_shape, scale_factor,
                        rescale=rescale, cfg=cfg)
    return get_bboxes


def main():
    from mmcv import Config
    from train_with_proposal_export import main as unchanged_training
    module = importlib.import_module('mmdet.models.SLIP_RS.slip_rs_fcbbox_head')
    cfg = Config.fromfile(sys.argv[1])
    records = []
    nms, get_bboxes = module.multiclass_nms, module.SLIP_RS_FCBBoxHead.get_bboxes
    module.multiclass_nms = observe_nms(nms, records)
    module.SLIP_RS_FCBBoxHead.get_bboxes = require_original_coordinates(get_bboxes)
    try:
        unchanged_training()
    finally:
        module.multiclass_nms = nms
        module.SLIP_RS_FCBBoxHead.get_bboxes = get_bboxes
    root = Path(cfg.work_dir)
    prediction_manifest = json.loads((root/'validation_export.json').read_text())
    proposal_manifest = json.loads((root/'validation_proposals_export.json').read_text())
    if len(records) != prediction_manifest['images']:
        raise ValueError('One pre-NMS observation is required per validation image')
    with Path(prediction_manifest['predictions']).open('rb') as stream:
        predictions = pickle.load(stream)
    with Path(proposal_manifest['proposals']).open('rb') as stream:
        proposals = pickle.load(stream)
    for record, original, proposal in zip(records, predictions, proposals):
        if len(record['boxes']) != len(proposal['proposals']):
            raise ValueError('Proposal and decoded row counts differ')
        for label, values in enumerate(original):
            actual = record['retained_boxes'][record['retained_labels'] == label]
            np.testing.assert_array_equal(actual, values)
    destination = root/'validation_detection_stages_epoch1.pkl'
    with destination.open('xb') as stream:
        pickle.dump(records, stream, protocol=pickle.HIGHEST_PROTOCOL)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    manifest = dict(stages=str(destination), sha256=digest, images=len(records),
        annotation=prediction_manifest['annotation'],
        prediction_manifest=str(root/'validation_export.json'),
        proposal_manifest=str(root/'validation_proposals_export.json'),
        coordinate_system='original image; input to actual unchanged NMS', observer_only=True,
        retained_boxes_exactly_match_original_predictions=True)
    (root/'validation_stages_export.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()

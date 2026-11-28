"""Final detector-error observation without validation-only stage wrappers.

The collector uses resized training-image coordinates after validation. The
stage-export wrapper requires original coordinates and is deliberately not
installed here. Original validation predictions are still saved unchanged.
"""
import importlib


def main():
    from train_with_validation_export import main as train
    bbox = importlib.import_module('mmdet.models.SLIP_RS.slip_rs_fcbbox_head')
    from mmdet.models.SLIP_RS.slip_rs_roi_head import SLIP_RS_RoIHead
    before = (bbox.SLIP_RS_FCBBoxHead.get_bboxes, bbox.multiclass_nms,
              SLIP_RS_RoIHead.simple_test)
    try:
        train()
    finally:
        after = (bbox.SLIP_RS_FCBBoxHead.get_bboxes, bbox.multiclass_nms,
                 SLIP_RS_RoIHead.simple_test)
        if any(a is not b for a, b in zip(before, after)):
            raise RuntimeError('Observation must not replace decoder/NMS/inference')


if __name__ == '__main__':
    main()

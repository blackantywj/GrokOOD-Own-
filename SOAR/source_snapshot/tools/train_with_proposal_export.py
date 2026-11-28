"""Observe unchanged validation proposals as well as original final detections."""
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np


def observe_proposals(original, records):
    def simple_test(head, x, proposal_list, text_embeddings, img_metas, *args, **kwargs):
        if not head.training:
            if len(proposal_list) != len(img_metas):
                raise ValueError('Proposal/meta batch mismatch')
            for proposals, meta in zip(proposal_list, img_metas):
                boxes = proposals.detach().cpu().numpy().copy()
                if boxes.ndim != 2 or boxes.shape[1] != 5:
                    raise ValueError('Expected original Nx5 RPN proposals')
                if not np.isfinite(boxes).all():
                    raise ValueError('Nonfinite RPN proposals')
                records.append(dict(
                    filename=str(meta.get('ori_filename', meta['filename'])),
                    original_shape=list(meta['ori_shape']),
                    image_shape=list(meta['img_shape']),
                    scale_factor=np.asarray(meta['scale_factor']).reshape(-1).tolist(),
                    flip=bool(meta.get('flip', False)), proposals=boxes))
        return original(head, x, proposal_list, text_embeddings, img_metas, *args, **kwargs)
    return simple_test


def main():
    from mmcv import Config
    from mmdet.models.SLIP_RS.slip_rs_roi_head import SLIP_RS_RoIHead
    from train_with_validation_export import main as unchanged_training
    cfg = Config.fromfile(sys.argv[1])
    records = []
    original = SLIP_RS_RoIHead.simple_test
    SLIP_RS_RoIHead.simple_test = observe_proposals(original, records)
    try:
        unchanged_training()
    finally:
        SLIP_RS_RoIHead.simple_test = original
    root = Path(cfg.work_dir)
    prediction_manifest = json.loads((root/'validation_export.json').read_text())
    if len(records) != prediction_manifest['images']:
        raise ValueError('Validation proposal count differs from original evaluation')
    destination = root/'validation_rpn_proposals_epoch1.pkl'
    with destination.open('xb') as stream:
        pickle.dump(records, stream, protocol=pickle.HIGHEST_PROTOCOL)
    digest = hashlib.sha256(destination.read_bytes()).hexdigest()
    manifest = dict(proposals=str(destination), sha256=digest,
        images=len(records), annotation=prediction_manifest['annotation'],
        prediction_manifest=str(root/'validation_export.json'),
        coordinate_system='resized image; divide by recorded scale_factor for original image',
        observer_only=True)
    (root/'validation_proposals_export.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()

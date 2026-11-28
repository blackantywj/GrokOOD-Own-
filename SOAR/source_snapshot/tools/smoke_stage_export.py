"""One real test image: observer cannot alter any original detector result."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmdet.apis import init_detector, set_random_seed
from mmdet.datasets import build_dataset, build_dataloader
from mmdet.models.SLIP_RS.slip_rs_roi_head import SLIP_RS_RoIHead
from train_with_proposal_export import observe_proposals
from train_with_stage_export import observe_nms, require_original_coordinates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir', required=True)
    args = parser.parse_args()
    set_random_seed(3407, deterministic=True)
    torch.use_deterministic_algorithms(True)
    cfg = Config.fromfile(args.config)
    dataset = build_dataset(cfg.data.val)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0,
                             dist=False, shuffle=False)
    data = next(iter(loader))
    model = MMDataParallel(init_detector(cfg, cfg.load_from, device='cuda:0'), device_ids=[0])
    with torch.no_grad():
        expected = model(return_loss=False, rescale=True, **data)
    module = importlib.import_module('mmdet.models.SLIP_RS.slip_rs_fcbbox_head')
    original_nms = module.multiclass_nms
    original_boxes = module.SLIP_RS_FCBBoxHead.get_bboxes
    original_test = SLIP_RS_RoIHead.simple_test
    stages, proposals = [], []
    module.multiclass_nms = observe_nms(original_nms, stages)
    module.SLIP_RS_FCBBoxHead.get_bboxes = require_original_coordinates(original_boxes)
    SLIP_RS_RoIHead.simple_test = observe_proposals(original_test, proposals)
    before = torch.random.get_rng_state(), torch.cuda.get_rng_state()
    try:
        with torch.no_grad():
            actual = model(return_loss=False, rescale=True, **data)
    finally:
        module.multiclass_nms = original_nms
        module.SLIP_RS_FCBBoxHead.get_bboxes = original_boxes
        SLIP_RS_RoIHead.simple_test = original_test
    after = torch.random.get_rng_state(), torch.cuda.get_rng_state()
    for a, b in zip(before, after):
        assert torch.equal(a, b), 'Observer changed RNG'
    assert len(expected) == len(actual) == len(stages) == len(proposals) == 1
    for a, b in zip(expected[0], actual[0]):
        np.testing.assert_array_equal(a, b)
    for label, values in enumerate(actual[0]):
        np.testing.assert_array_equal(values, stages[0]['retained_boxes'][
            stages[0]['retained_labels'] == label])
    assert len(stages[0]['boxes']) == len(proposals[0]['proposals']) > 0
    output = Path(args.work_dir)
    output.mkdir(parents=True, exist_ok=True)
    result = dict(status='passed', images=1, original_predictions_bitwise_equal=True,
        rng_unchanged=True, proposals=len(proposals[0]['proposals']),
        final_detections=sum(len(v) for v in actual[0]),
        score_threshold=stages[0]['score_thr'], nms_config=stages[0]['nms_config'],
        peak_memory_bytes=torch.cuda.max_memory_allocated())
    (output/'smoke_results.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

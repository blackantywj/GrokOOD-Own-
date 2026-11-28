"""Full-training paired visual-axis refresh for the shared transport RoI head.

The historical hook assumes three detector branches and rotates one pair of
visual anchors per branch.  The single-head model has one shared embedding
space, so this version accumulates the same paired cross-covariance for all
three coarse classes and applies one orthogonal Procrustes rotation to the
shared visual anchors.
"""

import json
from pathlib import Path

import numpy as np
import torch
from mmcv import Config
from mmcv.runner import HOOKS, Hook

from transport_migration.full_train_axes import (
    atomic_json,
    digest,
    embeddings,
    image_features,
    rotation_from_cross,
)
from mmdet.models.SLIP_RS.slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead


@HOOKS.register_module()
class SingleHeadFullTrainingPairedAxisHook(Hook):
    """Refresh the shared head's frozen visual anchors once at ``refresh_iter``."""

    def __init__(self, cache, config, axis_path=None, refresh_iter=500):
        self.cache = Path(cache)
        self.config = config
        self.axis_path = Path(axis_path) if axis_path is not None else None
        self.refresh_iter = int(refresh_iter)
        self.refresh_count = 0

    def before_run(self, runner):
        self.audit = json.loads((self.cache / 'complete.json').read_text())
        self.cfg = Config.fromfile(self.config, import_custom_modules=False)
        assert digest(self.cfg.data.train.ann_file) == self.audit['annotation_sha256']
        assert digest(self.cfg.load_from) == self.audit['checkpoint_sha256']
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        assert hasattr(model, 'roi_head') and not getattr(model, 'extra_roi_heads', [])
        self.roi = model.roi_head
        assert isinstance(self.roi.bbox_head, SLIP_RS_FCBBoxHead)
        if self.axis_path is not None:
            payload = torch.load(self.axis_path, map_location='cpu', weights_only=False)
            for key, field in [
                ('axis', 'frozen_visual_task_axis'),
                ('pos_proto', 'frozen_visual_pos_proto'),
                ('neg_proto', 'frozen_visual_neg_proto'),
            ]:
                torch.testing.assert_close(
                    getattr(self.roi.bbox_head, field).float().cpu(),
                    payload[key], atol=1e-6, rtol=1e-5)

    def after_train_iter(self, runner):
        if runner.iter + 1 != self.refresh_iter:
            return

        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        roi = model.roi_head
        device = next(model.parameters()).device
        cross = torch.zeros(512, 512, dtype=torch.float64, device=device)
        norm_sum = torch.zeros((), dtype=torch.float64, device=device)
        processed = 0
        modes = {module: module.training for module in model.modules()}
        parameters = [(p, p.data) for p in model.parameters() if p.dtype != torch.float32]
        buffers = [
            (module, key, value)
            for module in model.modules()
            for key, value in module._buffers.items()
            if value is not None and value.is_floating_point() and value.dtype != torch.float32
        ]
        fp16_flags = [
            (module, module.fp16_enabled)
            for module in model.modules()
            if hasattr(module, 'fp16_enabled')
        ]
        try:
            for module, _ in fp16_flags:
                module.fp16_enabled = False
            for parameter, value in parameters:
                parameter.data = value.float()
            for module, key, value in buffers:
                module._buffers[key] = value.float()
            model.eval()
            with torch.no_grad(), torch.autocast('cuda', enabled=False):
                for shard in self.audit['shards']:
                    rows = torch.load(self.cache / shard, map_location='cpu', weights_only=False)
                    for row in rows:
                        features, _, _ = image_features(model, self.cfg, row['info'])
                        for coarse_id in (1, 2, 3):
                            mask = row['labels'] == coarse_id
                            boxes = row['boxes'][mask].to(device)
                            negatives = row['negatives'].to(device)
                            all_boxes = torch.cat((boxes, negatives))
                            if not len(all_boxes):
                                continue
                            current = embeddings(roi, features, all_boxes).double()
                            old = torch.cat((
                                row['positive_features'][mask],
                                row['negative_features'],
                            )).to(device).double()
                            weights = current.new_empty(len(current))
                            if len(boxes):
                                weights[:len(boxes)] = (
                                    0.5 / self.audit['positive_images'][coarse_id - 1] /
                                    len(boxes))
                            if len(negatives):
                                weights[len(boxes):] = (
                                    0.5 / self.audit['background_images'] /
                                    len(negatives))
                            cross += old.T @ (weights[:, None] * current)
                            norm_sum += (
                                weights * (old.square().sum(1) + current.square().sum(1))
                            ).sum()
                        processed += 1
                    runner.logger.info(
                        'SINGLE_HEAD_FULL_TRAIN_REFRESH %d/%d',
                        processed, self.audit['images'])
        finally:
            for module, flag in fp16_flags:
                module.fp16_enabled = flag
            for parameter, value in parameters:
                parameter.data = value
            for module, key, value in buffers:
                module._buffers[key] = value
            for module, mode in modes.items():
                module.training = mode

        assert processed == self.audit['images']
        matrix = cross.cpu().numpy()
        rotation, rank = rotation_from_cross(matrix)
        fields = (
            'frozen_visual_pos_proto',
            'frozen_visual_neg_proto',
            'frozen_visual_task_axis',
        )
        anchors = np.stack([
            getattr(roi.bbox_head, key).detach().float().cpu().numpy()
            for key in fields
        ]).astype(float)
        moved = anchors @ rotation
        gram = float(np.max(np.abs(moved @ moved.T - anchors @ anchors.T)))
        orth = float(np.linalg.norm(rotation.T @ rotation - np.eye(512)))
        assert gram < 1e-6 and orth < 1e-6
        for key, value in zip(fields, moved):
            buffer = getattr(roi.bbox_head, key)
            buffer.copy_(torch.as_tensor(value, device=buffer.device, dtype=buffer.dtype))

        stats = dict(
            iteration=runner.iter + 1,
            images=processed,
            rank=rank,
            anchor_gram_error=gram,
            orthogonality_error=orth,
            paired_before_mse=float(norm_sum) - 2 * float(np.trace(matrix)),
            paired_after_mse=float(norm_sum) - 2 * float(np.sum(rotation * matrix)),
        )
        runner.logger.info('SINGLE_HEAD_AXIS_REFRESH %s', stats)
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            output = Path(runner.work_dir)
            atomic_json(output / 'single_head_paired_transport_refresh.json', stats)
            torch.save(
                dict(
                    axis=roi.bbox_head.frozen_visual_task_axis.detach().float().cpu(),
                    pos_proto=roi.bbox_head.frozen_visual_pos_proto.detach().float().cpu(),
                    neg_proto=roi.bbox_head.frozen_visual_neg_proto.detach().float().cpu(),
                    split='single-head paired refresh',
                    iteration=runner.iter + 1,
                ),
                output / 'single_head_transport_axis_iter500.pth',
            )
        self.refresh_count += 1

    def after_run(self, runner):
        assert self.refresh_count == 1, 'Expected single-head paired refresh exactly once'

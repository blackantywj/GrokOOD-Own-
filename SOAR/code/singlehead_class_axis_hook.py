"""Refresh three class-specific visual axes using the complete training cache."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from mmcv import Config
from mmcv.runner import HOOKS, Hook

from transport_migration.full_train_axes import (
    atomic_json,
    digest,
    embeddings,
    image_features,
    rotation_from_cross,
)


@HOOKS.register_module()
class SingleHeadClassAxisRefreshHook(Hook):
    def __init__(self, cache, config, axis_path, hard_cache, refresh_iter=500):
        self.cache = Path(cache)
        self.hard_cache = Path(hard_cache)
        self.config = config
        self.axis_path = Path(axis_path)
        self.refresh_iter = int(refresh_iter)
        self.refresh_count = 0

    def before_run(self, runner):
        self.audit = json.loads((self.cache / 'complete.json').read_text())
        self.cfg = Config.fromfile(self.config, import_custom_modules=False)
        assert digest(self.cfg.data.train.ann_file) == self.audit['annotation_sha256']
        assert digest(self.cfg.load_from) == self.audit['checkpoint_sha256']
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        self.roi = model.roi_head
        self.head = self.roi.bbox_head
        payload = torch.load(self.axis_path, map_location='cpu', weights_only=False)
        assert payload['annotation_sha256'] == self.audit['annotation_sha256']
        assert payload['checkpoint_sha256'] == self.audit['checkpoint_sha256']
        self.axis_payload = payload
        hard_audit = json.loads((self.hard_cache / 'complete.json').read_text())
        assert hard_audit['annotation_sha256'] == self.audit['annotation_sha256']
        assert hard_audit['checkpoint_sha256'] == self.audit['checkpoint_sha256']
        assert hard_audit['images'] == self.audit['images']
        assert hard_audit['background_images'] == payload['background_images']
        torch.testing.assert_close(self.head.frozen_visual_class_scales.cpu(), payload['scales'])
        torch.testing.assert_close(self.head.frozen_visual_class_axes.cpu(),
                                   payload['axes'], atol=1e-6, rtol=1e-5)

    def after_train_iter(self, runner):
        if runner.iter + 1 != self.refresh_iter:
            return
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        device = next(model.parameters()).device
        crosses = [torch.zeros(512, 512, dtype=torch.float64, device=device)
                   for _ in range(3)]
        norms = [torch.zeros((), dtype=torch.float64, device=device) for _ in range(3)]
        counts = [0, 0, 0]
        background_counts = [0, 0, 0]
        modes = {module: module.training for module in model.modules()}
        parameters = [(p, p.data) for p in model.parameters() if p.dtype != torch.float32]
        buffers = [(module, key, value) for module in model.modules()
                   for key, value in module._buffers.items()
                   if value is not None and value.is_floating_point()
                   and value.dtype != torch.float32]
        flags = [(module, module.fp16_enabled) for module in model.modules()
                 if hasattr(module, 'fp16_enabled')]
        try:
            for module, _ in flags:
                module.fp16_enabled = False
            for parameter, value in parameters:
                parameter.data = value.float()
            for module, key, value in buffers:
                module._buffers[key] = value.float()
            model.eval()
            with torch.no_grad(), torch.autocast('cuda', enabled=False):
                for shard in self.audit['shards']:
                    rows = torch.load(self.cache / shard, map_location='cpu', weights_only=False)
                    hard_rows = torch.load(self.hard_cache / shard, map_location='cpu', weights_only=False)
                    assert len(hard_rows) == len(rows)
                    for row, hard_row in zip(rows, hard_rows):
                        assert row['info']['id'] == hard_row['image_id']
                        features, _, _ = image_features(model, self.cfg, row['info'])
                        for class_id in range(3):
                            mask = row['labels'] == class_id + 1
                            boxes = row['boxes'][mask].to(device)
                            negatives = hard_row['class_negatives'][class_id].to(device)
                            if not len(boxes) and not len(negatives):
                                continue
                            current = embeddings(
                                self.roi, features, torch.cat((boxes, negatives))).double()
                            old = torch.cat((row['positive_features'][mask],
                                             hard_row['class_negative_features'][class_id])).to(device).double()
                            weights = current.new_empty(len(current))
                            if len(boxes):
                                weights[:len(boxes)] = (
                                    0.5 / self.audit['positive_images'][class_id] / len(boxes))
                            if len(negatives):
                                weights[len(boxes):] = (
                                    0.5 / self.axis_payload['background_images'][class_id] /
                                    len(negatives))
                            crosses[class_id] += old.T @ (weights[:, None] * current)
                            norms[class_id] += (
                                weights * (old.square().sum(1) + current.square().sum(1))
                            ).sum()
                            counts[class_id] += int(len(boxes) > 0)
                            background_counts[class_id] += int(len(negatives) > 0)
        finally:
            for module, flag in flags:
                module.fp16_enabled = flag
            for parameter, value in parameters:
                parameter.data = value
            for module, key, value in buffers:
                module._buffers[key] = value
            for module, mode in modes.items():
                module.training = mode
        assert counts == self.audit['positive_images']
        assert background_counts == self.axis_payload['background_images']

        before, after, ranks = [], [], []
        with torch.no_grad():
            for class_id in range(3):
                cross = crosses[class_id].cpu().numpy()
                rotation, rank = rotation_from_cross(cross)
                fields = ('pos_proto', 'neg_proto', 'axis')
                keys = ('frozen_visual_class_pos_protos',
                        'frozen_visual_class_neg_protos',
                        'frozen_visual_class_axes')
                old = np.stack([getattr(self.head, key)[class_id].cpu().numpy()
                                for key in keys]).astype(float)
                assert np.linalg.norm(rotation.T @ rotation - np.eye(512)) < 1e-6
                new = old @ rotation
                assert np.max(np.abs(new @ new.T - old @ old.T)) < 1e-6
                for key, value in zip(keys, new):
                    getattr(self.head, key)[class_id].copy_(
                        torch.as_tensor(value, device=device, dtype=torch.float32))
                before.append(float(norms[class_id]) - 2 * float(np.trace(cross)))
                after.append(float(norms[class_id]) - 2 * float(np.sum(rotation * cross)))
                ranks.append(rank)
        self.head.frozen_visual_class_axes.copy_(
            torch.nn.functional.normalize(self.head.frozen_visual_class_axes, dim=-1))
        runner.logger.info('SINGLE_HEAD_CLASS_AXIS_REFRESH %s', dict(
            iteration=runner.iter + 1, images=counts, background_images=background_counts, ranks=ranks,
            paired_before_mse=before, paired_after_mse=after))
        if not dist.is_initialized() or dist.get_rank() == 0:
            output = Path(runner.work_dir)
            atomic_json(output / 'single_head_class_axis_refresh.json', dict(
                iteration=runner.iter + 1, images=counts, background_images=background_counts, ranks=ranks,
                paired_before_mse=before, paired_after_mse=after))
            torch.save(dict(
                axes=self.head.frozen_visual_class_axes.detach().float().cpu(),
                pos_proto=self.head.frozen_visual_class_pos_protos.detach().float().cpu(),
                neg_proto=self.head.frozen_visual_class_neg_protos.detach().float().cpu(),
                names=['vehicle', 'ship', 'plane'], iteration=runner.iter + 1,
                scales=self.head.frozen_visual_class_scales.detach().float().cpu(),
                scale_policy='frozen initial full-training class projection RMS',
            ), output / 'class_visual_axes_iter500.pth')
        self.refresh_count += 1

    def after_run(self, runner):
        assert self.refresh_count == 1, 'Expected one class-axis refresh'

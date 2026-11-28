"""DDP audit: rank-specific diagnostics and rank-zero checkpoint writes."""
import hashlib
import json
import math
import time
from pathlib import Path

import torch
import torch.distributed as dist
from mmcv.runner import HOOKS
from intersep_ablation import AblationAuditHook


@HOOKS.register_module()
class DDPAblationAuditHook(AblationAuditHook):
    def before_run(self, runner):
        self.rank = dist.get_rank()
        model = runner.model.module
        assert not model.roi_head.bbox_head.use_dosl
        assert model.roi_head.bbox_head.dosl_lambda_intraorth == 0
        assert model.roi_head.bbox_head.dosl_visual_axis_path is None
        assert not any(type(h).__name__ == 'SingleHeadFullTrainingPairedAxisHook' for h in runner.hooks)
        assert len(model.branches) == 1
        assert model.roi_contrastive_weight == .05
        assert model.roi_contrastive_temperature == .1
        assert model.roi_contrastive_balance_power == 1.
        assert model.ablation == 'sibling_ignore_no_query_balance'
        digest = hashlib.sha256()
        for name, value in model.named_parameters():
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        record = dict(ablation=model.ablation, rank=self.rank,
                      world_size=dist.get_world_size(),
                      initial_parameter_sha256=digest.hexdigest(),
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      auxiliary_chunk=model.auxiliary_chunk)
        assert digest.hexdigest() == 'f37f2efac4e5ec97efe598d5ae8e0775f668737b3c0530181a129df6e7fa24db'
        record.update(intersep_weight=.05, roi_cap=32, intraorth_weight=0., axis_refresh=False, heads=1)
        hashes = [None] * dist.get_world_size()
        dist.all_gather_object(hashes, record['initial_parameter_sha256'])
        assert len(set(hashes)) == 1, hashes
        work = Path(runner.work_dir)
        (work/f'startup_verified_rank{self.rank}.json').write_text(json.dumps(record, indent=2))
        if self.rank == 0:
            (work/'startup_verified.json').write_text(json.dumps(record, indent=2))
        self.started = time.time()

    def after_train_iter(self, runner):
        if self.rank == 0:
            super().after_train_iter(runner)
        values = runner.outputs.get('log_vars', {})
        assert all(math.isfinite(float(v)) for v in values.values()), values
        assert 'loss_roi_intersep_major_prototype' in values
        scale = .05 * min((runner.iter + 1) / 500., 1.)
        assert math.isclose(values['loss_roi_intersep_major_prototype'],
                            values['roi_intersep_major_prototype_raw'] * scale,
                            rel_tol=2e-5, abs_tol=1e-7)
        step = runner.iter + 1
        if step in (1, 5, 10, 50) or step % 100 == 0:
            record = dict(rank=self.rank, iter=step, max_iters=runner.max_iters,
                          max_memory_mb=torch.cuda.max_memory_allocated()/1024**2,
                          loss=float(values.get('loss', 0.)),
                          intersep={k:float(v) for k,v in values.items() if 'intersep' in k or 'ablation_' in k or 'contrastive_rois' in k})
            path = Path(runner.work_dir)/f'training_progress_rank{self.rank}.json'
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(record, indent=2))
            temp.replace(path)

    def after_train_epoch(self, runner):
        if self.rank == 0:
            super().after_train_epoch(runner)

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
        head = model.roi_head.bbox_head
        assert head.use_dosl and math.isclose(head.dosl_lambda_intraorth, 0.05)
        assert type(head).__name__ == "AllFineWithinMajorBBoxHead"
        assert head.dosl_intraorth_finepair_subsuper_mean
        assert head.dosl_lambda_con == 0 and model.roi_contrastive_weight == 0.4
        assert len(model.branches) == 1
        assert model.roi_contrastive_temperature == 0.1
        assert model.roi_contrastive_balance_power == 1.0
        assert model.ablation == 'sibling_ignore_no_query_balance'
        assert not head.dosl_intraorth_use_class_prototypes
        hooks = [h for h in runner.hooks if type(h).__name__ == 'SingleHeadClassAxisRefreshHook']
        assert len(hooks) == 1 and hooks[0].refresh_iter == 500
        assert head.frozen_visual_class_axes.shape == (3, 512)
        assert head.frozen_visual_class_scales.shape == (3,)
        assert not head.dosl_intraorth_local_gradient_protection
        assert not head.dosl_legacy_cls_loss, 'BBox/classification normalization must remain unchanged'
        from importlib import import_module; reduction = import_module('mmdet.models.SLIP_RS.finepair_reduction')
        assert Path(reduction.__file__).resolve().is_relative_to(Path(runner.work_dir).resolve())
        probe = torch.tensor(6.)
        torch.testing.assert_close(reduction.superclass_mean([probe], [0], probe * 0), torch.tensor(2.))
        states = [None] * dist.get_world_size()
        dist.all_gather_object(states, (head.frozen_visual_class_axes.cpu().tolist(), head.frozen_visual_class_scales.cpu().tolist()))
        assert all(v == states[0] for v in states)
        digest = hashlib.sha256()
        for name, value in model.named_parameters():
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        record = dict(ablation=model.ablation, rank=self.rank,
                      world_size=dist.get_world_size(),
                      initial_parameter_sha256=digest.hexdigest(),
                      trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      auxiliary_chunk=model.auxiliary_chunk)
        record.update(finepair_only=True, within_major_only=True,
                      unknown_policy="missing/invalid fine labels excluded from pairs",
                      class_specific_visual_axes=True,
                      subclass_mean=True, superclass_mean=True,
                      intraorth_weight=head.dosl_lambda_intraorth, intersep_weight=0.4, roi_cap=16, intersep_warmup_steps=500, intraorth_warmup_steps=1000, axis_refresh_iter=500,
                      class_axis_norms=head.frozen_visual_class_axes.float().norm(dim=-1).tolist(),
                      class_scales=head.frozen_visual_class_scales.float().tolist(),
                      gradient_protection=False,
                      superclass_denominator=3, bbox_normalization="unchanged_positive_per_image",
                      bbox_head_source=__import__('inspect').getfile(type(head)))
        assert record['initial_parameter_sha256'] == 'f37f2efac4e5ec97efe598d5ae8e0775f668737b3c0530181a129df6e7fa24db'
        hashes = [None] * dist.get_world_size()
        dist.all_gather_object(hashes, record['initial_parameter_sha256'])
        assert len(set(hashes)) == 1, hashes
        work = Path(runner.work_dir)
        (work/f'startup_verified_rank{self.rank}.json').write_text(json.dumps(record, indent=2))
        if self.rank == 0:
            (work/'startup_verified.json').write_text(json.dumps(record, indent=2))
        self.started = time.time()

    def after_train_iter(self, runner):
        head = runner.model.module.roi_head.bbox_head
        if self.rank == 0:
            super().after_train_iter(runner)
        values = runner.outputs.get('log_vars', {})
        assert all(math.isfinite(float(v)) for v in values.values()), values
        assert float(values.get('intraorth_finepair_cross_super_count', 0)) == 0
        assert float(values.get('intraorth_finepair_unknown_count', 0)) == 0
        assert head.intraorth_warmup_steps == 1000
        assert head.intraorth_step == runner.iter == runner.model.module.contrastive_step
        factor = min((runner.iter + 1) / 1000.0, 1.0)
        assert math.isclose(float(values['intraorth_warmup_factor']), factor, rel_tol=2e-5)
        if 'dosl_intraorth_raw' in values:
            assert math.isclose(float(values['loss_dosl_intraorth']),
                                head.dosl_lambda_intraorth * factor * float(values['dosl_intraorth_raw']),
                                rel_tol=2e-5, abs_tol=1e-7)
        assert 'loss_roi_intersep_major_prototype' in values
        intersep_scale = 0.4 * min((runner.iter + 1) / 500.0, 1.0)
        assert math.isclose(float(values['loss_roi_intersep_major_prototype']),
                            float(values['roi_intersep_major_prototype_raw']) * intersep_scale,
                            rel_tol=2e-5, abs_tol=1e-7)
        step = runner.iter + 1
        if step in (1, 5, 10, 50) or step % 100 == 0:
            record = dict(rank=self.rank, iter=step, max_iters=runner.max_iters,
                          max_memory_mb=torch.cuda.max_memory_allocated()/1024**2,
                          loss=float(values.get('loss', 0.)),
                          intraorth={k:float(v) for k,v in values.items() if 'intraorth' in k},
                          intersep={k:float(v) for k,v in values.items() if 'intersep' in k or 'ablation_' in k or 'contrastive_rois' in k})
            path = Path(runner.work_dir)/f'training_progress_rank{self.rank}.json'
            temp = path.with_suffix('.tmp')
            temp.write_text(json.dumps(record, indent=2))
            temp.replace(path)

    def after_train_epoch(self, runner):
        if self.rank == 0:
            super().after_train_epoch(runner)

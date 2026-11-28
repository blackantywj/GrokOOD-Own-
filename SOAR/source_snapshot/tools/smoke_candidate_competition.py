"""Ten-iteration smoke test for the candidate competition experiment."""
import argparse
import json
import math
from pathlib import Path
import runpy
import sys

import torch
from mmcv import Config
from mmcv.runner import HOOKS, Hook

from smoke_prototype_split import SmokeComplete
from smoke_prototype_even_readout import EvenReadoutGradientProbe


@HOOKS.register_module()
class CompetitionGradientProbe(EvenReadoutGradientProbe):
    def after_train_iter(self, runner):
        model = runner.model.module
        roi = model.roi_head
        protected = [p for name, p in model.named_parameters()
                     if p.requires_grad and not name.startswith('roi_head.competition.')]
        extra = list(roi.competition.parameters())
        grads = torch.autograd.grad(roi._competition_train_loss, protected + extra,
                                    retain_graph=True, allow_unused=True)
        assert all(g is None for g in grads[:len(protected)])
        extra_grads = [g for g in grads[len(protected):] if g is not None]
        assert extra_grads and all(torch.isfinite(g).all() for g in extra_grads)
        norm = sum(float(g.float().square().sum()) for g in extra_grads) ** .5
        if float(roi._competition_train_loss.detach()) > 0:
            assert norm > 0
        # Also verify the reference IntraOrth common/private/backbone gradient route.
        super().after_train_iter(runner)
        roi.bbox_head._smoke_output_gradients['competition_gradient_norm'] = norm
        roi.bbox_head._smoke_output_gradients['competition_detector_gradient_norm'] = 0.
        roi._competition_train_loss = None


@HOOKS.register_module()
class CandidateCompetitionSmokeHook(Hook):
    def __init__(self):
        self.records = []
        self.steps = 0
        self.previous_steps = 0

    def before_run(self, runner):
        self._step_handle = runner.optimizer.register_step_post_hook(
            lambda *_args, **_kwargs: setattr(self, 'steps', self.steps + 1))

    def before_train_iter(self, runner):
        self.scales_before = [float(h.loss_scaler.get_scale()) for h in runner.hooks
            if hasattr(h, 'loss_scaler') and hasattr(h.loss_scaler, 'get_scale')]

    def after_train_iter(self, runner):
        model = runner.model.module
        roi = model.roi_head
        values = {k: float(v) for k, v in runner.outputs['log_vars'].items()}
        assert type(roi).__name__ == 'CandidateCompetitionRoIHead'
        head = roi.bbox_head
        assert type(head).__name__ == 'PrototypeEvenReadoutBBoxHead'
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
        assert model.backbone.lora_r == 0
        assert all(p.requires_grad for p in model.backbone.parameters())
        assert not any(p.requires_grad for p in model.text_encoder.parameters())
        assert all(math.isfinite(v) for v in values.values())
        assert values.get('loss_candidate_competition', 0.) >= 0.
        keys = ('competition_candidate_count', 'competition_eligible_count',
                'competition_matched_count', 'competition_pair_count',
                'competition_permuted_fraction', 'competition_correction_rms')
        record = {k: values[k] for k in keys if k in values}
        record['loss_candidate_competition'] = values['loss_candidate_competition']
        record['optimizer_steps'] = self.steps
        record['loss_dosl_intraorth'] = values['loss_dosl_intraorth']
        record.update(head._smoke_output_gradients)
        record['amp_scales'] = [float(h.loss_scaler.get_scale()) for h in runner.hooks
            if hasattr(h, 'loss_scaler') and hasattr(h.loss_scaler, 'get_scale')]
        if self.steps == self.previous_steps:
            assert any(a < b for a, b in zip(record['amp_scales'], self.scales_before))
        else:
            assert all(torch.isfinite(p.grad).all() for p in roi.competition.parameters()
                       if p.grad is not None)
        self.previous_steps = self.steps
        if runner.iter == 0:
            assert values['competition_permuted_fraction'] == 0
            baseline = json.loads(Path('work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/smoke/smoke_results.json').read_text())['records'][0]
            fields = ('loss_rpn_cls', 'loss_rpn_bbox', 'loss_cls', 'loss_bbox',
                      'loss_dosl_con', 'loss_dosl_intraorth',
                      'intraorth_support_margin_scale', 'intraorth_support_pair_count')
            record['initial_reference_differences'] = {
                key: values[key] - baseline[key] for key in fields}
            assert all(abs(v) < 1e-5 for v in record['initial_reference_differences'].values())
        self.records.append(record)
        (Path(runner.work_dir) / 'smoke_records.json').write_text(
            json.dumps(self.records, indent=2, allow_nan=False))
        if runner.iter != 9:
            return
        assert any(r['competition_candidate_count'] > 0 for r in self.records)
        assert any(r['competition_eligible_count'] > 0 for r in self.records)
        assert any(r['loss_candidate_competition'] > 0 for r in self.records)
        assert self.steps > 0
        assert any(r['loss_dosl_intraorth'] > 0 for r in self.records)
        path = Path(runner.work_dir) / 'smoke_results.json'
        path.write_text(json.dumps(dict(
            status='passed', iterations=10, seed=3407, deterministic=True,
            successful_optimizer_steps=self.steps,
            peak_gpu_memory_bytes=torch.cuda.max_memory_allocated(),
            competition_gradients_isolated=True, intraorth_gradient_route_verified=True,
            records=self.records),
            indent=2))
        raise SmokeComplete()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir', required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable; refusing CPU/FP16 fallback')
    cfg = Config.fromfile(args.config)
    output = Path(args.work_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cfg.work_dir = str(output)
    cfg.custom_hooks = list(cfg.custom_hooks or []) + [
        dict(type='CompetitionGradientProbe', priority='VERY_HIGH'),
        dict(type='CandidateCompetitionSmokeHook', priority='LOWEST')]
    cfg.log_config.interval = 1
    cfg.checkpoint_config = None
    snapshot = output / 'smoke_config.py'
    cfg.dump(str(snapshot))
    sys.argv = ['tools/train.py', str(snapshot), '--seed', '3407',
                '--deterministic', '--gpu-id', '0', '--no-validate']
    try:
        runpy.run_path('tools/train.py', run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Training ended before ten smoke iterations')


if __name__ == '__main__':
    main()

"""Run the ten-iteration common-geometry smoke using the LOO protocol.

The LOO smoke hooks own the protocol checks (finite losses, dynamic AMP,
objective routing, and model-shape contracts).  This module only observes
the extra zero-initialized geometry readout and its gradients; it does not
change the model, losses, optimizer, or data stream.
"""

import argparse
import json
import math
from pathlib import Path
import runpy
import sys
import types

import torch
from mmcv import Config
from mmcv.runner import HOOKS

# The historical smoke scripts are invoked from ``mmdetection_sliprs`` and
# import their sibling modules as top-level names.  Keep that interface while
# also making this new CLI importable from the repository root in CPU tests.
_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from smoke_ood450_loo import LOOSourceGradientProbe, LOOSourceSmokeHook
from smoke_prototype_split import SmokeComplete


def _autograd_grad(output, parameter):
    """Return an optional gradient without manufacturing a graph edge."""

    if output is None or not torch.is_tensor(output) or not output.requires_grad:
        return None
    return torch.autograd.grad(
        output, parameter, retain_graph=True, allow_unused=True)[0]


def _finite_norm(gradient, name):
    """Validate a probe gradient and return its FP32 norm."""

    if gradient is None:
        raise AssertionError(f'{name} did not reach common_geometry_weight')
    if not torch.isfinite(gradient).all():
        raise AssertionError(f'{name} gradient is non-finite')
    return float(gradient.float().norm())


@HOOKS.register_module()
class CommonGeometryGradientProbe(LOOSourceGradientProbe):
    """Add geometry-weight VJPs to the inherited LOO gradient probe."""

    def before_run(self, runner):
        super().before_run(runner)
        head = runner.model.module.roi_head.bbox_head
        original_loss = head.loss
        self.bbox_loss = None

        def observe_loss(instance, *args, **kwargs):
            result = original_loss(*args, **kwargs)
            self.bbox_loss = result.get('loss_bbox')
            if isinstance(self.bbox_loss, (list, tuple)):
                self.bbox_loss = sum(self.bbox_loss)
            return result

        # Keep the original bound method and return value untouched.  This is
        # observation only; in particular it does not add a control forward.
        head.loss = types.MethodType(observe_loss, head)

    def after_train_iter(self, runner):
        head = runner.model.module.roi_head.bbox_head
        geometry_weight = head.common_geometry_weight
        if self.bbox_loss is None:
            raise AssertionError('bbox loss was not observed before the VJP probe')

        # These are deliberately computed before the inherited probe clears
        # ``self.intraorth``.  IntraOrth must not acquire a direct edge to the geometry
        # readout, including when its value is an exact zero graph.
        intraorth_gradient = _autograd_grad(self.intraorth, geometry_weight)
        if intraorth_gradient is not None:
            if not torch.isfinite(intraorth_gradient).all():
                raise AssertionError('IntraOrth geometry gradient is non-finite')
            if torch.count_nonzero(intraorth_gradient) != 0:
                raise AssertionError('IntraOrth reached common_geometry_weight')

        bbox_gradient = _autograd_grad(self.bbox_loss, geometry_weight)
        total_gradient = _autograd_grad(runner.outputs['loss'], geometry_weight)
        bbox_norm = _finite_norm(bbox_gradient, 'bbox')
        total_norm = _finite_norm(total_gradient, 'total')
        extra = dict(
            geometry_weight_grad_norm=total_norm,
            geometry_bbox_weight_grad_norm=bbox_norm,
            geometry_total_weight_grad_norm=total_norm,
            geometry_intraorth_weight_grad_norm=(
                0. if intraorth_gradient is None else float(intraorth_gradient.float().norm())),
        )

        # The parent performs the established detector/common/private/IntraOrth
        # checks and then clears self.intraorth/self.con.  Attach our observations
        # only after it has finished assigning its own stats dictionary.
        super().after_train_iter(runner)
        head._loo_gradient_stats.update(extra)


@HOOKS.register_module()
class CommonGeometrySmokeHook(LOOSourceSmokeHook):
    """Inherited LOO LOWEST hook plus the common-geometry admission gates."""

    _GEOMETRY_VALUES = (
        'geometry_weight_norm',
        'geometry_delta_abs',
        'geometry_delta_cast_abs',
        'geometry_output_change_abs',
    )

    def _geometry_values(self, runner):
        values = {k: float(v) for k, v in runner.outputs['log_vars'].items()}
        missing = [key for key in self._GEOMETRY_VALUES if key not in values]
        if missing:
            raise AssertionError(
                'common-geometry model did not report: ' + ', '.join(missing))
        for key in self._GEOMETRY_VALUES:
            if not math.isfinite(values[key]):
                raise AssertionError(f'{key} is non-finite')
        return values

    def _augment_written_record(self, runner, values):
        """Add model geometry values after the inherited hook writes records."""

        extra = {key: values[key] for key in self._GEOMETRY_VALUES}
        if not self.records:
            raise AssertionError('inherited LOO hook did not append a record')
        self.records[-1].update(extra)
        output = Path(runner.work_dir)
        (output / 'smoke_records.json').write_text(
            json.dumps(self.records, indent=2, allow_nan=False))

        # At iteration ten the inherited hook writes the final report and
        # raises SmokeComplete.  Preserve its metadata while replacing its
        # records with the geometry-complete records list.
        result_path = output / 'smoke_results.json'
        if result_path.exists():
            result = json.loads(result_path.read_text())
            result['records'] = self.records
            result_path.write_text(json.dumps(result, indent=2, allow_nan=False))

    def after_train_iter(self, runner):
        model = runner.model.module
        head = model.roi_head.bbox_head
        values = self._geometry_values(runner)

        step = self.optimizer_steps > self.previous_steps
        weight_gradient = head.common_geometry_weight.grad
        if weight_gradient is None:
            raise AssertionError('common_geometry_weight has no training gradient')
        if step:
            if not torch.isfinite(weight_gradient).all():
                raise AssertionError('successful AMP step had a non-finite geometry gradient')
            if float(weight_gradient.float().norm()) <= 0:
                raise AssertionError('successful AMP step had zero geometry gradient')

        if runner.iter == 0 and values['geometry_weight_norm'] != 0.0:
            raise AssertionError(
                'zero-initialized common_geometry_weight changed before iteration one')

        # The inherited hook writes ``status='passed'`` and raises
        # SmokeComplete at iteration ten.  Check our final admission gates
        # first, so a failed geometry candidate can never leave a misleading
        # passed smoke_results.json behind.
        if runner.iter == 9:
            output_changed = values['geometry_output_change_abs'] > 0 or any(
                record['geometry_output_change_abs'] > 0
                for record in self.records)
            weight_changed = values['geometry_weight_norm'] > 0 or any(
                record['geometry_weight_norm'] > 0 for record in self.records)
            if not output_changed:
                raise AssertionError(
                    'ten iterations produced no effective bbox-output change')
            if not weight_changed:
                raise AssertionError(
                    'ten iterations produced no nonzero geometry readout')

        try:
            # Reuse all inherited finite-loss, AMP, routing, and shape checks.
            super().after_train_iter(runner)
        except SmokeComplete:
            self._augment_written_record(runner, values)
            raise
        self._augment_written_record(runner, values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir', required=True)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    output = Path(args.work_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    cfg.work_dir = str(output)
    cfg.custom_hooks.extend([
        dict(type='CommonGeometryGradientProbe', priority='VERY_HIGH'),
        dict(type='CommonGeometrySmokeHook', priority='LOWEST'),
    ])
    cfg.log_config.interval = 1
    cfg.checkpoint_config = None
    snapshot = output / 'smoke_config.py'
    cfg.dump(str(snapshot))

    sys.argv = [
        'tools/train.py', str(snapshot), '--seed', '3407', '--deterministic',
        '--gpu-id', '0', '--no-validate',
    ]
    try:
        runpy.run_path('tools/train.py', run_name='__main__')
    except SmokeComplete:
        return
    raise RuntimeError('Training ended before ten smoke iterations')


if __name__ == '__main__':
    main()

import torch

from mmcv.runner import HOOKS, Hook


@HOOKS.register_module()
class OfflineIntraOrthScaleCalibrationHook(Hook):
    """Calibrate the IntraOrth margin denominator before optimizer updates.

    The hook consumes a deterministic prefix of the training loader while
    gradients are disabled.  The bbox head records detached pair-margin RMS
    values; their population RMS is then frozen as the IntraOrth scale.  The loader is recreated by
    the runner for the actual epoch, so no training batch is removed.
    """

    def __init__(self, max_batches=100):
        self.max_batches = max(int(max_batches), 1)
        self._done = False

    @staticmethod
    def _unwrap(model):
        return model.module if hasattr(model, 'module') else model

    def before_train_epoch(self, runner):
        if self._done:
            return
        model = self._unwrap(runner.model)
        head = getattr(getattr(model, 'roi_head', None), 'bbox_head', None)
        if head is None or not getattr(head, 'dosl_margin_scale_offline', False):
            self._done = True
            return

        if runner.logger is not None:
            runner.logger.info(
                'Starting offline IntraOrth margin-scale calibration over %d batches',
                self.max_batches)

        # Keep the same train/eval mode as the real first epoch.  In
        # particular, ConvNeXt stochastic depth must be active if the runner
        # starts in train mode; otherwise the calibrated statistics are from a
        # different representation.  The model has stateful prototype/axis
        # buffers which are updated from forward_train even under no_grad;
        # snapshot and restore them so calibration is observational only.
        # Restore RNG as well, so the subsequent real training stream matches
        # the reference experiment exactly.
        was_training = model.training
        buffer_snapshot = {
            name: buffer.detach().clone()
            for name, buffer in model.named_buffers()
        }
        cpu_rng_state = torch.get_rng_state()
        cuda_rng_state = (torch.cuda.get_rng_state_all()
                          if torch.cuda.is_available() else None)
        head._offline_margin_scale_values = []
        head._offline_margin_scale_calibrating = True
        try:
            with torch.no_grad():
                for batch_id, data_batch in enumerate(runner.data_loader):
                    runner.model.train_step(data_batch, runner.optimizer)
                    if batch_id + 1 >= self.max_batches:
                        break
        finally:
            with torch.no_grad():
                for name, value in buffer_snapshot.items():
                    target = dict(model.named_buffers()).get(name)
                    if target is not None:
                        target.copy_(value)
            torch.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)
            scale = head.finalize_offline_margin_scale()
            if was_training:
                model.train()

        self._done = True
        if runner.logger is not None:
            runner.logger.info(
                'Offline IntraOrth margin scale frozen: %.7f from %d valid batches',
                float(scale), int(head.intraorth_support_margin_scale_updates.item()))

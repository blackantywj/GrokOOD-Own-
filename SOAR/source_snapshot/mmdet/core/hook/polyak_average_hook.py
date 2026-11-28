"""End-of-warmup Polyak averaging for detector evaluation."""

import torch

from mmcv.parallel import is_module_wrapper
from mmcv.runner.hooks import HOOKS, Hook


@HOOKS.register_module()
class WarmupPolyakAverageHook(Hook):
    """Evaluate the uniform average of trainable weights after warmup.

    The hook does not alter any training update.  It starts its arithmetic
    average at the fixed end of the reference LR warmup, then swaps those
    averaged weights into the model only for the epoch-end evaluation.
    """

    def __init__(self, start_iter=500):
        self.start_iter = int(start_iter)
        self.count = 0
        self._average = {}
        self._original = None

    def before_run(self, runner):
        model = runner.model.module if is_module_wrapper(runner.model) \
            else runner.model
        self._average = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and parameter.dtype.is_floating_point
        }

    def before_train_epoch(self, runner):
        # MMDetection EvalHook evaluates inside after_train_epoch rather than
        # calling runner.val(), so after_val_epoch cannot restore this swap.
        # Restore immediately before the next training epoch; AdamW moments
        # then remain paired with the parameters that produced them.
        if self._original is None:
            return
        model = runner.model.module if is_module_wrapper(runner.model) \
            else runner.model
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                original = self._original.get(name)
                if original is not None:
                    parameter.copy_(original)
        self._original = None
        runner.logger.info(
            'WarmupPolyakAverageHook restored training parameters before '
            'epoch %d (optimizer state unchanged)', runner.epoch + 1)

    def after_train_iter(self, runner):
        if runner.iter < self.start_iter:
            return
        model = runner.model.module if is_module_wrapper(runner.model) \
            else runner.model
        self.count += 1
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                average = self._average.get(name)
                if average is None:
                    continue
                average.add_(parameter.detach() - average, alpha=1.0 / self.count)
        runner.log_buffer.update(
            dict(polyak_avg_count=float(self.count)),
            runner.outputs['num_samples'])

    def after_train_epoch(self, runner):
        if self.count <= 0:
            runner.logger.warning(
                'WarmupPolyakAverageHook collected no post-warmup updates')
            return
        model = runner.model.module if is_module_wrapper(runner.model) \
            else runner.model
        self._original = {}
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                average = self._average.get(name)
                if average is None:
                    continue
                self._original[name] = parameter.detach().clone()
                parameter.copy_(average)
        runner.logger.info(
            'WarmupPolyakAverageHook evaluating uniform average of %d '
            'post-warmup iterations', self.count)

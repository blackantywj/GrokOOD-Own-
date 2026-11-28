"""Iteration evaluation of Polyak or raw weights, retaining one best detector."""
import importlib
import json
import math
import pickle
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
from mmcv.runner import HOOKS, save_checkpoint
from mmdet.core.evaluation.eval_hooks import EvalHook
from mmdet.core.hook.polyak_average_hook import WarmupPolyakAverageHook
from transport_migration.evaluate import evaluate


@HOOKS.register_module()
class TransportPolyakAverageHook(WarmupPolyakAverageHook):
    def after_train_epoch(self, runner):
        # Evaluation owns the temporary swap, including the final evaluation.
        pass

    @contextmanager
    def evaluation_weights(self, runner):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        originals = {}
        try:
            if self.count:
                with torch.no_grad():
                    for name, parameter in model.named_parameters():
                        if name in self._average:
                            originals[name] = parameter.detach().clone()
                            parameter.copy_(self._average[name])
            yield
        finally:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    if name in originals:
                        parameter.copy_(originals[name])


class TransportIterationEvalHook(EvalHook):
    def __init__(self, dataloader, use_polyak=True, **kwargs):
        # The repository training API forcibly sets by_epoch for epoch runners.
        # Override locally: keep one-epoch training and evaluate by iteration.
        kwargs['by_epoch'] = False
        super().__init__(dataloader, **kwargs)
        self.use_polyak = bool(use_polyak)
        self.best_score = float('-inf')
        self.last_evaluated = 0

    def _do_evaluate(self, runner):
        if self._should_evaluate(runner):
            self._evaluate_at(runner, runner.iter + 1)

    def after_train_epoch(self, runner):
        # EpochBasedRunner increments iter before after_train_epoch.
        if runner.iter == runner.max_iters and runner.iter != self.last_evaluated:
            self._evaluate_at(runner, runner.iter)

    def _evaluate_at(self, runner, step):
        from mmdet.apis import single_gpu_test

        work = Path(runner.work_dir)
        output = work / 'evaluations'
        output.mkdir(exist_ok=True)
        averages = [h for h in runner.hooks if isinstance(h, TransportPolyakAverageHook)]
        use_polyak = getattr(self, 'use_polyak', True)
        if use_polyak and len(averages) != 1:
            raise RuntimeError('Periodic evaluation requires one TransportPolyakAverageHook')
        if not use_polyak and any(isinstance(h, WarmupPolyakAverageHook)
                                  for h in runner.hooks):
            raise RuntimeError('Raw-weight evaluation requires removing Polyak hooks')
        average = averages[0] if use_polyak else None
        polyak_count = average.count if average is not None else 0
        weight_type = 'polyak' if use_polyak else 'raw'
        modes = {m: m.training for m in runner.model.modules()}
        runner.logger.info('TRANSPORT_EVAL_START iter=%d images=%d polyak_count=%d weights=%s',
                           step, len(self.dataloader.dataset), polyak_count, weight_type)
        try:
            with (average.evaluation_weights(runner) if average is not None else nullcontext()):
                results = single_gpu_test(runner.model, self.dataloader, show=False)
                dataset = self.dataloader.dataset
                report = evaluate(results, dataset.ann_file,
                                  output / f'iter_{step}.json', selected_groups=['all'])
                metrics = report['groups']['all']
                score = metrics['macro']['AP']
                if not math.isfinite(score):
                    raise RuntimeError(f'Nonfinite all_AP at iteration {step}: {score}')
                improved = score > self.best_score
                record = dict(iter=step, all_AP=score, improved=improved,
                              polyak_count=polyak_count, weight_type=weight_type, metrics=metrics)
                if improved:
                    meta = dict(iter=step, epoch=runner.epoch + 1, all_AP=score,
                                polyak_count=polyak_count, weight_type=weight_type,
                                CLASSES=list(dataset.CLASSES))
                    temporary = work / 'best.pth.tmp'
                    save_checkpoint(runner.model, str(temporary), optimizer=None, meta=meta)
                    temporary.replace(work / 'best.pth')
                    with (work / 'test_predictions.pkl.tmp').open('wb') as stream:
                        pickle.dump(results, stream, protocol=pickle.HIGHEST_PROTOCOL)
                    (work / 'test_predictions.pkl.tmp').replace(work / 'test_predictions.pkl')
                    (work / 'prediction_manifest.json').write_text(json.dumps(dict(
                        annotation=dataset.ann_file, image_ids=dataset.img_ids,
                        classes=list(dataset.CLASSES), iter=step, all_AP=score)))
                    (work / 'best.json').write_text(json.dumps(record, indent=2))
                    (work / 'best_metrics.json').write_text(json.dumps(report, indent=2))
                    self.best_score = score
                with (work / 'evaluation_history.jsonl').open('a') as stream:
                    stream.write(json.dumps(record) + '\n')
                runner.log_buffer.output.update({
                    'all_AP': score,
                    **{name + '_AP': metrics[name]['AP']
                       for name in ('vehicle', 'ship', 'plane')},
                    'best_all_AP': self.best_score})
                runner.log_buffer.ready = True
                runner.logger.info('TRANSPORT_EVAL_END iter=%d all_AP=%.6f best=%.6f improved=%s',
                                   step, score, self.best_score, improved)
                self.last_evaluated = step
        finally:
            for module, training in modes.items():
                module.training = training


def install():
    """Apply only to this entry point; other repository experiments are unaffected."""
    importlib.import_module('mmdet.apis.train').EvalHook = TransportIterationEvalHook

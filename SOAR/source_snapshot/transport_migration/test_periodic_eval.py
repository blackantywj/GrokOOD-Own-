import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

import torch
from mmcv.runner import LogBuffer
from transport_migration.periodic_eval import (TransportIterationEvalHook,
                                               TransportPolyakAverageHook)


class PeriodicTests(unittest.TestCase):
    def test_raw_weights_best_selection_and_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            model = torch.nn.Linear(1, 1, bias=False)
            runner = SimpleNamespace(model=model, logger=Mock(), work_dir=directory,
                                     hooks=[], log_buffer=LogBuffer(), epoch=0)
            dataset = type('Dataset', (), {'__len__': lambda self: 1})()
            dataset.ann_file = 'test.json'
            dataset.img_ids = [1]
            dataset.CLASSES = ('vehicle', 'ship', 'plane')
            hook = TransportIterationEvalHook.__new__(TransportIterationEvalHook)
            hook.dataloader = SimpleNamespace(dataset=dataset)
            hook.use_polyak = False
            hook.best_score = float('-inf')
            hook.last_evaluated = 0
            observed = []
            def predict(model, *args, **kwargs):
                observed.append(model.weight.item())
                model.eval()
                return [[]]
            def report(score):
                row = dict(AP=score)
                return dict(groups=dict(all=dict(macro=row, vehicle=row, ship=row, plane=row)))
            with patch('mmdet.apis.single_gpu_test', side_effect=predict), patch(
                    'transport_migration.periodic_eval.evaluate',
                    side_effect=[report(.2), report(.6), report(.1)]):
                for step, weight in [(1000, 3), (2000, 4), (3000, 5)]:
                    model.weight.data.fill_(weight)
                    hook._evaluate_at(runner, step)
                    self.assertEqual(model.weight.item(), weight)
                    self.assertTrue(model.training)
            self.assertEqual(observed, [3, 4, 5])
            saved = torch.load(Path(directory, 'best.pth'), weights_only=False)
            self.assertEqual(saved['state_dict']['weight'].item(), 4)
            self.assertEqual(saved['meta']['iter'], 2000)
            self.assertEqual(saved['meta']['polyak_count'], 0)
            self.assertEqual(saved['meta']['weight_type'], 'raw')
            with patch('mmdet.apis.single_gpu_test', side_effect=RuntimeError('test failure')):
                with self.assertRaises(RuntimeError):
                    hook._evaluate_at(runner, 4000)
            self.assertEqual(model.weight.item(), 5)
            self.assertTrue(model.training)
            runner.hooks = [TransportPolyakAverageHook(start_iter=0)]
            with self.assertRaisesRegex(RuntimeError, 'removing Polyak hooks'):
                hook._evaluate_at(runner, 4000)

    def test_best_only_and_weight_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            model = torch.nn.Linear(1, 1, bias=False)
            model.weight.data.fill_(3)
            avg = TransportPolyakAverageHook(start_iter=0)
            runner = SimpleNamespace(model=model, logger=Mock(), work_dir=directory,
                                     hooks=[avg], log_buffer=LogBuffer(), epoch=0)
            avg.before_run(runner)
            avg._average['weight'].fill_(2)
            avg.count = 1
            dataset = type('Dataset', (), {'__len__': lambda self: 1})()
            dataset.ann_file = 'test.json'
            dataset.img_ids = [1]
            dataset.CLASSES = ('vehicle', 'ship', 'plane')
            loader = SimpleNamespace(dataset=dataset)
            hook = TransportIterationEvalHook.__new__(TransportIterationEvalHook)
            hook.dataloader = loader
            hook.best_score = float('-inf')
            hook.last_evaluated = 0
            def predict(model, *args, **kwargs):
                self.assertEqual(model.weight.item(), 2)
                model.eval()
                return [[]]
            def report(score):
                row = dict(AP=score)
                return dict(groups=dict(all=dict(macro=row, vehicle=row, ship=row, plane=row)))
            with patch('mmdet.apis.single_gpu_test', side_effect=predict), patch(
                    'transport_migration.periodic_eval.evaluate',
                    side_effect=[report(0), report(.5), report(.2)]):
                for step in (1000, 2000, 3000):
                    hook._evaluate_at(runner, step)
                    self.assertEqual(model.weight.item(), 3)
                    self.assertTrue(model.training)
            files = list(Path(directory).glob('*.pth'))
            self.assertEqual([p.name for p in files], ['best.pth'])
            saved = torch.load(files[0], weights_only=False)
            self.assertEqual(saved['state_dict']['weight'].item(), 2)
            self.assertEqual(saved['meta']['iter'], 2000)
            self.assertNotIn('optimizer', saved)
            self.assertEqual(json.loads(Path(directory, 'best.json').read_text())['iter'], 2000)
            with patch('mmdet.apis.single_gpu_test', side_effect=RuntimeError('test failure')):
                with self.assertRaises(RuntimeError):
                    hook._evaluate_at(runner, 4000)
            self.assertEqual(model.weight.item(), 3)
            self.assertTrue(model.training)

    def test_schedule_and_final_tail(self):
        hook = TransportIterationEvalHook.__new__(TransportIterationEvalHook)
        hook.by_epoch = False
        hook.interval = 1000
        hook.start = None
        hook.last_evaluated = 25000
        hook._evaluate_at = Mock()
        runner = SimpleNamespace(iter=998, max_iters=25545)
        hook._do_evaluate(runner)
        hook._evaluate_at.assert_not_called()
        runner.iter = 999
        hook._do_evaluate(runner)
        hook._evaluate_at.assert_called_once_with(runner, 1000)
        runner.iter = 25545
        hook.after_train_epoch(runner)
        hook._evaluate_at.assert_called_with(runner, 25545)
        hook.last_evaluated = 25545
        hook._evaluate_at.reset_mock()
        hook.after_train_epoch(runner)
        hook._evaluate_at.assert_not_called()


if __name__ == '__main__':
    unittest.main()

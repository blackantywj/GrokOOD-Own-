"""Paired anchor refresh and evaluation for coarse transport detectors."""
import copy
import json
from pathlib import Path
import pickle
import numpy as np
import torch
from mmcv import Config
from mmcv.runner import HOOKS, Hook
from mmdet.datasets.builder import DATASETS
from mmdet.datasets.rs_dataset import TransportCoarseDataset
from paired_prototype_transport_hook import paired_anchor_refresh
from train_with_prototype_drift_probe import preserved_observation
from transport_pairedaxis import annotations, image_inputs, embedding


@HOOKS.register_module()
class TransportPairedAxisHook(Hook):
    def __init__(self, bank_path, config_path, smoke=False):
        self.bank_path, self.config_path, self.smoke = bank_path, config_path, smoke
        self.refresh_count = 0

    def collect(self, runner, phase):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        head = model.roi_head.bbox_head
        cfg = Config.fromfile(self.config_path)
        device = next(model.parameters()).device
        out = {k: [] for k in ('positives', 'negatives', 'groups', 'positive_image_ids', 'negative_image_ids')}
        with preserved_observation(model), torch.autocast('cuda'):
            texts = (head.dual_texts.detach().clone() if bool(head.dual_ready) else
                     model.extract_text_embedding([head.dosl_generic_prompt], device, False))
            for step, (iid, negative_boxes) in enumerate(self.bank.items(), 1):
                anns = self.rows[iid]
                image, boxes, _ = image_inputs(cfg, self.lookup[iid], anns, device)
                valid = torch.tensor([a['domain_id'] >= 0 for a in anns], device=device)
                feats = model.extract_feat(image)
                pos = embedding(model, feats, boxes[valid], True, texts).numpy()
                neg = embedding(model, feats, negative_boxes.to(device), True, texts).numpy()
                out['positives'].append(pos); out['negatives'].append(neg)
                out['groups'].extend(a['domain_id'] for a in anns if a['domain_id'] >= 0)
                out['positive_image_ids'].extend([iid] * len(pos))
                out['negative_image_ids'].extend([iid] * len(neg))
                if step % 32 == 0 or step == len(self.bank):
                    runner.logger.info('TRANSPORT_OBSERVE %s %d/%d', phase, step, len(self.bank))
        out = {k: np.concatenate(v) if k in ('positives', 'negatives') else np.array(v)
               for k, v in out.items()}
        np.savez_compressed(Path(runner.work_dir) / (phase + '_prototype_features.npz'), **out)
        return out

    def before_run(self, runner):
        self.bank = torch.load(self.bank_path, map_location='cpu', weights_only=True)
        if self.smoke:
            self.bank = dict(list(self.bank.items())[:8])
        if not self.bank:
            raise ValueError('No paired observation boxes')
        cfg = Config.fromfile(self.config_path)
        images, self.rows = annotations(cfg)
        self.lookup = {i['id']: i for i in images}
        self.initial = self.collect(runner, 'initial')

    def after_train_iter(self, runner):
        if runner.iter + 1 != (9 if self.smoke else 500):
            return
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        head = model.roi_head.bbox_head
        names = ('frozen_visual_pos_proto', 'frozen_visual_neg_proto', 'frozen_visual_task_axis')
        before = {n: b.detach().clone() for n, b in head.named_buffers() if n not in names}
        anchors = np.stack([getattr(head, n).detach().float().cpu().numpy() for n in names])
        current = self.collect(runner, 'warmup_end')
        moved, stats = paired_anchor_refresh(self.initial, current, anchors)
        with torch.no_grad():
            for n, row in zip(names, moved):
                buf = getattr(head, n)
                buf.copy_(torch.as_tensor(row, device=buf.device, dtype=buf.dtype))
        assert all(torch.equal(before[n], b) for n, b in head.named_buffers() if n not in names)
        assert stats['anchor_gram_error'] < 1e-6 and stats['orthogonality_error'] < 1e-6
        self.refresh_count += 1
        stats.update(refresh_after_iteration=runner.iter + 1, images=len(self.bank),
                     no_scale_reset=True, factual_partition_unchanged=True, smoke=self.smoke)
        (Path(runner.work_dir) / 'paired_transport_refresh.json').write_text(json.dumps(stats, indent=2))
        runner.logger.info('TRANSPORT_REFRESH %s', stats)
        self.initial = None
        self.bank.clear(); self.rows.clear(); self.lookup.clear()

    def after_run(self, runner):
        if self.refresh_count != 1:
            raise RuntimeError('Expected exactly one paired transport')


class TransportSmokeComplete(Exception):
    pass


@HOOKS.register_module()
class TransportSmokeHook(Hook):
    def after_train_iter(self, runner):
        for name, value in runner.outputs['log_vars'].items():
            if not np.isfinite(value):
                raise RuntimeError('Nonfinite smoke output: ' + name)
        if runner.iter == 9:
            hook = next(h for h in runner.hooks if isinstance(h, TransportPairedAxisHook))
            assert hook.refresh_count == 1
            (Path(runner.work_dir) / 'smoke_passed.json').write_text(json.dumps(
                dict(iterations=10, paired_refresh=True, finite_losses=True,
                     final_losses=runner.outputs['log_vars']), indent=2))
            raise TransportSmokeComplete()


def evaluate_transport(dataset, results, logger=None):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    from mmcv.utils import print_log
    rows = dataset._det2json([r[:len(dataset.cat_ids)] for r in results])
    gt = COCO()
    gt.dataset = copy.deepcopy(dataset.coco.dataset)
    gt.createIndex()
    if rows:
        dt = gt.loadRes(rows)
    else:
        dt = COCO(); dt.dataset = dict(images=gt.dataset['images'], categories=gt.dataset['categories'], annotations=[])
        dt.createIndex()
    class GroupEval(COCOeval):
        def _prepare(self):
            super()._prepare()
            if self.group is not None:
                for anns in self._gts.values():
                    for a in anns:
                        if a.get('fine_status') != self.group:
                            a['ignore'] = 1
    metrics = {}
    for group in (None, 'seen', 'unseen', 'partial'):
        evaluator = GroupEval(gt, dt, 'bbox')
        evaluator.group = group
        evaluator.params.catIds = dataset.cat_ids
        evaluator.params.imgIds = dataset.img_ids
        evaluator.params.maxDets = [100, 300, 1500]
        evaluator.evaluate(); evaluator.accumulate()
        p = evaluator.eval['precision'][:, :, :, 0, -1]
        r = evaluator.eval['recall'][:, :, 0, -1]
        name = 'all' if group is None else group
        avg = lambda a: float(a[a >= 0].mean()) if (a >= 0).any() else float('nan')
        metrics.update({name + '_AP': avg(p), name + '_AP50': avg(p[0]),
                        name + '_AR1500': avg(r), name + '_R50': avg(r[0])})
        # COCOeval mutates ignore fields in GT. Clear them before the next group.
        for ann in gt.dataset['annotations']:
            ann.pop('ignore', None)
        print_log(name + ': ' + json.dumps({k: v for k, v in metrics.items() if k.startswith(name + '_')}), logger)
    return metrics


# Register the evaluation behavior only when this migration module is imported.
def _evaluate(self, results, metric='bbox', logger=None, **kwargs):
    if metric not in ('bbox', ['bbox']):
        raise ValueError('Transport evaluation supports bbox only')
    directory = Path(self.result_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'predictions.pkl').open('xb') as stream:
        pickle.dump(dict(image_ids=self.img_ids, results=results), stream, protocol=4)
    metrics = evaluate_transport(self, results, logger)
    (directory / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    return metrics


TransportCoarseDataset.evaluate = _evaluate

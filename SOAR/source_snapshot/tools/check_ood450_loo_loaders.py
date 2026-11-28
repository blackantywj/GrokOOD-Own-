"""Instantiate real TRAIN loaders on CPU; do not iterate or load a model."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys

from mmcv import Config
from mmdet.datasets import build_dataset, build_dataloader
from diagnose_prototype_predictions import sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output-prefix', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output_prefix.with_suffix('.json').exists()
    plan = json.loads(args.plan.read_text())
    rows = []
    for task in plan['runs']:
        if task['arm'] != 'D':
            continue
        cfg = Config.fromfile(task['config'])
        dataset = build_dataset(cfg.data.train)
        loader = build_dataloader(dataset, samples_per_gpu=cfg.data.samples_per_gpu,
            workers_per_gpu=cfg.data.workers_per_gpu, num_gpus=1, dist=False,
            shuffle=True, seed=3407, persistent_workers=False)
        assert len(loader) == task['expected_iterations']
        rows.append(dict(fold=task['fold'], images=len(dataset), sampler_length=len(loader.sampler),
                         iterations=len(loader), polyak_iterates=len(loader)-500,
                         annotation=cfg.data.train.ann_file,
                         annotation_sha256=sha256(cfg.data.train.ann_file),
                         image_prefix=cfg.data.train.img_prefix,
                         config=task['config'], config_sha256=sha256(task['config'])))
    result = dict(date=datetime.now().astimezone().isoformat(), command=' '.join(sys.argv),
                  interpreter=sys.executable, real_loader_instantiation=True,
                  model_constructed=False, loader_iterated=False, cuda_initialized=False,
                  split='TRAIN-only whole-image LOO', folds=rows)
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    args.output_prefix.with_suffix('.json').write_text(json.dumps(result, indent=2))
    lines = ['# Actual LOO TRAIN loader lengths', '', 'Date: '+result['date'],
             'Command: '+result['command'], 'Interpreter: '+sys.executable, '',
             'Real dataset/GroupSampler/DataLoader constructed; no iteration, model or GPU fitting.', '',
             '| Fold | TRAIN images | Padded sampler | Iterations | Polyak iterates |',
             '|---|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f'| {row["fold"]} | {row["images"]} | {row["sampler_length"]} | '
                     f'{row["iterations"]} | {row["polyak_iterates"]} |')
    for row in rows:
        lines += ['', row['fold']+' annotation: '+row['annotation'], 'Images: '+row['image_prefix']]
    args.output_prefix.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

"""Run a SOAR checkpoint on the shared matched benchmark."""
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--root', type=Path, default=Path('/storage/disk1/ywj/SLIP-RS'))
    p.add_argument('--annotation', type=Path)
    p.add_argument('--images-root', type=Path)
    p.add_argument('--prediction-name', default='predictions_union.pkl')
    p.add_argument('--model-name', default='SOAR')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--cpu-threads', type=int, default=8)
    p.add_argument('--cuda-memory-fraction', type=float, default=None)
    args = p.parse_args()
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if args.device == 'cuda' and args.cuda_memory_fraction is not None:
        import torch
        if not 0 < args.cuda_memory_fraction <= 1:
            p.error('--cuda-memory-fraction must be in (0, 1]')
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, device=0)
    root = args.root
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'source_snapshot'))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'source_snapshot' / 'tools'))

    from mmcv import Config
    from mmcv.runner import load_checkpoint, set_random_seed, wrap_fp16_model
    from mmdet.apis import single_gpu_test
    from mmdet.datasets import build_dataloader, build_dataset
    from mmdet.models import build_detector
    from mmdet.utils import build_dp, setup_multi_processes
    from transport_migration.compat import install
    install()
    import transport_migration.model  # registers TransportSLIP and dataset

    union_path = args.annotation or root / 'remote_hbb_benchmark/assets/ort_fulltrain_matched/seen_unseen_matched_union.json'
    images_root = args.images_root or root.parent / 'data/transport_open_set/transport_open_set/test/images'
    union = json.loads(union_path.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cfg = Config.fromfile(str(args.config))
    cfg.data.test.ann_file = str(union_path)
    cfg.data.test.img_prefix = str(images_root) + '/'
    cfg.data.test.test_mode = True
    cfg.custom_hooks = []
    cfg.work_dir = str(args.output_dir)
    cfg.dump(str(args.output_dir / 'inference_config.py'))
    setup_multi_processes(cfg)
    if args.device == 'cpu':
        import torch
        torch.set_num_threads(args.cpu_threads)
    set_random_seed(3407, deterministic=True)
    dataset = build_dataset(cfg.data.test)
    expected_ids = [im['id'] for im in union['images']]
    assert dataset.img_ids == expected_ids
    assert len(dataset) == len(expected_ids)
    loader = build_dataloader(dataset, samples_per_gpu=1,
                              workers_per_gpu=2, dist=False, shuffle=False)
    model = build_detector(cfg.model)
    load_checkpoint(model, str(args.checkpoint), map_location='cpu')
    if args.device == 'cuda':
        wrap_fp16_model(model)
    else:
        model.float()
    model = build_dp(model, args.device,
                     device_ids=[0] if args.device == 'cuda' else []).eval()
    limit = 1 if args.smoke else len(dataset)
    started = time.time()
    results = []
    with __import__('torch').no_grad():
        for idx, data in enumerate(loader):
            if idx >= limit:
                break
            results.extend(model(return_loss=False, rescale=True, **data))
            if (idx + 1) % (10 if args.device == 'cpu' else 100) == 0 or idx + 1 == limit:
                rate = len(results) / max(time.time() - started, 1e-6)
                print(f'INFER {len(results)}/{limit} rate={rate:.2f}/s', flush=True)
                progress_path = args.output_dir / 'progress.json'
                temporary = progress_path.with_suffix('.tmp')
                temporary.write_text(json.dumps(dict(processed=len(results), total=limit,
                    elapsed_seconds=time.time() - started, images_per_second=rate)))
                temporary.replace(progress_path)
    assert len(results) == limit
    for row in results:
        assert len(row) == 3
        for boxes in row:
            assert boxes.ndim == 2 and boxes.shape[1] == 5
            assert np.isfinite(boxes).all()
            assert ((boxes[:, 4] >= 0) & (boxes[:, 4] <= 1)).all()
            assert (boxes[:, 2:4] >= boxes[:, :2]).all()
    if args.smoke:
        print('SMOKE_OUTPUT', [x.shape for x in results[0]], flush=True)
        return
    with (args.output_dir / args.prediction_name).open('wb') as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
    metadata = dict(
        model=args.model_name,
        checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=sha256(args.checkpoint),
        config=str(args.config.resolve()),
        annotation=str(union_path.resolve()),
        annotation_sha256=sha256(union_path),
        images=len(results), image_ids=expected_ids, image_size=[1024, 1024],
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        device=args.device, precision='float32' if args.device == 'cpu' else 'float16',
        score_thr=cfg.model.test_cfg.rcnn.score_thr,
        nms_iou=cfg.model.test_cfg.rcnn.nms.iou_threshold,
        max_per_img=cfg.model.test_cfg.rcnn.max_per_img,
        prediction_counts={c: int(sum(len(row[i]) for row in results))
                           for i, c in enumerate(('vehicle', 'ship', 'plane'))},
        source_snapshot=str(Path(__file__).resolve().parents[1] / 'source_snapshot'),
        cuda_memory_fraction=args.cuda_memory_fraction,
        runtime_seconds=time.time() - started)
    (args.output_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(f'WROTE {args.output_dir / args.prediction_name} ({len(results)} images)', flush=True)


if __name__ == '__main__':
    main()

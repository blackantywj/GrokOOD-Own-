#!/usr/bin/env python3
"""Run one TransportSLIP checkpoint and evaluate its seen/unseen groups."""

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from mmcv import Config
from mmcv.runner import load_checkpoint, set_random_seed, wrap_fp16_model
from mmdet.datasets import build_dataloader, build_dataset
from mmdet.models import build_detector
from mmdet.utils import build_dp, setup_multi_processes
from transport_migration.compat import install
from transport_migration.evaluate import evaluate


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--groups", nargs="+", default=None,
                        choices=["all", "seen", "unseen", "coarse_only", "intermediate"])
    return parser.parse_args()


def main():
    args = parse_args()
    install()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    cfg = Config.fromfile(str(args.config))
    custom_imports = cfg.get("custom_imports")
    if custom_imports:
        from mmcv.utils import import_modules_from_strings
        import_modules_from_strings(**custom_imports)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.data.test.ann_file = str(args.annotation)
    cfg.data.test.test_mode = True
    cfg.work_dir = str(args.output_dir)
    setup_multi_processes(cfg)
    set_random_seed(args.seed, deterministic=True)

    dataset = build_dataset(cfg.data.test)
    annotation = json.loads(args.annotation.read_text(encoding="utf-8"))
    expected_ids = [image["id"] for image in annotation["images"]]
    if dataset.img_ids != expected_ids:
        raise AssertionError("Dataset image order differs from annotation JSON")
    loader = build_dataloader(
        dataset, samples_per_gpu=1, workers_per_gpu=4, dist=False, shuffle=False
    )

    model = build_detector(cfg.model)
    model.init_weights()
    checkpoint = load_checkpoint(model, str(args.checkpoint), map_location="cpu")
    if "CLASSES" in checkpoint.get("meta", {}):
        model.CLASSES = checkpoint["meta"]["CLASSES"]
    else:
        model.CLASSES = dataset.CLASSES
    if cfg.get("fp16") is not None:
        wrap_fp16_model(model)
    model = build_dp(model, "cuda", device_ids=[0]).eval()

    predictions = []
    started = time.time()
    with torch.no_grad():
        for index, batch in enumerate(loader, 1):
            predictions.extend(model(return_loss=False, rescale=True, **batch))
            if index % 250 == 0 or index == len(dataset):
                print(
                    f"INFERENCE {index}/{len(dataset)} "
                    f"elapsed={time.time() - started:.1f}s",
                    flush=True,
                )

    prediction_path = args.output_dir / "predictions.pkl"
    with prediction_path.open("wb") as stream:
        pickle.dump(predictions, stream, protocol=4)
    metrics_path = args.output_dir / "metrics.json"
    report = evaluate(predictions, str(args.annotation), str(metrics_path),
                      selected_groups=args.groups)
    manifest = {
        "config": str(args.config),
        "checkpoint": str(args.checkpoint),
        "annotation": str(args.annotation),
        "images": len(dataset),
        "image_ids": dataset.img_ids,
        "seed": args.seed,
        "prediction_file": str(prediction_path),
        "metrics_file": str(metrics_path),
        "groups": args.groups,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps({"images": len(dataset), "metrics": report["groups"]}, indent=2))


if __name__ == "__main__":
    main()

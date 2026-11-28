"""Run TransportSLIP inference on an arbitrary annotation subset."""
import argparse
import mmcv
import torch
from mmcv import Config
from mmcv.runner import load_checkpoint, wrap_fp16_model

from transport_migration.compat import install


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=str)
    ap.add_argument("checkpoint", type=str)
    ap.add_argument("annotation", type=str)
    ap.add_argument("output", type=str)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    install()
    cfg = Config.fromfile(args.config)
    cfg.data.test.ann_file = args.annotation
    cfg.data.test.test_mode = True
    cfg.device = args.device.split(":")[0]
    cfg.gpu_ids = [int(args.device.split(":")[-1])] if ":" in args.device else [0]
    cfg.model.train_cfg = cfg.model.train_cfg
    from mmdet.datasets import build_dataloader, build_dataset
    from mmdet.models import build_detector
    from mmdet.apis import single_gpu_test
    from mmdet.utils import build_dp, setup_multi_processes
    setup_multi_processes(cfg)
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=2,
                               dist=False, shuffle=False)
    model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
    if cfg.get("fp16"):
        wrap_fp16_model(model)
    checkpoint = load_checkpoint(model, args.checkpoint, map_location="cpu")
    model.CLASSES = checkpoint.get("meta", {}).get("CLASSES", dataset.CLASSES)
    model = build_dp(model, cfg.device, device_ids=cfg.gpu_ids)
    outputs = single_gpu_test(model, loader, show=False)
    mmcv.dump(outputs, args.output)
    print(f"wrote {args.output} ({len(outputs)} images)", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Launch the dual-space fine/major hierarchical RoI contrastive experiment."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

from mmcv import Config

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
WORK = REPO / "work_dirs/transport_roi_contrastive_20261020"
SOURCE = REPO / "work_dirs/transport_baseline_polyak_eval1000_gpu5_test5_20261019/baseline.py"
PYTHON = Path("/storage/disk1/ywj/SLIP-RS/.venv-transport-py310/bin/python")
NAME = "hierarchy_dualspace_v2"
GPU = 6
SEED = 3407


def main():
    out = WORK / NAME
    out.mkdir(parents=True, exist_ok=True)
    config = WORK / f"{NAME}.py"
    cfg = Config.fromfile(str(SOURCE))
    cfg.model.type = "ContrastiveTransportSLIP"
    cfg.model.roi_contrastive_mode = "hierarchy_dualspace"
    cfg.model.roi_contrastive_weight = 0.02
    cfg.model.roi_contrastive_temperature = 0.1
    imports = list(cfg.custom_imports.imports)
    if "transport_migration.roi_contrastive" not in imports:
        imports.append("transport_migration.roi_contrastive")
    cfg.custom_imports.imports = imports
    cfg.custom_hooks = list(cfg.custom_hooks) + [
        dict(type="RoIContrastiveStepHook", priority="VERY_HIGH")
    ]
    cfg.work_dir = str(out)
    cfg.dump(str(config))
    train = json.loads(Path(cfg.data.train.ann_file).read_text())
    assert len(train["images"]) == 102176
    assert cfg.data.samples_per_gpu == 4 and cfg.runner.max_epochs == 1
    assert cfg.optimizer.lr == 1e-5 and cfg.load_from.endswith("/SLIP_RS_L.pth")
    command = [str(PYTHON), "-u", "transport_migration/run_train.py", str(config),
               "--seed", str(SEED), "--deterministic", "--gpu-id", "0"]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(GPU), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=".:tools",
               TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    with (out / "train.log").open("ab", buffering=0) as stream:
        proc = subprocess.Popen(command, cwd=REPO, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True)
    metadata = {
        "name": NAME, "gpu": GPU, "pid": proc.pid, "seed": SEED,
        "config": str(config),
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "log": str(out / "train.log"), "work_dir": str(out), "status": "running",
        "train_images": len(train["images"]), "batch_size": cfg.data.samples_per_gpu,
        "epochs": cfg.runner.max_epochs, "optimizer_lr": cfg.optimizer.lr,
        "contrastive_mode": cfg.model.roi_contrastive_mode, "contrastive_weight": cfg.model.roi_contrastive_weight,
        "contrastive_temperature": cfg.model.roi_contrastive_temperature,
        "alpha_initial": 0.2, "alpha_bounds": [0.1, 0.5],
        "alpha_regularizer_weight": 1.0,
        "projection_heads": "fine_and_major",
        "loss_normalization": "per_loss_ema_valid_pairs_only",
    }
    (out / "launch.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()

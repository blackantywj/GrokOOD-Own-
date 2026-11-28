#!/usr/bin/env python3
"""Launch the InterSep major-prototype ablation with half-strength class balancing."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from mmcv import Config

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
SOURCE = REPO / "work_dirs/transport_baseline_polyak_eval1000_gpu5_test5_20261019/baseline.py"
WORK = REPO / "work_dirs/transport_intersep_20261021/major_prototype_lambda05"
CONFIG = WORK / "major_prototype_lambda05.py"
PYTHON = Path("/storage/disk1/ywj/SLIP-RS/.venv-transport-py310/bin/python")
GPU = 6
SEED = 3407


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    cfg = Config.fromfile(str(SOURCE))
    cfg.model.type = "ContrastiveTransportSLIP"
    cfg.model.roi_contrastive_mode = "intersep_major_prototype"
    cfg.model.roi_contrastive_weight = 0.02
    cfg.model.roi_contrastive_temperature = 0.1
    cfg.model.roi_contrastive_balance_power = 0.5
    imports = list(cfg.custom_imports.imports)
    if "transport_migration.roi_contrastive" not in imports:
        imports.append("transport_migration.roi_contrastive")
    cfg.custom_imports.imports = imports
    cfg.custom_hooks = list(cfg.custom_hooks) + [
        dict(type="RoIContrastiveStepHook", priority="VERY_HIGH")
    ]
    cfg.work_dir = str(WORK)
    cfg.dump(str(CONFIG))

    train = json.loads(Path(cfg.data.train.ann_file).read_text())
    assert len(train["images"]) == 102176
    assert cfg.data.samples_per_gpu == 4 and cfg.runner.max_epochs == 1
    assert cfg.optimizer.lr == 1e-5 and cfg.load_from.endswith("/SLIP_RS_L.pth")
    assert cfg.model.get("use_dosl", False) is False

    command = [str(PYTHON), "-u", "transport_migration/run_train.py", str(CONFIG),
               "--seed", str(SEED), "--deterministic", "--gpu-id", "0"]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(GPU), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONPATH=".:tools", TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    log_path = WORK / "train.log"
    with log_path.open("ab", buffering=0) as stream:
        proc = subprocess.Popen(command, cwd=REPO, env=env, stdout=stream,
                                stderr=subprocess.STDOUT, start_new_session=True)
    metadata = {
        "name": "intersep_major_prototype_lambda05", "gpu": GPU, "pid": proc.pid,
        "seed": SEED, "source_config": str(SOURCE),
        "source_config_sha256": sha(SOURCE), "config": str(CONFIG),
        "config_sha256": sha(CONFIG), "log": str(log_path),
        "work_dir": str(WORK), "status": "running",
        "train_images": len(train["images"]), "batch_size_per_gpu": cfg.data.samples_per_gpu,
        "epochs": cfg.runner.max_epochs, "optimizer_lr": cfg.optimizer.lr,
        "initial_checkpoint": cfg.load_from, "contrastive_mode": cfg.model.roi_contrastive_mode,
        "contrastive_weight": cfg.model.roi_contrastive_weight,
        "contrastive_temperature": cfg.model.roi_contrastive_temperature,
        "balance_power": cfg.model.roi_contrastive_balance_power,
        "prototype_momentum": 0.99, "prototype_labels": ["vehicle", "ship", "plane"],
        "fine_labels_used_by_auxiliary_loss": False,
        "notes": "Same InterSep-style EMA major prototypes as the GPU 4 run; class-count denominator correction uses power lambda=0.5.",
    }
    (WORK / "launch.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2), flush=True)


if __name__ == "__main__":
    main()

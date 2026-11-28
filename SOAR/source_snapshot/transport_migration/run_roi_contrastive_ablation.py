#!/usr/bin/env python3
"""Launch the three matched RoI contrastive ablations on GPUs 4, 5, and 6."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from mmcv import Config

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
WORK = REPO / "work_dirs/transport_roi_contrastive_20261020"
PYTHON = Path("/storage/disk1/ywj/SLIP-RS/.venv-transport-py310/bin/python")
SEED = 3407


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if not PYTHON.is_file():
        raise FileNotFoundError(PYTHON)
    rows = []
    for name, gpu in zip(("instance", "hierarchy", "combined"), (4, 5, 6)):
        config = WORK / f"{name}.py"
        cfg = Config.fromfile(str(config))
        train = json.loads(Path(cfg.data.train.ann_file).read_text())
        assert len(train["images"]) == 102176
        assert cfg.data.samples_per_gpu == 4
        assert cfg.runner.max_epochs == 1
        assert cfg.optimizer.lr == 1e-5
        assert cfg.load_from.endswith("/SLIP_RS_L.pth")
        assert cfg.model.roi_contrastive_mode == {
            "instance": "instance", "hierarchy": "hierarchy",
            "combined": "instance_hierarchy"}[name]
        out = WORK / name
        out.mkdir(parents=True, exist_ok=True)
        log = out / "train.log"
        command = [str(PYTHON), "-u", "transport_migration/run_train.py",
                   str(config), "--seed", str(SEED), "--deterministic",
                   "--gpu-id", "0"]
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   PYTHONPATH=".:tools",
                   TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
        with log.open("ab", buffering=0) as stream:
            proc = subprocess.Popen(command, cwd=REPO, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        row = dict(name=name, gpu=gpu, pid=proc.pid, command=command,
                   config=str(config), config_sha256=sha(config), log=str(log),
                   work_dir=str(cfg.work_dir), status="running",
                   seed=SEED, train_images=len(train["images"]),
                   batch_size=cfg.data.samples_per_gpu, epochs=cfg.runner.max_epochs,
                   optimizer_lr=cfg.optimizer.lr,
                   contrastive_mode=cfg.model.roi_contrastive_mode,
                   contrastive_weight=cfg.model.roi_contrastive_weight,
                   contrastive_temperature=cfg.model.roi_contrastive_temperature)
        (out / "launch.json").write_text(json.dumps(row, indent=2))
        rows.append(row)
        print(json.dumps(row), flush=True)
    (WORK / "launches.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

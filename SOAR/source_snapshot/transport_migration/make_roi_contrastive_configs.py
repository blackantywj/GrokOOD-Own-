#!/usr/bin/env python3
"""Create matched ROI-contrastive configs from the completed baseline config."""

from pathlib import Path

from mmcv import Config


ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
SOURCE = REPO / "work_dirs/transport_baseline_polyak_eval1000_gpu5_test5_20261019/baseline.py"
WORK = REPO / "work_dirs/transport_roi_contrastive_20261020"


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    modes = {
        "instance": "instance",
        "hierarchy": "hierarchy",
        "combined": "instance_hierarchy",
    }
    for name, mode in modes.items():
        cfg = Config.fromfile(str(SOURCE))
        cfg.model.type = "ContrastiveTransportSLIP"
        cfg.model.roi_contrastive_mode = mode
        cfg.model.roi_contrastive_weight = 0.02
        cfg.model.roi_contrastive_temperature = 0.1
        imports = list(cfg.custom_imports.imports)
        if "transport_migration.roi_contrastive" not in imports:
            imports.append("transport_migration.roi_contrastive")
        cfg.custom_imports.imports = imports
        cfg.custom_hooks = list(cfg.custom_hooks) + [
            dict(type="RoIContrastiveStepHook", priority="VERY_HIGH")
        ]
        cfg.work_dir = str(WORK / name)
        cfg.dump(str(WORK / (name + ".py")))
    print("Wrote matched configs under", WORK)


if __name__ == "__main__":
    main()

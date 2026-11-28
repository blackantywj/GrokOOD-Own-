#!/usr/bin/env python3
"""Evaluate completed RoI ablations on the fixed balanced test set."""
import json
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
WORK = REPO / "work_dirs/transport_roi_contrastive_20261020"
BASELINE = REPO / "work_dirs/transport_balanced_level2_test_20261020/baseline/metrics_core.json"
ANNOTATION = ROOT / "assets/test_balanced_seen_unseen_50_50_level2_seed3407.json"
PYTHON = Path("/storage/disk1/ywj/SLIP-RS/.venv-transport-py310/bin/python")
NAMES = ("hierarchy", "hierarchy_dualspace_v2")


def process_alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def wait_until_done(name):
    run = WORK / name
    pid = int(json.loads((run / "launch.json").read_text())["pid"])
    while True:
        if (run / "failed.json").exists():
            raise RuntimeError(f"{name} training failed: {(run / 'failed.json').read_text()}")
        if (run / "completed.json").exists():
            return
        if not process_alive(pid):
            raise RuntimeError(f"{name} training exited without completed.json; inspect {run / 'train.log'}")
        time.sleep(60)


def wait_for_pid_exit(name):
    launch = json.loads((WORK / name / "launch.json").read_text())
    pid = int(launch["pid"])
    while process_alive(pid):
        time.sleep(5)


def evaluate_variant(name):
    run = WORK / name
    checkpoint = run / "best.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    command = [
        str(PYTHON), "-u", str(ROOT / "eval_balanced_models.py"),
        "--config", str(WORK / f"{name}.py"), "--checkpoint", str(checkpoint),
        "--annotation", str(ANNOTATION), "--output-dir", str(run / "balanced_test"),
        "--seed", "3407", "--groups", "all", "seen", "unseen",
    ]
    launch = json.loads((run / "launch.json").read_text())
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(launch["gpu"]), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=".:tools",
               TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    log = run / "balanced_test.log"
    with log.open("w", buffering=1) as stream:
        subprocess.run(command, cwd=REPO, env=env, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)
    print(f"EVALUATED {name}: {run / 'balanced_test/metrics.json'}", flush=True)


def make_report():
    baseline = json.loads(BASELINE.read_text())["groups"]
    report = {
        "test_annotation": str(ANNOTATION),
        "images": len(json.loads(ANNOTATION.read_text())["images"]),
        "baseline_metrics": str(BASELINE),
        "variants": {},
    }
    for name in NAMES:
        metrics_path = WORK / name / "balanced_test/metrics.json"
        current = json.loads(metrics_path.read_text())["groups"]
        rows = {}
        for group in ("all", "seen", "unseen"):
            rows[group] = {}
            for category in ("vehicle", "ship", "plane", "macro"):
                base_ap = baseline[group][category]["AP"]
                ap = current[group][category]["AP"]
                rows[group][category] = {
                    "baseline_AP": base_ap,
                    "variant_AP": ap,
                    "delta_AP": ap - base_ap,
                    "delta_AP_percentage_points": (ap - base_ap) * 100,
                }
        report["variants"][name] = {"metrics": str(metrics_path), "comparison": rows}
    output = WORK / "baseline_comparison.json"
    output.write_text(json.dumps(report, indent=2))
    lines = [",".join(["group", "category", "baseline_AP"] +
                      [f"{name}_AP" for name in NAMES] +
                      [f"{name}_delta_pp" for name in NAMES])]
    parsed = {name: report["variants"][name]["comparison"] for name in NAMES}
    for group in ("all", "seen", "unseen"):
        for category in ("macro", "vehicle", "ship", "plane"):
            vals = [parsed[name][group][category] for name in NAMES]
            base = vals[0]["baseline_AP"]
            lines.append(",".join([group, category, f"{base:.6f}"] +
                [f"{v['variant_AP']:.6f}" for v in vals] +
                [f"{v['delta_AP_percentage_points']:+.3f}" for v in vals]))
    csv = WORK / "baseline_comparison.csv"
    csv.write_text("\n".join(lines) + "\n")
    markdown = ["# Hierarchical RoI contrastive comparison", "",
                "AP is reported in percentage points on the fixed 6,064-image test set.", "",
                "| Method | All AP | Seen AP | Unseen AP | Unseen change vs baseline |",
                "| --- | ---: | ---: | ---: | ---: |"]
    base = [baseline[g]["macro"]["AP"] * 100 for g in ("all", "seen", "unseen")]
    markdown.append("| baseline | " + " | ".join(f"{v:.2f}" for v in base) + " | — |")
    for name in NAMES:
        values = [parsed[name][g]["macro"]["variant_AP"] * 100 for g in ("all", "seen", "unseen")]
        label = {"hierarchy": "original cross-fine hierarchy",
                 "hierarchy_learnable_v2": "strong/weak positives with learnable alpha",
                 "hierarchy_dualspace_v2": "dual-space fine/major with learnable alpha"}[name]
        markdown.append(f"| {label} | " + " | ".join(f"{v:.2f}" for v in values) + f" | {values[2] - base[2]:+.2f} |")
    markdown += ["", "Single-seed exploratory comparison; checkpoints selected using the same test5 subset as baseline. This subset overlaps the final test set, so this is not an independent held-out estimate."]
    (WORK / "baseline_comparison.md").write_text("\n".join(markdown) + "\n")
    print(f"REPORT {output}\nCSV {csv}", flush=True)


def main():
    lock = (WORK / "monitor.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not BASELINE.is_file():
        raise FileNotFoundError(BASELINE)
    provenance = json.loads((BASELINE.parent / "manifest.json").read_text())
    assert hashlib.sha256(ANNOTATION.read_bytes()).hexdigest() == provenance["annotation_sha256"]
    def worker(name):
        wait_until_done(name)
        wait_for_pid_exit(name)
        evaluate_variant(name)
    errors = {}
    with ThreadPoolExecutor(max_workers=len(NAMES)) as pool:
        pending = {name: pool.submit(worker, name) for name in NAMES}
        for name, future in pending.items():
            try:
                future.result()
            except Exception as error:
                errors[name] = str(error)
                print(f"FAILED {name}: {error}", flush=True)
                (WORK / "monitor_failures.json").write_text(json.dumps(errors, indent=2))
    if errors:
        raise RuntimeError(errors)
    make_report()
    (WORK / "comparison_completed.json").write_text(json.dumps({"status": "completed", "time": time.time()}))


if __name__ == "__main__":
    main()

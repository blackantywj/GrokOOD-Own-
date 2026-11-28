"""Durable sequential training with a fixed protocol and per-run provenance."""
import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from mmcv import Config

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = (
    'mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py',
    'mmdet/models/SLIP_RS/slip_rs_dmg_task_head.py',
    'mmdet/models/SLIP_RS/slip_rs_dmg_sampled_task_head.py',
    'mmdet/models/SLIP_RS/slip_rs_roi_head.py',
    'mmdet/models/SLIP_RS/slip_rs.py',
    'mmdet/models/SLIP_RS/clip_text_encoder.py',
    'mmdet/models/backbones/convnext.py',
    'mmdet/datasets/rs_dataset.py', 'mmdet/apis/train.py', 'tools/train.py',
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-pid', type=int)
    parser.add_argument('--baseline-dir', required=True)
    parser.add_argument('--log', required=True)
    parser.add_argument('configs', nargs='+')
    args = parser.parse_args()
    log_path = Path(args.log).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.FileHandler(log_path), logging.StreamHandler()])
    expected = {p: sha(ROOT / p) for p in SOURCE_FILES}
    if args.wait_pid:
        logging.info('Waiting for owned baseline process PID %s', args.wait_pid)
        proc = Path(f'/proc/{args.wait_pid}/stat')
        initial = proc.read_text().split()[21] if proc.exists() else None
        while proc.exists():
            fields = proc.read_text().split()
            if fields[2] == 'Z' or fields[21] != initial:
                break
            time.sleep(10)
    vals = []
    for path in Path(args.baseline_dir).glob('*.log.json'):
        for line in path.read_text().splitlines():
            item = json.loads(line)
            if item.get('mode') == 'val' and 'bbox_mAP' in item:
                vals.append(item)
    if not vals:
        raise RuntimeError('Baseline has no completed evaluation; refusing candidate launch')
    logging.info('Current baseline result: %s', json.dumps(vals[-1]))
    env = os.environ.copy()
    env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', CUDA_VISIBLE_DEVICES='0', PYTHONPATH=str(ROOT))
    for config in args.configs:
        changed = [p for p in SOURCE_FILES if sha(ROOT / p) != expected[p]]
        if changed:
            raise RuntimeError(f'Code changed since queue creation: {changed}')
        cfg_path = Path(config).resolve()
        cfg = Config.fromfile(str(cfg_path), import_custom_modules=False)
        if cfg.model.roi_head.bbox_head.dosl_lambda_intraorth <= 0:
            raise RuntimeError('User requires IntraOrth explicitly ON; refusing IntraOrth=0 training')
        work = Path(cfg.work_dir)
        work.mkdir(parents=True, exist_ok=True)
        if (work / 'launcher.log').exists():
            raise RuntimeError(f'Refusing to overwrite an existing experiment: {work}')
        subprocess.run([sys.executable, str(ROOT / 'tools/audit_vehicle_dmg_protocol.py'),
                        str(cfg_path), '--report', str(work / 'protocol.json')],
                       cwd=ROOT, env=env, check=True)
        for source in SOURCE_FILES:
            target = work / 'source_snapshot' / source
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / source, target)
        command = [sys.executable, '-u', 'tools/train.py', str(cfg_path),
                   '--seed', '3407', '--deterministic']
        manifest = dict(command=command, cwd=str(ROOT), source_hashes=expected,
                        config_sha256=sha(cfg_path),
                        env={k: env[k] for k in ('CUBLAS_WORKSPACE_CONFIG', 'CUDA_VISIBLE_DEVICES', 'PYTHONPATH')})
        (work / 'launch_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        logging.info('START %s', cfg_path.name)
        with (work / 'launcher.log').open('x') as output:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
        logging.info('EXIT %s returncode=%s', cfg_path.name, result.returncode)
        if result.returncode:
            raise RuntimeError(f'Training failed; inspect {work / "launcher.log"}')
        found = []
        for path in work.glob('*.log.json'):
            for line in path.read_text().splitlines():
                item = json.loads(line)
                if item.get('mode') == 'val' and 'bbox_mAP' in item:
                    found.append(item)
        if not found:
            raise RuntimeError(f'No completed evaluation for {work}')
        (work / 'completed_result.json').write_text(json.dumps(found[-1], indent=2) + '\n')
        logging.info('RESULT %s %s', cfg_path.name, json.dumps(found[-1]))
    logging.info('Queue complete; this is NOT a claim that the mAP goal is achieved.')


if __name__ == '__main__':
    main()

"""Run one explicitly selected structural variant under the matched protocol."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from mmcv import Config

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protosplit_control_polyak_e1_20260926.py'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--source', required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    config_path = Path(args.config).resolve()
    source = Path(args.source).resolve()
    reference = Config.fromfile(str(REFERENCE))
    method = Config.fromfile(str(config_path))
    ref_metrics = json.loads((Path(reference.work_dir) / 'completed.txt').read_text())
    differences = []
    def compare(a, b, prefix=''):
        for key in sorted(set(a) | set(b)):
            x, y = a.get(key), b.get(key)
            name = prefix + '.' + key
            if isinstance(x, dict) and isinstance(y, dict):
                compare(x, y, name)
            elif x != y:
                differences.append(dict(path=name, reference=x, method=y))
    compare(reference._cfg_dict.to_dict(), method._cfg_dict.to_dict())
    assert {d['path'] for d in differences} == {
        '.work_dir', '.custom_imports', '.model.roi_head.bbox_head.type',
        '.model.roi_head.bbox_head.dosl_prototype_gradient_split'}
    head = method.model.roi_head.bbox_head
    assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (0.08, 0.10)
    assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
    assert method.model.backbone.lora_r == 0 and not method.model.backbone.freeze_backbone
    assert method.model.text_encoder.freeze and method.model.text_encoder.r == 0
    assert method.data.samples_per_gpu == 4 and method.runner.max_epochs == 1
    assert method.checkpoint_config is None and method.optimizer.lr == 1e-5
    output = Path(method.work_dir)
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob('*.log.json')) or (output / 'protocol_audit.json').exists():
        raise RuntimeError('Existing run found; refusing to overwrite or restart it')
    paths = [config_path, REFERENCE, source, Path(__file__).resolve(),
             Path(head.dosl_visual_axis_path), Path(method.load_from),
             Path(method.data.train.ann_file), Path(method.data.val.ann_file),
             ROOT / 'mmdet/models/SLIP_RS/prototype_gradient_split.py',
             ROOT / 'mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py',
             ROOT / 'mmdet/models/SLIP_RS/slip_rs_roi_head.py',
             ROOT / 'mmdet/models/SLIP_RS/slip_rs.py',
             ROOT / 'mmdet/datasets/rs_dataset.py',
             ROOT / 'mmdet/core/hook/polyak_average_hook.py']
    hashes = {str(p): sha256(p) for p in paths}
    (output / 'protocol_audit.json').write_text(json.dumps(dict(
        differences=differences, hashes=hashes, seed=3407, deterministic=True,
        minimum_target_ap=0.445, matched_reference=ref_metrics), indent=2))
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='0',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    smoke = output / 'smoke'
    smoke.mkdir(exist_ok=True)
    with (smoke / 'launcher.log').open('w') as log:
        subprocess.run([sys.executable, '-u', 'tools/smoke_prototype_split.py',
                        str(config_path), '--work-dir', str(smoke)],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = json.loads((smoke / 'smoke_results.json').read_text())
    assert result['status'] == 'passed' and result['iterations'] == 10
    print('GPU smoke passed. Starting exactly one epoch, seed 3407 deterministic.', flush=True)
    with (output / 'launcher.log').open('w') as log:
        subprocess.run([sys.executable, '-u', 'tools/train.py', str(config_path),
                        '--seed', '3407', '--deterministic', '--gpu-id', '0'],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    logs = sorted(output.glob('*.log.json'), key=lambda p: p.stat().st_mtime_ns)
    rows = [json.loads(line) for line in logs[-1].read_text().splitlines() if line.strip()]
    metrics = [r for r in rows if 'bbox_mAP' in r]
    assert len(metrics) == 1 and metrics[0]['epoch'] == 1
    checks = {p: sha256(Path(p)) == h for p, h in hashes.items()}
    assert all(checks.values()), 'Sources, initialization, or data changed during the run'
    metric = metrics[0]
    summary_ap = float(metric['bbox_mAP_copypaste'].split()[0])
    ref_summary = float(ref_metrics['bbox_mAP_copypaste'].split()[0])
    comparison = dict(reference=ref_metrics, method=metric, source_hash_checks=checks,
                      delta_mAP=metric['bbox_mAP'] - ref_metrics['bbox_mAP'],
                      delta_summary_ap=summary_ap - ref_summary,
                      meets_numeric_target=(metric['bbox_mAP'] >= 0.445 and summary_ap >= 0.445),
                      better_than_matched_reference=(metric['bbox_mAP'] > ref_metrics['bbox_mAP']
                                                     and summary_ap > ref_summary))
    (output / 'completed.txt').write_text(json.dumps(metric, indent=2))
    (output / 'comparison.json').write_text(json.dumps(comparison, indent=2))
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == '__main__':
    main()

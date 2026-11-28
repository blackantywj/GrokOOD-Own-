"""Audit, smoke, and run one explicit bbox-head variant, without any search."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from mmcv import Config
from run_fixed_prototype_experiment import ROOT, REFERENCE, sha256


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--source', required=True)
    parser.add_argument('--smoke', required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    config, source, smoke_script = (Path(p).resolve() for p in
                                   (args.config, args.source, args.smoke))
    reference = Config.fromfile(str(REFERENCE))
    method = Config.fromfile(str(config))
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
        '.work_dir', '.custom_imports', '.model.roi_head.bbox_head.type'}
    head = method.model.roi_head.bbox_head
    assert not head.get('dosl_prototype_gradient_split', False)
    assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (0.08, 0.10)
    assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
    assert method.model.backbone.lora_r == 0 and not method.model.backbone.freeze_backbone
    assert method.model.text_encoder.freeze and method.model.text_encoder.r == 0
    assert method.data.samples_per_gpu == 4 and method.runner.max_epochs == 1
    assert method.checkpoint_config is None and method.optimizer.lr == 1e-5
    output = Path(method.work_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'protocol_audit.json').exists() or list(output.glob('*.log.json')):
        raise RuntimeError('Refusing to overwrite an existing audited experiment')
    paths = [config, REFERENCE, source, smoke_script, Path(__file__).resolve(),
             Path(head.dosl_visual_axis_path), Path(method.load_from),
             Path(method.data.train.ann_file), Path(method.data.val.ann_file)]
    paths += [ROOT / name for name in (
        'mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py',
        'mmdet/models/SLIP_RS/slip_rs_roi_head.py',
        'mmdet/models/SLIP_RS/slip_rs.py', 'mmdet/datasets/rs_dataset.py',
        'mmdet/core/hook/polyak_average_hook.py', 'tools/run_fixed_prototype_experiment.py')]
    hashes = {str(path): sha256(path) for path in paths}
    (output / 'protocol_audit.json').write_text(json.dumps(dict(
        differences=differences, hashes=hashes, seed=3407, deterministic=True,
        minimum_target_ap=0.445, matched_reference=ref_metrics), indent=2))
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='0',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    smoke = output / 'smoke'
    smoke.mkdir(exist_ok=True)
    with (smoke / 'launcher.log').open('w') as log:
        subprocess.run([sys.executable, '-u', str(smoke_script),
                        str(config), '--work-dir', str(smoke)],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    checked = json.loads((smoke / 'smoke_results.json').read_text())
    assert checked['status'] == 'passed' and checked['iterations'] == 10
    print('Object-prototype GPU smoke passed; starting strict one epoch.', flush=True)
    with (output / 'launcher.log').open('w') as log:
        subprocess.run([sys.executable, '-u', 'tools/train.py', str(config),
                        '--seed', '3407', '--deterministic', '--gpu-id', '0'],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    logs = sorted(output.glob('*.log.json'), key=lambda p: p.stat().st_mtime_ns)
    rows = [json.loads(line) for line in logs[-1].read_text().splitlines() if line.strip()]
    evaluations = [row for row in rows if 'bbox_mAP' in row]
    assert len(evaluations) == 1 and evaluations[0]['epoch'] == 1
    metric = evaluations[0]
    checks = {path: sha256(Path(path)) == expected for path, expected in hashes.items()}
    assert all(checks.values()), 'An audited source changed during training'
    summary_ap = float(metric['bbox_mAP_copypaste'].split()[0])
    ref_ap = float(ref_metrics['bbox_mAP_copypaste'].split()[0])
    result = dict(reference=ref_metrics, method=metric, source_hash_checks=checks,
                  delta_mAP=metric['bbox_mAP']-ref_metrics['bbox_mAP'],
                  delta_summary_ap=summary_ap-ref_ap,
                  meets_numeric_target=metric['bbox_mAP'] >= 0.445 and summary_ap >= 0.445,
                  better_than_matched_reference=(metric['bbox_mAP'] > ref_metrics['bbox_mAP']
                                                  and summary_ap > ref_ap))
    (output / 'completed.txt').write_text(json.dumps(metric, indent=2))
    (output / 'comparison.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()

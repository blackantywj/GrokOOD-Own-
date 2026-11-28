"""One fixed structural experiment, after the matched reference completes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from mmcv import Config

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protocoordinates_polyak_e1_20260926.py'
REFERENCE_CONFIG = ROOT / 'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protosplit_control_polyak_e1_20260926.py'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-pid', type=int)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.wait_pid:
        print('Waiting for verified reference launcher PID', args.wait_pid, flush=True)
        while True:
            try:
                os.kill(args.wait_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(5)
    method = Config.fromfile(str(CONFIG))
    reference = Config.fromfile(str(REFERENCE_CONFIG))
    reference_result = Path(reference.work_dir) / 'completed.txt'
    assert reference_result.is_file(), 'Matched reference did not finish successfully'
    ref_metrics = json.loads(reference_result.read_text())
    differences = []
    def compare(a, b, prefix=''):
        for key in sorted(set(a) | set(b)):
            x, y = a.get(key), b.get(key)
            path = prefix + '.' + key
            if isinstance(x, dict) and isinstance(y, dict):
                compare(x, y, path)
            elif x != y:
                differences.append(dict(path=path, reference=x, method=y))
    compare(reference._cfg_dict.to_dict(), method._cfg_dict.to_dict())
    assert {d['path'] for d in differences} == {
        '.work_dir', '.custom_imports', '.model.roi_head.bbox_head.type',
        '.model.roi_head.bbox_head.dosl_prototype_gradient_split'}
    head = method.model.roi_head.bbox_head
    assert head.dosl_lambda_con == 0.08 and head.dosl_lambda_intraorth == 0.10
    assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
    assert method.optimizer.lr == 1e-5 and method.data.samples_per_gpu == 4
    assert method.runner.max_epochs == 1 and method.checkpoint_config is None
    assert method.model.backbone.lora_r == 0 and not method.model.backbone.freeze_backbone
    assert method.model.text_encoder.freeze and method.model.text_encoder.r == 0
    output = Path(method.work_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'completed.txt').exists():
        raise RuntimeError('Already complete; refusing an accidental repeat')
    paths = [CONFIG, REFERENCE_CONFIG, Path(head.dosl_visual_axis_path),
             Path(method.data.train.ann_file), Path(method.data.val.ann_file),
             ROOT / 'mmdet/models/SLIP_RS/prototype_coordinate_head.py',
             ROOT / 'mmdet/models/SLIP_RS/prototype_gradient_split.py',
             ROOT / 'mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py',
             ROOT / 'mmdet/core/hook/polyak_average_hook.py']
    hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (output / 'protocol_audit.json').write_text(json.dumps(dict(
        differences=differences, hashes=hashes, seed=3407, deterministic=True,
        matched_reference=ref_metrics), indent=2))
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='0',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    smoke = output / 'smoke'
    smoke.mkdir(exist_ok=True)
    with (smoke / 'launcher.log').open('w') as log:
        subprocess.run([sys.executable, '-u', 'tools/smoke_prototype_split.py',
                        str(CONFIG), '--work-dir', str(smoke)],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = json.loads((smoke / 'smoke_results.json').read_text())
    assert result['status'] == 'passed' and result['iterations'] == 10
    print('Coordinate smoke passed; launching the one-epoch experiment', flush=True)
    with (output / 'launcher.log').open('w') as log:
        subprocess.run([sys.executable, '-u', 'tools/train.py', str(CONFIG),
                        '--seed', '3407', '--deterministic', '--gpu-id', '0'],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    logs = sorted(output.glob('*.log.json'), key=lambda p:p.stat().st_mtime_ns)
    rows = [json.loads(s) for s in logs[-1].read_text().splitlines() if s.strip()]
    metrics = [r for r in rows if 'bbox_mAP' in r]
    assert len(metrics) == 1 and metrics[0]['epoch'] == 1
    unchanged = all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p,h in hashes.items())
    assert unchanged, 'Sources or data changed during the experiment'
    (output / 'completed.txt').write_text(json.dumps(metrics[0], indent=2))
    compared = dict(reference=ref_metrics, method=metrics[0],
                    source_hashes_unchanged=unchanged,
                    delta_mAP=metrics[0]['bbox_mAP']-ref_metrics['bbox_mAP'],
                    delta_AP50=metrics[0]['bbox_mAP_50']-ref_metrics['bbox_mAP_50'],
                    delta_AP75=metrics[0]['bbox_mAP_75']-ref_metrics['bbox_mAP_75'])
    (output / 'comparison.json').write_text(json.dumps(compared, indent=2))
    print(json.dumps(compared, indent=2), flush=True)


if __name__ == '__main__':
    main()

"""One unchanged matched reference, with observation-only stage diagnostics."""
import json
import os
from pathlib import Path
import subprocess
import sys

from mmcv import Config
from run_fixed_prototype_experiment import ROOT, REFERENCE, sha256


def main():
    os.chdir(ROOT)
    config = ROOT/'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protosplit_control_stagediag_polyak_e1_20260926.py'
    reference, method = [Config.fromfile(str(p)) for p in (REFERENCE, config)]
    left, right = reference._cfg_dict.to_dict(), method._cfg_dict.to_dict()
    old_dir, new_dir = left.pop('work_dir'), right.pop('work_dir')
    assert left == right and old_dir != new_dir
    head = method.model.roi_head.bbox_head
    assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
    assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
    assert method.model.backbone.lora_r == 0 and not method.model.backbone.freeze_backbone
    assert method.model.text_encoder.freeze and method.model.text_encoder.r == 0
    assert method.data.samples_per_gpu == 4 and method.runner.max_epochs == 1
    assert method.checkpoint_config is None and method.optimizer.lr == 1e-5
    output = Path(new_dir)
    output.mkdir(parents=True, exist_ok=True)
    audit_path = output/'protocol_audit.json'
    if audit_path.exists() or list(output.glob('*.log.json')):
        raise RuntimeError('Refusing to replace an existing diagnostic reference')
    paths = [config, REFERENCE, Path(method.load_from), Path(head.dosl_visual_axis_path),
             Path(method.data.train.ann_file), Path(method.data.val.ann_file)]
    paths += [ROOT/name for name in (
        'mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py',
        'mmdet/models/SLIP_RS/slip_rs_roi_head.py', 'mmdet/models/SLIP_RS/slip_rs.py',
        'mmdet/datasets/rs_dataset.py', 'mmdet/apis/train.py', 'tools/train.py',
        'mmdet/core/hook/polyak_average_hook.py', 'tools/run_fixed_prototype_experiment.py',
        'tools/train_with_validation_export.py', 'tools/train_with_proposal_export.py',
        'tools/train_with_stage_export.py', 'tools/smoke_stage_export.py',
        'tools/run_prototype_stage_reference.py', 'tests/test_stage_export.py',
        'tests/test_proposal_export.py', 'tests/test_validation_export.py')]
    hashes = {str(path): sha256(path) for path in paths}
    audit = dict(status='running', seed=3407, deterministic=True, differences=['work_dir'],
        hashes=hashes, checkpoint_saving=False, purpose='Observe unchanged detector stages; no structural intervention')
    audit_path.write_text(json.dumps(audit, indent=2))
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='0',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    smoke = output/'smoke'
    smoke.mkdir(exist_ok=True)
    with (smoke/'launcher.log').open('x') as log:
        subprocess.run([sys.executable, '-u', 'tools/smoke_stage_export.py', str(config),
            '--work-dir', str(smoke)], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    checked = json.loads((smoke/'smoke_results.json').read_text())
    assert checked['status'] == 'passed' and checked['original_predictions_bitwise_equal']
    print('Stage observer real-image parity passed; starting one unchanged reference epoch.', flush=True)
    with (output/'launcher.log').open('x') as log:
        subprocess.run([sys.executable, '-u', 'tools/train_with_stage_export.py', str(config),
            '--seed', '3407', '--deterministic', '--gpu-id', '0'], env=env,
            stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = [json.loads(line) for line in sorted(output.glob('*.log.json'))[-1].read_text().splitlines() if line.strip()]
    evaluations = [r for r in rows if 'bbox_mAP' in r]
    assert len(evaluations) == 1 and evaluations[0]['epoch'] == 1
    checks = {path: sha256(Path(path)) == digest for path, digest in hashes.items()}
    assert all(checks.values())
    exported = json.loads((output/'validation_export.json').read_text())
    stages = json.loads((output/'validation_stages_export.json').read_text())
    assert exported['original_evaluator_called'] and stages['images'] == exported['images'] == 1503
    assert exported['sha256'] == sha256(Path(exported['predictions']))
    assert stages['sha256'] == sha256(Path(stages['stages']))
    assert stages['retained_boxes_exactly_match_original_predictions']
    assert not list(output.glob('*.pth'))
    (output/'completed.txt').write_text(json.dumps(evaluations[0], indent=2))
    (output/'source_checks.json').write_text(json.dumps(checks, indent=2))
    audit['status'] = 'completed'
    audit_path.write_text(json.dumps(audit, indent=2))
    print(json.dumps(evaluations[0], indent=2), flush=True)


if __name__ == '__main__':
    main()

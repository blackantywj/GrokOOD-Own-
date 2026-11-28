"""One audited structural experiment; no weight/epoch/threshold search."""
import json
import os
from pathlib import Path
import subprocess
import sys
from mmcv import Config
from run_fixed_prototype_experiment import ROOT, REFERENCE, sha256


def main():
    os.chdir(ROOT)
    config = ROOT/'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protocoherentaligned_polyak_e1_20260926.py'
    reference, method = [Config.fromfile(str(p)) for p in (REFERENCE, config)]
    differences = []
    def compare(a, b, prefix=''):
        for key in sorted(set(a) | set(b)):
            x, y = a.get(key), b.get(key)
            name = prefix+'.'+key
            if isinstance(x, dict) and isinstance(y, dict):
                compare(x, y, name)
            elif x != y:
                differences.append(dict(path=name, reference=x, method=y))
    compare(reference._cfg_dict.to_dict(), method._cfg_dict.to_dict())
    assert {d['path'] for d in differences} == {
        '.work_dir', '.custom_imports', '.model.roi_head.type', '.model.roi_head.bbox_head.type'}
    head = method.model.roi_head.bbox_head
    assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
    assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
    assert method.model.backbone.lora_r == 0 and not method.model.backbone.freeze_backbone
    assert method.model.text_encoder.freeze and method.model.text_encoder.r == 0
    assert method.data.samples_per_gpu == 4 and method.runner.max_epochs == 1
    assert method.checkpoint_config is None and method.optimizer.lr == 1e-5
    output = Path(method.work_dir)
    output.mkdir(parents=True, exist_ok=True)
    audit_path = output/'protocol_audit.json'
    if audit_path.exists() or list(output.glob('*.log.json')):
        raise RuntimeError('Refusing to replace an audited experiment')
    paths = [config, REFERENCE, Path(method.load_from), Path(head.dosl_visual_axis_path),
             Path(method.data.train.ann_file), Path(method.data.val.ann_file)]
    paths += [ROOT/name for name in (
        'mmdet/models/SLIP_RS/prototype_coherent_aligned_head.py',
        'mmdet/models/SLIP_RS/prototype_saliency.py',
        'mmdet/models/SLIP_RS/prototype_box_aligned_head.py',
        'mmdet/models/SLIP_RS/prototype_box_aligned_roi_head.py',
        'mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py',
        'mmdet/models/SLIP_RS/slip_rs_roi_head.py', 'mmdet/models/SLIP_RS/slip_rs.py',
        'mmdet/datasets/rs_dataset.py', 'mmdet/apis/train.py', 'tools/train.py',
        'mmdet/core/hook/polyak_average_hook.py',
        'tools/smoke_prototype_coherent_aligned.py', 'tools/smoke_prototype_orbit.py',
        'tools/smoke_prototype_split.py', 'tools/run_fixed_prototype_experiment.py',
        'tools/train_with_validation_export.py', 'tools/train_with_proposal_export.py',
        'tools/train_with_stage_export.py', 'tools/run_prototype_coherent_aligned.py',
        'tests/test_prototype_coherent_aligned.py', 'tests/test_prototype_head_integration.py',
        'tests/test_proposal_export.py', 'tests/test_stage_export.py', 'tests/test_validation_export.py',
        'work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/smoke/smoke_results.json')]
    hashes = {str(path): sha256(path) for path in paths}
    audit = dict(status='running', seed=3407, deterministic=True, differences=differences,
        hashes=hashes, checkpoint_saving=False, minimum_target_ap=.445)
    audit_path.write_text(json.dumps(audit, indent=2))
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='0',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    smoke = output/'smoke'
    smoke.mkdir(exist_ok=True)
    with (smoke/'launcher.log').open('x') as log:
        subprocess.run([sys.executable, '-u', 'tools/smoke_prototype_coherent_aligned.py', str(config),
            '--work-dir', str(smoke)], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    checked = json.loads((smoke/'smoke_results.json').read_text())
    assert checked['status'] == 'passed' and checked['iterations'] == 10
    print('Coherent aligned prototype smoke passed; starting one fixed epoch.', flush=True)
    with (output/'launcher.log').open('x') as log:
        subprocess.run([sys.executable, '-u', 'tools/train_with_stage_export.py', str(config),
            '--seed', '3407', '--deterministic', '--gpu-id', '0'], env=env,
            stdout=log, stderr=subprocess.STDOUT, check=True)
    rows = [json.loads(line) for line in sorted(output.glob('*.log.json'))[-1].read_text().splitlines() if line.strip()]
    evaluations = [r for r in rows if 'bbox_mAP' in r]
    assert len(evaluations) == 1 and evaluations[0]['epoch'] == 1
    metric = evaluations[0]
    checks = {path: sha256(Path(path)) == digest for path, digest in hashes.items()}
    assert all(checks.values()), 'Audited source changed during experiment'
    exported = json.loads((output/'validation_export.json').read_text())
    stages = json.loads((output/'validation_stages_export.json').read_text())
    assert exported['original_evaluator_called'] and stages['images'] == exported['images'] == 1503
    assert stages['retained_boxes_exactly_match_original_predictions']
    assert exported['original_metrics']['bbox_mAP'] == metric['bbox_mAP']
    assert exported['sha256'] == sha256(Path(exported['predictions']))
    assert stages['sha256'] == sha256(Path(stages['stages']))
    assert not list(output.glob('*.pth'))
    ref = json.loads((ROOT/'work_dirs/sliprs_l_vehicle_freight_protosplit_control_stagediag_polyak_e1_20260926/completed.txt').read_text())
    result = dict(reference=ref, method=metric, source_hash_checks=checks,
        delta_ap1500=metric['bbox_mAP']-ref['bbox_mAP'],
        meets_numeric_target=metric['bbox_mAP'] >= .445 and float(metric['bbox_mAP_copypaste'].split()[0]) >= .445,
        prediction_manifest=str(output/'validation_export.json'))
    (output/'completed.txt').write_text(json.dumps(metric, indent=2))
    (output/'comparison.json').write_text(json.dumps(result, indent=2))
    audit['status'] = 'completed'
    audit_path.write_text(json.dumps(audit, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()


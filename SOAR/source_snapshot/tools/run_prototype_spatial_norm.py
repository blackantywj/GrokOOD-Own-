"""Run one spatial-auxiliary structural ablation with immutable protocol audit."""
import json
import os
from pathlib import Path
import subprocess
import sys
from mmcv import Config
from run_fixed_prototype_experiment import ROOT, REFERENCE, sha256


def main():
    os.chdir(ROOT)
    config = ROOT/'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protospatialnorm_polyak_e1_20260926.py'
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
        '.work_dir', '.custom_imports', '.model.roi_head.bbox_head.type'}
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
        raise RuntimeError('Refusing to overwrite an existing audited experiment')
    paths = [config, REFERENCE, Path(method.load_from), Path(head.dosl_visual_axis_path),
             Path(method.data.train.ann_file), Path(method.data.val.ann_file)]
    paths += [ROOT/name for name in (
        'mmdet/models/SLIP_RS/prototype_saliency.py',
        'mmdet/models/SLIP_RS/prototype_spatial_norm_head.py',
        'mmdet/models/SLIP_RS/prototype_spatial_projected_head.py',
        'mmdet/models/SLIP_RS/prototype_spatial_aux_head.py',
        'mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py',
        'mmdet/models/SLIP_RS/slip_rs_roi_head.py', 'mmdet/models/SLIP_RS/slip_rs.py',
        'mmdet/datasets/rs_dataset.py', 'mmdet/apis/train.py', 'tools/train.py',
        'mmdet/core/hook/polyak_average_hook.py',
        'tools/smoke_prototype_spatial_norm.py', 'tools/smoke_prototype_spatial_aux.py', 'tools/smoke_prototype_orbit.py',
        'tools/smoke_prototype_split.py', 'tools/run_fixed_prototype_experiment.py',
        'tools/train_with_validation_export.py', 'tools/run_prototype_spatial_norm.py',
        'tools/train_with_proposal_export.py', 'tests/test_proposal_export.py',
        'tests/test_validation_export.py', 'tests/test_prototype_saliency.py',
        'tests/test_prototype_spatial_norm.py', 'tests/test_prototype_spatial_aux.py', 'tests/test_prototype_head_integration.py',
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
        subprocess.run([sys.executable, '-u', 'tools/smoke_prototype_spatial_norm.py', str(config),
            '--work-dir', str(smoke)], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    checked = json.loads((smoke/'smoke_results.json').read_text())
    assert checked['status'] == 'passed' and checked['iterations'] == 10
    print('Norm-preserving projector smoke passed; starting one fixed epoch.', flush=True)
    with (output/'launcher.log').open('x') as log:
        subprocess.run([sys.executable, '-u', 'tools/train_with_proposal_export.py', str(config),
            '--seed', '3407', '--deterministic', '--gpu-id', '0'], env=env,
            stdout=log, stderr=subprocess.STDOUT, check=True)
    logs = sorted(output.glob('*.log.json'), key=lambda p: p.stat().st_mtime_ns)
    rows = [json.loads(line) for line in logs[-1].read_text().splitlines() if line.strip()]
    evaluations = [r for r in rows if 'bbox_mAP' in r]
    assert len(evaluations) == 1 and evaluations[0]['epoch'] == 1
    metric = evaluations[0]
    checks = {path: sha256(Path(path)) == digest for path, digest in hashes.items()}
    assert all(checks.values()), 'Audited source changed during experiment'
    exported = json.loads((output/'validation_export.json').read_text())
    assert exported['original_evaluator_called'] and exported['images'] == 1503
    assert exported['original_metrics']['bbox_mAP'] == metric['bbox_mAP']
    assert exported['sha256'] == sha256(Path(exported['predictions']))
    proposals = json.loads((output/'validation_proposals_export.json').read_text())
    assert proposals['images'] == exported['images'] and proposals['observer_only']
    assert proposals['sha256'] == sha256(Path(proposals['proposals']))
    assert not list(output.glob('*.pth'))
    refs = {name: json.loads((ROOT/'work_dirs'/folder/'completed.txt').read_text())
        for name, folder in (
            ('original', 'sliprs_l_vehicle_freight_protosplit_control_polyak_e1_20260926'),
            ('repeat', 'sliprs_l_vehicle_freight_protosplit_control_repeat1_polyak_e1_20260926'))}
    summary_ap = float(metric['bbox_mAP_copypaste'].split()[0])
    result = dict(reference=refs['original'], reference_repeat=refs['repeat'], method=metric,
        source_hash_checks=checks,
        deltas={name: metric['bbox_mAP']-m['bbox_mAP'] for name, m in refs.items()},
        meets_numeric_target=metric['bbox_mAP'] >= .445 and summary_ap >= .445,
        prediction_manifest=str(output/'validation_export.json'))
    (output/'completed.txt').write_text(json.dumps(metric, indent=2))
    (output/'comparison.json').write_text(json.dumps(result, indent=2))
    audit['status'] = 'completed'
    audit_path.write_text(json.dumps(audit, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()


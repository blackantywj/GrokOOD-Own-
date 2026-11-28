"""One fixed dual nonlinear output arm, gated on actual IntraOrth gradients."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from mmcv import Config
from run_fixed_prototype_experiment import ROOT, REFERENCE, sha256


def legacy_source_check(source, original_hash):
    """Revert only our two opt-in edits in memory, then check archived hash."""
    lines = source.read_text().splitlines(keepends=True)
    restored, changes, index = [], 0, 0
    while index < len(lines):
        line = lines[index]
        if line.startswith('    def _frozen_margin_intraorth_features('):
            index += 4
            changes += 1
            continue
        if line.startswith('                    f_valid = (self._frozen_margin_intraorth_features('):
            restored.append('                    f_valid = f_common[valid]' + chr(10))
            index += 5
            changes += 1
            continue
        restored.append(line)
        index += 1
    assert changes == 2
    assert hashlib.sha256(''.join(restored).encode()).hexdigest() == original_hash
    return True


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    args = parser.parse_args()
    config = (ROOT / args.config).resolve()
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
        '.work_dir', '.custom_imports', '.model.roi_head.bbox_head.type',
        '.model.roi_head.bbox_head.private_group_basis_path'}
    head = method.model.roi_head.bbox_head
    bank_path = Path(head.private_group_basis_path)
    bank = json.loads(bank_path.read_text())
    bank_report = Path(bank['source_report'])
    provenance = json.loads(bank_report.read_text())
    assert provenance['split'] == 'train only'
    assert provenance['images'] == provenance['eligible_images'] == bank['train_images']
    assert provenance['annotation'] == method.data.train.ann_file
    assert provenance['checkpoint'] == method.load_from
    assert bank['rank'] == 3 and bank['group_ids'] == [0, 1, 2, 3]
    assert bank['group_map'] == [0, 0, 1, 2, 3]
    assert all(sha256(Path(p)) == h for p, h in bank['hashes'].items())
    assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
    assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
    assert method.model.backbone.lora_r == 0 and not method.model.backbone.freeze_backbone
    assert method.model.text_encoder.freeze and method.model.text_encoder.r == 0
    assert method.data.samples_per_gpu == 4 and method.runner.max_epochs == 1
    assert method.checkpoint_config is None and method.optimizer.lr == 1e-5
    staged = ROOT/'work_dirs/sliprs_l_vehicle_freight_protosplit_control_stagediag_polyak_e1_20260926'
    old_audit = json.loads((staged/'protocol_audit.json').read_text())
    source = ROOT/'mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py'
    restored = legacy_source_check(source, old_audit['hashes'][str(source)])
    cross_run = {p: sha256(Path(p)) == digest for p, digest in old_audit['hashes'].items()
                 if p != str(source)}
    assert all(cross_run.values()), 'An unrelated reference dependency changed'
    original_config = ROOT/'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protoevenreadout_polyak_e1_20260927.py'
    a, b = Config.fromfile(str(original_config))._cfg_dict.to_dict(), method._cfg_dict.to_dict()
    a.pop('work_dir')
    b.pop('work_dir')
    assert a == b, 'Counterfactual repeat must preserve the complete original config'
    paired_dir = ROOT/'work_dirs/sliprs_l_vehicle_freight_protoevenreadout_polyak_e1_20260927'
    paired_audit = json.loads((paired_dir/'protocol_audit.json').read_text())
    assert paired_audit['status'] == 'completed', 'Finish the matched linear arm before starting'
    assert (paired_dir/'completed.txt').is_file()
    output = Path(method.work_dir)
    output.mkdir(parents=True, exist_ok=True)
    audit_path = output/'protocol_audit.json'
    if audit_path.exists() or list(output.glob('*.log.json')):
        raise RuntimeError('Refusing to overwrite or restart an existing experiment')
    paths = [config, REFERENCE, source, bank_path, bank_report, Path(__file__).resolve(),
             Path(method.load_from), Path(head.dosl_visual_axis_path),
             Path(method.data.train.ann_file), Path(method.data.val.ann_file)]
    paths += [Path(p) for p in old_audit['hashes']]
    paths += [ROOT/p for p in (
        'mmdet/models/SLIP_RS/prototype_dual_output_head.py',
        'mmdet/models/SLIP_RS/prototype_private_readout_head.py',
        'mmdet/models/SLIP_RS/prototype_common_upstream_head.py',
        'mmdet/models/SLIP_RS/prototype_group_readout_head.py',
        'mmdet/models/SLIP_RS/prototype_even_readout_head.py',
        'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protogroupreadout_polyak_e1_20260927.py',
        'tests/test_prototype_even_readout.py',
        'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protoevenreadout_polyak_e1_20260927.py',
        'tools/train_with_private_readout_export.py',
        'tools/smoke_prototype_even_readout.py',
        'tests/test_private_readout_export.py',
        'tests/test_private_group_cancellation.py',
        'tools/probe_training_subspace.py',
        'tools/build_hard_negative_visual_axis.py',
        'tests/test_prototype_group_readout.py',
        'tests/test_prototype_common_upstream.py',
        'tests/test_prototype_private_readout.py',
        'tools/smoke_private_readout_export.py',
        'tools/smoke_prototype_orbit.py', 'tools/smoke_prototype_split.py',
        'tests/test_prototype_dual_output.py',
        'tests/test_spatial_intraorth_loss_routing.py',
        'tests/test_prototype_head_integration.py',
        'work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/smoke/smoke_results.json')]
    hashes = {str(p): sha256(p) for p in paths}
    audit = dict(status='smoke_running', started_at=datetime.now().astimezone().isoformat(),
        seed=3407, deterministic=True, differences=differences, hashes=hashes,
        unchanged_reference_hashes=cross_run, legacy_source_restores_archived_hash=restored,
        checkpoint_saving=False, minimum_target_ap=.448)
    audit_path.write_text(json.dumps(audit, indent=2))
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='0',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    try:
        smoke = output/'smoke'
        smoke.mkdir(exist_ok=True)
        with (smoke/'launcher.log').open('x') as log:
            subprocess.run([sys.executable, '-u', 'tools/smoke_private_readout_export.py',
                str(config), '--work-dir', str(smoke)], env=env, stdout=log,
                stderr=subprocess.STDOUT, check=True)
        checked = json.loads((smoke/'smoke_results.json').read_text())
        assert checked['status'] == 'passed' and checked['iterations'] == 10
        assert checked['actual_intraorth_gradient_route_verified'] and checked['upstream_intraorth']
        assert checked['records'][-1]['counterfactual_checked']
        audit['status'] = 'training'
        audit_path.write_text(json.dumps(audit, indent=2))
        print('Same-weights readout replay verified; starting one fixed epoch.', flush=True)
        with (output/'launcher.log').open('x') as log:
            subprocess.run([sys.executable, '-u', 'tools/train_with_private_readout_export.py', str(config),
                '--seed', '3407', '--deterministic', '--gpu-id', '0'], env=env,
                stdout=log, stderr=subprocess.STDOUT, check=True)
        rows = [json.loads(line) for line in sorted(output.glob('*.log.json'))[-1].read_text().splitlines() if line.strip()]
        evaluations = [r for r in rows if 'bbox_mAP' in r]
        assert len(evaluations) == 1 and evaluations[0]['epoch'] == 1
        metric = evaluations[0]
        checks = {p: sha256(Path(p)) == digest for p, digest in hashes.items()}
        assert all(checks.values()), 'An audited file changed during training'
        exported = json.loads((output/'validation_export.json').read_text())
        stages = json.loads((output/'validation_stages_export.json').read_text())
        assert exported['original_evaluator_called'] and stages['images'] == exported['images'] == 1503
        assert stages['retained_boxes_exactly_match_original_predictions']
        assert exported['original_metrics']['bbox_mAP'] == metric['bbox_mAP']
        assert exported['sha256'] == sha256(Path(exported['predictions']))
        assert stages['sha256'] == sha256(Path(stages['stages']))
        assert not list(output.rglob('*.pth'))
        ref = json.loads((staged/'completed.txt').read_text())
        result = dict(reference=ref, method=metric, source_hash_checks=checks,
            delta_ap1500=metric['bbox_mAP']-ref['bbox_mAP'],
            meets_numeric_target=metric['bbox_mAP'] >= .448 and float(metric['bbox_mAP_copypaste'].split()[0]) >= .448,
            prediction_manifest=str(output/'validation_export.json'))
        previous = ROOT/'work_dirs/sliprs_l_vehicle_freight_protoevenreadout_polyak_e1_20260927/completed.txt'
        structural_control = json.loads(previous.read_text())
        result['matched_original_even_control'] = structural_control
        result['delta_ap1500_vs_original_even_control'] = metric['bbox_mAP']-structural_control['bbox_mAP']
        counterfactual = json.loads((output/'private_readout_counterfactual.json').read_text())
        assert counterfactual['images'] == 1503
        assert counterfactual['private_readout_parameter_restored']
        assert counterfactual['bbox_predictions_identical']
        assert counterfactual['original_pre_nms_scores_and_retained_boxes_exact']
        assert counterfactual['factual_metrics']['bbox_mAP'] == metric['bbox_mAP']
        result['same_weights_readout_ablation'] = counterfactual
        result['repeat_of'] = str(paired_dir)
        (output/'completed.txt').write_text(json.dumps(metric, indent=2))
        (output/'comparison.json').write_text(json.dumps(result, indent=2))
        audit.update(status='completed', finished_at=datetime.now().astimezone().isoformat())
        audit_path.write_text(json.dumps(audit, indent=2))
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as exc:
        audit.update(status='failed', error=repr(exc), failed_at=datetime.now().astimezone().isoformat())
        audit_path.write_text(json.dumps(audit, indent=2))
        raise


if __name__ == '__main__':
    main()

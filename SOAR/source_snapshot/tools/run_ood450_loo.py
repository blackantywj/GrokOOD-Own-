"""Run the preregistered six source-only fold arms, serially and without TEST."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from mmcv import Config
from run_fixed_prototype_experiment import ROOT
from diagnose_prototype_predictions import sha256
from run_prototype_bilinear_readout import REFERENCE, config_differences


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--resume-after-preflight', action='store_true')
    parser.add_argument('--preflight-label', default='',
                        help='Separate immutable smoke/audit attempt; never overwrites failed evidence')
    args = parser.parse_args()
    if any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in args.preflight_label):
        parser.error('preflight-label must contain only lowercase letters, numbers, _ or -')
    label_prefix = args.preflight_label + '_' if args.preflight_label else ''
    os.chdir(ROOT)
    plan_path = args.plan.resolve()
    plan = json.loads(plan_path.read_text())
    output = Path(plan['work_dir']).resolve()
    output.mkdir(parents=True, exist_ok=True)
    audit_path = output/(label_prefix+'paired_protocol_audit.json')
    if audit_path.exists() and not args.resume_after_preflight:
        raise FileExistsError('Refusing to rerun/overwrite an existing paired experiment')
    tasks = plan['runs']
    data_manifest_path = Path(plan['data_manifest']).resolve()
    data_manifest = json.loads(data_manifest_path.read_text())
    provenance = data_manifest['provenance_audit']
    xml = provenance['complete_source_xml']
    assert xml['parse_error_count'] == 0 and xml['primary_train_xml_stem_match_count'] == 5951
    assert xml['primary_train_freight_box_count'] == 0
    physical = provenance['train_test_identity_overlap']['test_image_directory']
    assert physical['content_sha256_overlap_count'] == physical['realpath_overlap_count'] == 0
    assert not data_manifest['protocol']['test_annotations_used_for_fitting']
    assert [(t['fold'], t['arm']) for t in tasks] == [
        (fold, arm) for fold in ('van', 'truck', 'bus') for arm in ('D', 'S')]
    budgets = dict(van=779, truck=1161, bus=1376)
    reference = Config.fromfile(str(REFERENCE))
    artifact_audit_path = output/'artifacts_audited/artifact_build_audit.json'
    artifact_audit = json.loads(artifact_audit_path.read_text())
    assert artifact_audit['status'] == 'completed'
    assert not artifact_audit['earlier_unmanaged_artifacts_accepted']
    assert all(sha256(p) == h for p, h in artifact_audit['hashes'].items())
    reference_audit = json.loads((Path(reference.work_dir)/'protocol_audit.json').read_text())
    allowed = {'.model.type', '.model.roi_head.bbox_head.type',
               '.model.roi_head.bbox_head.private_group_basis_path',
               '.model.roi_head.bbox_head.dosl_visual_axis_path',
               '.model.roi_head.bbox_head.dosl_lambda_con',
               '.model.roi_head.bbox_head.dosl_lambda_intraorth',
               '.custom_imports.imports', '.work_dir',
               '.data.train.ann_file', '.data.val.ann_file', '.data.test.ann_file',
               '.data.val.img_prefix', '.data.test.img_prefix'}
    # Freeze historical executable sources/initialization, but do not open the
    # historical TEST annotation/prediction files for this TRAIN-only study.
    source_paths = [Path(p) for p in reference_audit['hashes']
                    if Path(p).suffix == '.py']
    source_paths += [Path(reference.load_from), ROOT/'model_weights/vehicle_text_init.pth',
                     plan_path, data_manifest_path, artifact_audit_path,
                     ROOT/'docs/ood450/loo_preregistered_protocol.md']
    source_paths += [Path(p) for p in artifact_audit['hashes']]
    source_paths += [ROOT/p for p in (
        'tools/run_ood450_loo.py', 'tools/smoke_ood450_loo.py', 'tools/evaluate_ood450_loo.py',
        'tools/ood450_loo_build_data.py', 'tools/ood450_loo_build_artifacts.py',
        'tools/fit_ood450_loo_artifacts.py',
        'mmdet/models/SLIP_RS/prototype_source_group_readout_head.py',
        'mmdet/models/SLIP_RS/slip_rs_source_groups.py',
        'tools/train_with_stage_export.py', 'tools/train_with_proposal_export.py',
        'tools/train_with_validation_export.py', 'tests/test_ood450_loo_source_groups.py')]
    source_paths += [ROOT/'tests'/name for name in ('test_ood450_loo_data.py',
        'test_ood450_loo_feasibility.py', 'test_ood450_loo_sampler_audit.py',
        'test_ood450_loo_evaluation.py', 'test_ood450_loo_gradient_guard.py')]
    resolved = []
    for task in tasks:
        config_path = Path(task['config']).resolve()
        cfg = Config.fromfile(str(config_path))
        fold_outputs = data_manifest['folds'][task['fold']]['outputs']
        for key, actual in [('train_annotation', cfg.data.train.ann_file),
                            ('heldout_annotation', cfg.data.val.ann_file)]:
            assert actual == fold_outputs[key]['path']
            assert sha256(Path(actual)) == fold_outputs[key]['sha256']
        differences = config_differences(reference._cfg_dict.to_dict(), cfg._cfg_dict.to_dict())
        assert {d['path'] for d in differences} <= allowed, differences
        assert cfg.model.type == 'SLIPRSSourceGroups'
        head = cfg.model.roi_head.bbox_head
        artifact_folder = output/'artifacts_audited'/task['fold']
        assert head.dosl_visual_axis_path == str(artifact_folder/'visual_axis.pth')
        assert head.private_group_basis_path == str(artifact_folder/'private_group_basis.json')
        artifact_record = next(r for r in artifact_audit['runs'] if r['fold'] == task['fold'])
        assert sha256(head.dosl_visual_axis_path) == artifact_record['axis_sha256']
        assert sha256(head.private_group_basis_path) == artifact_record['bank_sha256']
        assert head.type == 'SourceGroupEvenReadoutBBoxHead'
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (
            (0., 0.) if task['arm'] == 'D' else (.08, .10))
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert cfg.checkpoint_config is None and cfg.runner.max_epochs == 1
        assert cfg.data.samples_per_gpu == 4 and cfg.optimizer.lr == 1e-5
        assert not cfg.model.backbone.freeze_backbone and cfg.model.backbone.lora_r == 0
        assert cfg.model.text_encoder.freeze and cfg.model.text_encoder.r == 0
        assert cfg.data.val.ann_file == cfg.data.test.ann_file
        train = json.loads(Path(cfg.data.train.ann_file).read_text())
        held = json.loads(Path(cfg.data.val.ann_file).read_text())
        assert not ({i['id'] for i in train['images']} & {i['id'] for i in held['images']})
        assert not ({i['file_name'] for i in train['images']} & {i['file_name'] for i in held['images']})
        names = lambda data: {a.get('source_class', a.get('orig_class', '')).lower()
                              for a in data['annotations']}
        assert names(train) <= {'car', 'suv', 'van', 'truck', 'bus'}
        assert task['fold'] not in names(train)
        assert names(held) <= {'car', 'suv', 'van', 'truck', 'bus'}
        assert task['fold'] in names(held)
        assert task['expected_iterations'] == budgets[task['fold']]
        source_paths += [config_path, Path(cfg.data.train.ann_file), Path(cfg.data.val.ann_file),
                         Path(head.private_group_basis_path), Path(head.dosl_visual_axis_path)]
        resolved.append((task, cfg, differences))
    for index in range(0, len(resolved), 2):
        d, s = resolved[index][1], resolved[index+1][1]
        pair_diff = config_differences(d._cfg_dict.to_dict(), s._cfg_dict.to_dict())
        assert {v['path'] for v in pair_diff} == {
            '.work_dir', '.model.roi_head.bbox_head.dosl_lambda_con',
            '.model.roi_head.bbox_head.dosl_lambda_intraorth'}, pair_diff
    hashes = {str(p): sha256(p) for p in source_paths}
    audit = dict(status='preflight', pid=os.getpid(), started_at=datetime.now().astimezone().isoformat(),
                 seed=3407, deterministic=True, hashes=hashes, plan=str(plan_path), runs=[],
                 preflight_label=args.preflight_label,
                 scope='TRAIN-only leave-group-out; freight-car never used for fitting/selection')
    if args.resume_after_preflight:
        audit = json.loads(audit_path.read_text())
        assert audit['status'] == 'preflight_complete'
        assert audit['hashes'] == hashes, 'Preflight inputs changed'
        audit.update(pid=os.getpid(), resumed_at=datetime.now().astimezone().isoformat())
    env = dict(os.environ, PYTHONPATH=f'{ROOT}:{ROOT}/tools:{ROOT}/tests', CUDA_VISIBLE_DEVICES='0',
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               CUBLAS_WORKSPACE_CONFIG=':4096:8')

    def save():
        audit_path.write_text(json.dumps(audit, indent=2))

    def run(arguments, logfile):
        with Path(logfile).open('x') as log:
            child = subprocess.Popen([sys.executable, '-u']+arguments, env=env,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            audit.update(child_pid=child.pid, child_command=arguments)
            save()
            try:
                code = child.wait()
            except BaseException:
                if child.poll() is None:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                raise
            if code:
                raise subprocess.CalledProcessError(code, arguments)
        audit['child_pid'] = None
        save()

    save()
    try:
        if not args.resume_after_preflight:
            run(['-m', 'py_compile']+[str(p) for p in source_paths if p.suffix == '.py'], output/(label_prefix+'compile.log'))
            run(['-m', 'unittest', 'test_ood450_loo_source_groups', 'test_ood450_loo_data',
             'test_ood450_loo_feasibility', 'test_ood450_loo_sampler_audit',
             'test_ood450_loo_evaluation', 'test_ood450_loo_gradient_guard', '-q'], output/(label_prefix+'tests.log'))
        results = {}
        for index, (task, cfg, differences) in enumerate(resolved):
            assert all(sha256(Path(p)) == h for p, h in hashes.items()), 'Frozen inputs changed'
            arm_dir = Path(cfg.work_dir)
            smoke_dir = arm_dir/(label_prefix+'smoke')
            arm_dir.mkdir(parents=True, exist_ok=True)
            assert not list(arm_dir.glob('*.log.json')) and not (arm_dir/'launcher.log').exists()
            if args.resume_after_preflight:
                record = audit['runs'][index]
                assert record['status'] == 'smoke_passed'
                assert record['smoke_dir'] == str(smoke_dir)
                smoke = json.loads((smoke_dir/'smoke_results.json').read_text())
                assert smoke['status'] == 'passed' and smoke['iterations'] == 10
            else:
                record = dict(fold=task['fold'], arm=task['arm'], config=task['config'],
                          work_dir=str(arm_dir), smoke_dir=str(smoke_dir),
                          differences=differences, status='smoke')
                audit['runs'].append(record)
                audit['status'] = 'smoke'
                save()
                run(['tools/smoke_ood450_loo.py', task['config'], '--work-dir', str(smoke_dir)],
                arm_dir/(label_prefix+'smoke_launcher.log'))
                smoke = json.loads((smoke_dir/'smoke_results.json').read_text())
                assert smoke['status'] == 'passed' and smoke['iterations'] == 10
                if task['arm'] == 'S':
                    previous = audit['runs'][-2]
                    control = json.loads((Path(previous['smoke_dir'])/'smoke_results.json').read_text())
                    keys = ('loss_rpn_cls', 'loss_rpn_bbox', 'loss_cls', 'loss_bbox')
                    initial = {k: smoke['records'][0][k]-control['records'][0][k] for k in keys}
                    assert all(abs(v) < 1e-5 for v in initial.values()), initial
                    record['first_detection_loss_differences'] = initial
                record['status'] = 'smoke_passed'
                save()
                continue
            record['status'] = audit['status'] = 'training'
            save()
            run(['tools/train_with_stage_export.py', task['config'], '--seed', '3407',
                 '--deterministic', '--gpu-id', '0'], arm_dir/'launcher.log')
            expected_count = task['expected_iterations'] - 500
            assert f'uniform average of {expected_count}' in (arm_dir/'launcher.log').read_text()
            assert not list(arm_dir.rglob('*.pth')), 'No model checkpoint saving permitted'
            record['status'] = audit['status'] = 'evaluating'
            save()
            evaluation_prefix = arm_dir/'heldout_evaluation'
            run(['tools/evaluate_ood450_loo.py', '--manifest', str(arm_dir/'validation_export.json'),
                 '--held-group', task['fold'], '--output-prefix', str(evaluation_prefix)], arm_dir/'heldout_evaluation.log')
            result = json.loads(evaluation_prefix.with_suffix('.json').read_text())
            results[(task['fold'], task['arm'])] = result
            record.update(status='completed', held_metrics=result['subtype_metrics'][task['fold']],
                          polyak_iterates=expected_count)
            save()
        if not args.resume_after_preflight:
            assert all(sha256(Path(p)) == h for p, h in hashes.items())
            audit['status'] = 'preflight_complete'
            save()
            print('Six-arm preflight passed. Independent audit required before --resume-after-preflight.', flush=True)
            return
        summary = []
        for fold in ('van', 'truck', 'bus'):
            d, s = [results[(fold, a)]['subtype_metrics'][fold] for a in ('D', 'S')]
            summary.append(dict(fold=fold, D=d, S=s, delta_ap=s['map']-d['map']))
        mean_delta = sum(row['delta_ap'] for row in summary)/3
        conclusion = dict(folds=summary, macro_delta_ap=mean_delta,
                          conservative_transfer_signal=mean_delta > 0 and all(r['delta_ap'] >= 0 for r in summary),
                          freight_improvement_established=False, final_goal_achieved=False)
        (output/'paired_comparison.json').write_text(json.dumps(conclusion, indent=2))
        checks = {p: sha256(Path(p)) == h for p, h in hashes.items()}
        assert all(checks.values())
        audit.update(status='completed', finished_at=datetime.now().astimezone().isoformat(),
                     final_hash_checks=checks, summary=conclusion)
        save()
        print(json.dumps(conclusion, indent=2), flush=True)
    except BaseException as exc:
        audit.update(status='failed', error=repr(exc), failed_at=datetime.now().astimezone().isoformat())
        save()
        raise


if __name__ == '__main__':
    main()

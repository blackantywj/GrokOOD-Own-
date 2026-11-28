"""Frozen three-fold common-geometry experiment; never evaluates freight TEST."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from mmcv import Config
from diagnose_prototype_predictions import sha256
from run_prototype_bilinear_readout import config_differences

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'work_dirs/ood450_loo_20261009'
OUTPUT = ROOT / 'work_dirs/ood450_common_geometry_20261009'
FOLDS = ('van', 'truck', 'bus')
ITERATIONS = dict(van=779, truck=1161, bus=1376)
EXTRA_FILES = (
    'tools/run_prototype_bilinear_readout.py', 'tools/diagnose_prototype_predictions.py',
    'tools/run_fixed_prototype_experiment.py',
    'tools/run_loo_common_geometry.py', 'tools/smoke_common_geometry.py',
    'tools/compare_loo_common_geometry.py',
    'mmdet/models/SLIP_RS/prototype_common_geometry_head.py',
    'tests/test_common_geometry_head.py', 'tests/test_common_geometry_smoke.py',
    'tests/test_loo_common_geometry_comparison.py',
    'tests/test_loo_common_geometry_runner.py',
    'docs/ood450/common_geometry_protocol.md',
)


def checked_inputs():
    reference_path = REFERENCE / 'finalrunner_paired_protocol_audit.json'
    previous = json.loads(reference_path.read_text())
    assert previous['status'] == 'completed'
    hashes = dict(previous['hashes'])
    assert all(sha256(p) == h for p, h in hashes.items()), 'Historical inputs changed'
    hashes[str(reference_path)] = sha256(reference_path)
    for name in EXTRA_FILES:
        path = ROOT / name
        hashes[str(path)] = sha256(path)
    tasks = []
    for fold in FOLDS:
        old_path = ROOT / f'sliprs_configs/slip-rs_convnext-l_vehicle_loo_{fold}_s_polyak_e1_20261009.py'
        path = ROOT / f'sliprs_configs/slip-rs_convnext-l_vehicle_loo_{fold}_common_geometry_polyak_e1_20261009.py'
        old, new = Config.fromfile(str(old_path)), Config.fromfile(str(path))
        differences = config_differences(old._cfg_dict.to_dict(), new._cfg_dict.to_dict())
        assert {v['path'] for v in differences} == {
            '.model.roi_head.bbox_head.type', '.custom_imports.imports', '.work_dir'}, differences
        assert new.model.roi_head.bbox_head.type == 'SourceGroupCommonGeometryBBoxHead'
        assert new.custom_imports.imports == [
            'mmdet.models.SLIP_RS.slip_rs_source_groups',
            'mmdet.models.SLIP_RS.prototype_common_geometry_head']
        assert new.work_dir == str(OUTPUT / fold)
        assert new.checkpoint_config is None and new.runner.max_epochs == 1
        head = new.model.roi_head.bbox_head
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert new.data.samples_per_gpu == 4
        assert new.model.backbone.lora_r == 0 and not new.model.backbone.freeze_backbone
        assert new.model.text_encoder.freeze and new.model.text_encoder.r == 0
        assert Path(head.dosl_visual_axis_path).parent == REFERENCE / 'artifacts_audited' / fold
        for source in (path, old_path, REFERENCE / f'{fold}_S/finalrunner_smoke/smoke_results.json',
                       REFERENCE / f'{fold}_S/heldout_evaluation.json',
                       REFERENCE / f'{fold}_D/heldout_evaluation.json'):
            hashes[str(source)] = sha256(source)
        tasks.append(dict(fold=fold, config=str(path), work_dir=new.work_dir,
                          differences=differences, iterations=ITERATIONS[fold]))
    return hashes, tasks


def check_smoke(smoke, reference):
    assert smoke['status'] == 'passed' and smoke['iterations'] == 10
    keys = ('loss_rpn_cls', 'loss_rpn_bbox', 'loss_cls', 'loss_bbox',
            'loss_dosl_con', 'loss_dosl_intraorth')
    delta = {k: smoke['records'][0][k] - reference['records'][0][k] for k in keys}
    assert all(v == 0 for v in delta.values()), ('Initial S parity failed', delta)
    assert any(r['geometry_output_change_abs'] > 0 for r in smoke['records'])
    assert any(r['geometry_bbox_weight_grad_norm'] > 0 for r in smoke['records'])
    assert all(r['geometry_intraorth_weight_grad_norm'] == 0 for r in smoke['records'])
    return delta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('preflight', 'train'), required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    hashes, tasks = checked_inputs()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    audit_path = OUTPUT / 'protocol_audit.json'
    if args.phase == 'preflight':
        assert not audit_path.exists(), 'Never overwrite a prior attempt'
        audit = dict(status='preflight', pid=os.getpid(), hashes=hashes, runs=[],
                     started_at=datetime.now().astimezone().isoformat(),
                     seed=3407, deterministic=True, freight_used=False)
    else:
        audit = json.loads(audit_path.read_text())
        assert audit['status'] == 'preflight_complete'
        assert audit['hashes'] == hashes
        approval_path = OUTPUT / 'independent_admission.json'
        approval = json.loads(approval_path.read_text())
        assert approval['approved'] is True
        assert approval['preflight_audit_sha256'] == sha256(audit_path)
        audit.update(pid=os.getpid(), admission=approval, admission_sha256=sha256(approval_path))

    env = dict(os.environ, PYTHONPATH=f'{ROOT}:{ROOT}/tools:{ROOT}/tests',
               CUDA_VISIBLE_DEVICES='0', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')

    def verify():
        assert all(sha256(p) == h for p, h in hashes.items()), 'Frozen inputs changed'

    def save():
        audit_path.write_text(json.dumps(audit, indent=2, allow_nan=False))

    def run(arguments, log):
        verify()
        with Path(log).open('x') as stream:
            child = subprocess.Popen([sys.executable, '-u'] + arguments, env=env,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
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
        audit['child_pid'] = None
        save()
        if code:
            raise subprocess.CalledProcessError(code, arguments)
        verify()

    save()
    try:
        if args.phase == 'preflight':
            run(['-m', 'py_compile'] + [p for p in hashes if p.endswith('.py')], OUTPUT / 'compile.log')
            run(['-m', 'unittest', 'test_common_geometry_head', 'test_common_geometry_smoke',
                 'test_loo_common_geometry_comparison', 'test_loo_common_geometry_runner',
                 'test_ood450_loo_source_groups',
                 'test_ood450_loo_gradient_guard', '-q'], OUTPUT / 'tests.log')
        for index, task in enumerate(tasks):
            work = Path(task['work_dir'])
            work.mkdir(parents=True, exist_ok=True)
            smoke_dir = work / 'smoke'
            if args.phase == 'preflight':
                record = dict(task, status='smoke', smoke_dir=str(smoke_dir))
                audit['runs'].append(record)
                save()
                run(['tools/smoke_common_geometry.py', task['config'], '--work-dir', str(smoke_dir)],
                    work / 'smoke_launcher.log')
                smoke = json.loads((smoke_dir / 'smoke_results.json').read_text())
                reference = json.loads((REFERENCE / f'{task["fold"]}_S/finalrunner_smoke/smoke_results.json').read_text())
                record.update(status='smoke_passed', first_loss_differences=check_smoke(smoke, reference),
                              smoke_sha256=sha256(smoke_dir / 'smoke_results.json'))
                save()
            else:
                record = audit['runs'][index]
                assert record['status'] == 'smoke_passed' and record['config'] == task['config']
                assert sha256(smoke_dir / 'smoke_results.json') == record['smoke_sha256']
                assert not (work / 'launcher.log').exists()
                record['status'] = audit['status'] = 'training'
                save()
                run(['tools/train_with_stage_export.py', task['config'], '--seed', '3407',
                     '--deterministic', '--gpu-id', '0'], work / 'launcher.log')
                count = task['iterations'] - 500
                assert f'uniform average of {count}' in (work / 'launcher.log').read_text()
                assert not list(work.rglob('*.pth'))
                record['status'] = audit['status'] = 'evaluating'
                save()
                run(['tools/evaluate_ood450_loo.py', '--manifest', str(work / 'validation_export.json'),
                     '--held-group', task['fold'], '--output-prefix', str(work / 'heldout_evaluation')],
                    work / 'evaluation.log')
                record.update(status='completed', polyak_iterates=count)
                save()
        if args.phase == 'train':
            run(['tools/compare_loo_common_geometry.py', '--candidate-root', str(OUTPUT)],
                OUTPUT / 'comparison.log')
        verify()
        audit.update(status='preflight_complete' if args.phase == 'preflight' else 'completed',
                     finished_at=datetime.now().astimezone().isoformat())
        save()
        print(audit['status'], flush=True)
    except BaseException as exc:
        audit.update(status='failed', error=repr(exc), failed_at=datetime.now().astimezone().isoformat())
        save()
        raise


if __name__ == '__main__':
    main()

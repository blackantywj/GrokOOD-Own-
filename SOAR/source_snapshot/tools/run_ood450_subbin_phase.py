"""One fixed structural trial: tests, fresh smoke, fresh epoch, full OOD report."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from mmcv import Config
from run_fixed_prototype_experiment import ROOT, sha256
from run_prototype_bilinear_readout import REFERENCE, config_differences


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--resume-after-preflight', action='store_true')
    args = parser.parse_args()
    config = (ROOT/args.config).resolve()
    reference, cfg = [Config.fromfile(str(p)) for p in (REFERENCE, config)]
    differences = config_differences(reference._cfg_dict.to_dict(), cfg._cfg_dict.to_dict())
    assert {r['path'] for r in differences} == {
        '.work_dir', '.custom_imports.imports', '.model.roi_head.type',
        '.model.roi_head.bbox_head.type'}, differences
    head = cfg.model.roi_head.bbox_head
    assert cfg.model.roi_head.type == 'PrototypeSubbinPhaseRoIHead'
    assert head.type == 'PrototypeSubbinPhaseBBoxHead'
    assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
    assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
    assert cfg.model.backbone.lora_r == 0 and not cfg.model.backbone.freeze_backbone
    assert cfg.model.text_encoder.freeze and cfg.model.text_encoder.r == 0
    assert cfg.data.samples_per_gpu == 4 and cfg.runner.max_epochs == 1
    assert cfg.checkpoint_config is None and cfg.optimizer.lr == 1e-5
    old = json.loads((Path(reference.work_dir)/'protocol_audit.json').read_text())
    assert old['status'] == 'completed'
    checks = {p: sha256(Path(p)) == h for p, h in old['hashes'].items()}
    assert all(checks.values()), {p:v for p,v in checks.items() if not v}
    files = ['mmdet/models/SLIP_RS/prototype_subbin_phase_head.py',
        'sliprs_configs/slip-rs_convnext-l_vehicle_freight_ood450_subbinphase_polyak_e1_20261009.py',
        'tools/run_ood450_subbin_phase.py', 'tools/ood450_subbin_observability.py',
        'tests/test_ood450_subbin_observability.py', 'tools/smoke_ood450_subbin_phase.py',
        'tests/test_ood450_subbin_phase.py', 'tools/train_with_stage_export.py',
        'tools/train_with_proposal_export.py', 'tools/train_with_validation_export.py',
        'tools/compare_vehicle_subtypes.py', 'tools/diagnose_detection_stages.py',
        'tools/diagnose_prototype_predictions.py', 'tools/smoke_prototype_even_readout.py',
        'tools/analyze_common_private_subtypes.py']
    paths = [Path(p) for p in old['hashes']]+[config]+[ROOT/f for f in files]
    hashes = {str(p):sha256(p) for p in paths}
    output = Path(cfg.work_dir)
    output.mkdir(parents=True, exist_ok=True)
    audit_path = output/'protocol_audit.json'
    if args.resume_after_preflight:
        previous = json.loads(audit_path.read_text())
        assert previous['status'] == 'preflight_complete', previous['status']
        assert previous['hashes'] == hashes, 'Preflight source/input changed'
        assert not list(output.glob('*.log.json')), 'Training already started'
    else:
        assert not audit_path.exists() and not list(output.glob('*.log.json')), 'Refusing overwrite'
    audit = dict(status='testing', started_at=datetime.now().astimezone().isoformat(),
        pid=os.getpid(), seed=3407, deterministic=True, checkpoint_saving=False,
        target='AP1500 > .450 AND freight_car isolated AP > best28 .13104917266128568, then repeat',
        reference_manifest=str(Path(reference.work_dir)/'validation_export.json'),
        differences=differences, hashes=hashes, historical_hash_checks=checks,
        method='Same-box sub-bin Haar phase via zero-initialized 1x1 private input adapter')

    if args.resume_after_preflight:
        audit = previous
        audit.update(pid=os.getpid(), resumed_at=datetime.now().astimezone().isoformat())

    def save():
        audit_path.write_text(json.dumps(audit, indent=2))

    save()
    env = dict(os.environ, PYTHONPATH=f'{ROOT}:{ROOT}/tools:{ROOT}/tests', CUDA_VISIBLE_DEVICES='0',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')

    def run(arguments, logfile):
        with logfile.open('x') as log:
            child = subprocess.Popen([sys.executable, '-u']+arguments, env=env,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            audit['child_pid'] = child.pid
            audit['child_command'] = arguments
            save()
            try:
                code = child.wait()
            except BaseException:
                # Only terminate the process group created by THIS driver;
                # never use a broad pkill or treat a wait timeout as death.
                if child.poll() is None:
                    try:
                        os.killpg(child.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(child.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        child.wait()
                audit['child_pid'] = None
                save()
                raise
            if code:
                raise subprocess.CalledProcessError(code, arguments)
        audit['child_pid'] = None
        save()

    try:
        smoke = output/'smoke'
        if not args.resume_after_preflight:
            run(['-m', 'py_compile']+files+[str(config)], output/'compile.log')
            run(['-m', 'unittest', 'test_ood450_subbin_phase', 'test_ood450_subbin_observability', 'test_prototype_even_readout',
                 'test_spatial_intraorth_loss_routing', 'test_detector_error_coco_matching', '-q'], output/'tests.log')
            audit['status'] = 'smoke_running'; save()
            smoke.mkdir()
            run(['tools/smoke_ood450_subbin_phase.py', str(config), '--work-dir', str(smoke)], smoke/'launcher.log')
        checked = json.loads((smoke/'smoke_results.json').read_text())
        assert checked['status'] == 'passed' and checked['iterations'] == 10
        assert checked['actual_intraorth_gradient_route_verified'] and checked['actual_subbin_gradient_verified']
        assert all(sha256(Path(p)) == h for p, h in hashes.items())
        observations = json.loads((smoke/'train_observability.json').read_text())
        assert any(r['nonredundant_above_numeric_error'] for r in observations['records'])
        if not args.resume_after_preflight:
            audit['status'] = 'preflight_complete'; save()
            print('Preflight passed. Review artifacts before explicit --resume-after-preflight.', flush=True)
            return
        audit['status'] = 'training'; save()
        print('Tests and 10 GPU iterations passed. Starting fresh-initialization one-epoch training.', flush=True)
        run(['tools/train_with_stage_export.py', str(config), '--seed', '3407',
             '--deterministic', '--gpu-id', '0'], output/'launcher.log')
        manifest = output/'validation_export.json'
        export = json.loads(manifest.read_text())
        stages = json.loads((output/'validation_stages_export.json').read_text())
        assert export['original_evaluator_called'] and stages['images'] == export['images'] == 1503
        assert stages['retained_boxes_exactly_match_original_predictions']
        assert sha256(Path(export['predictions'])) == export['sha256']
        assert sha256(Path(stages['stages'])) == stages['sha256']
        logs = sorted(output.glob('*.log.json'))
        rows = [json.loads(line) for line in logs[-1].read_text().splitlines() if line.strip()]
        vals = [row for row in rows if 'bbox_mAP' in row]
        assert len(vals) == 1 and vals[0]['epoch'] == 1
        assert export['original_metrics']['bbox_mAP'] == vals[0]['bbox_mAP']
        # Interval log scalars are window averages (e.g.925.5), NOT the
        # terminal number of averaged iterates. Check the hook's final event.
        assert 'uniform average of 988' in (output/'launcher.log').read_text()
        assert not list(output.rglob('*.pth'))
        audit['status'] = 'evaluating_subtypes'; save()
        stamp = datetime.now().astimezone().strftime('%Y%m%d_%H%M%S')
        prefix = ROOT/'dataset_stats'/('ood450_subbinphase_'+stamp)
        ref_manifest = Path(reference.work_dir)/'validation_export.json'
        run(['tools/compare_vehicle_subtypes.py', '--manifest', 'reference', str(ref_manifest),
            '--manifest', 'subbinphase', str(manifest), '--output-prefix', str(prefix)], output/'subtypes.log')
        run(['tools/diagnose_detection_stages.py', '--manifest', str(output/'validation_stages_export.json'),
             '--output-prefix', str(prefix)+'_stages'], output/'stages.log')
        # Exact AP1500 from saved predictions, NOT rounded logger metrics.
        from diagnose_prototype_predictions import evaluate_export
        actual = evaluate_export(manifest)
        control = evaluate_export(ref_manifest)
        subtypes = json.loads(prefix.with_suffix('.json').read_text())
        a = subtypes['arms']['subbinphase']['metrics']['freight_car']
        b = subtypes['arms']['reference']['metrics']['freight_car']
        passed = actual['ap1500_unrounded'] > .450 and a['map'] > b['map']
        checks = {p:sha256(Path(p)) == h for p,h in hashes.items()}
        assert all(checks.values()), 'Audited source/input changed during run'
        result = dict(reference={k:v for k,v in control.items() if k != 'records'},
            method={k:v for k,v in actual.items() if k != 'records'},
            freight_reference=b, freight_method=a, candidate_target_reached=passed,
            replication_pending=passed, source_hash_checks=checks,
            subtype_report=str(prefix.with_suffix('.md')),
            stages_report=str(prefix)+'_stages.md')
        (output/'completed.txt').write_text(json.dumps(vals[0], indent=2))
        (output/'comparison.json').write_text(json.dumps(result, indent=2))
        audit.update(status='completed', finished_at=datetime.now().astimezone().isoformat(),
                     report=str(prefix.with_suffix('.md'))); save()
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as exc:
        audit.update(status='failed', error=repr(exc), failed_at=datetime.now().astimezone().isoformat())
        save()
        raise


if __name__ == '__main__':
    main()


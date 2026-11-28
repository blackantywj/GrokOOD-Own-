"""Audited single experiment: tests -> fresh smoke -> fresh training/evaluation."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from mmcv import Config
from run_fixed_prototype_experiment import ROOT, sha256


def main():
    os.chdir(ROOT)
    ref_path = ROOT/'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protoevenreadout_polyak_e1_20260927.py'
    config = (Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else
              ROOT/'sliprs_configs/slip-rs_convnext-l_vehicle_freight_detectionquality_polyak_e1_20261002.py')
    ref, cfg = [Config.fromfile(str(p)) for p in (ref_path, config)]
    differences = []
    def compare(a, b, prefix=''):
        for key in sorted(set(a) | set(b)):
            x, y = a.get(key), b.get(key)
            path = prefix+'.'+key
            if isinstance(x, dict) and isinstance(y, dict): compare(x, y, path)
            elif x != y: differences.append(dict(path=path, reference=x, method=y))
    compare(ref._cfg_dict.to_dict(), cfg._cfg_dict.to_dict())
    expected_differences = {
        '.custom_imports.imports', '.model.roi_head.type',
        '.model.roi_head.bbox_head.type', '.work_dir'}
    if 'validity_replace_cls' in cfg.model.roi_head.bbox_head:
        expected_differences.add('.model.roi_head.bbox_head.validity_replace_cls')
    if 'validity_detach_scores' in cfg.model.roi_head.bbox_head:
        expected_differences.add('.model.roi_head.bbox_head.validity_detach_scores')
    assert {d['path'] for d in differences} == expected_differences
    head = cfg.model.roi_head.bbox_head
    assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
    assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
    assert cfg.model.backbone.lora_r == 0 and not cfg.model.backbone.freeze_backbone
    assert cfg.model.text_encoder.freeze and cfg.model.text_encoder.r == 0
    assert cfg.checkpoint_config is None and cfg.data.samples_per_gpu == 4
    assert cfg.runner.max_epochs == 1 and cfg.optimizer.lr == 1e-5
    old_audit = json.loads((Path(ref.work_dir)/'protocol_audit.json').read_text())
    historical = {p: sha256(Path(p)) == digest for p, digest in old_audit['hashes'].items()}
    assert all(historical.values()), {p: ok for p, ok in historical.items() if not ok}
    output = Path(cfg.work_dir); output.mkdir(parents=True, exist_ok=True)
    audit_path = output/'protocol_audit.json'
    if audit_path.exists() or list(output.glob('*.log.json')):
        raise RuntimeError('Refusing to overwrite existing experiment')
    new_sources = [ROOT/p for p in (
        'mmdet/models/SLIP_RS/prototype_detection_quality_head.py',
        'tests/test_detection_quality.py', 'tools/smoke_detection_quality.py',
        'tests/test_quality_aux_isolation.py',
        'tools/run_detection_quality.py', 'tools/train_with_validation_export.py')]
    paths = list(dict.fromkeys([Path(p) for p in old_audit['hashes']] + new_sources + [config, ref_path]))
    hashes = {str(p): sha256(p) for p in paths}
    audit = dict(status='testing', started_at=datetime.now().astimezone().isoformat(),
        differences=differences, hashes=hashes, reference_hash_checks=historical,
        seed=3407, deterministic=True, checkpoint_saving=False,
        classification_change='Final decoded-box threshold-mean target; legacy BCE reduction; zero-init detached-regression-input residual',
        auxiliary_score_detached=head.get('validity_detach_scores', False),
        optimizer_trajectory_identical_claimed=False,
        reference_metric=json.loads((Path(ref.work_dir)/'completed.txt').read_text()))
    def save(): audit_path.write_text(json.dumps(audit, indent=2))
    save()
    env = dict(os.environ, PYTHONPATH=f'{ROOT}:{ROOT}/tools:{ROOT}/tests',
        CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def run(argv, log_path):
        with log_path.open('x') as log:
            subprocess.run([sys.executable, '-u'] + argv, env=env,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
    try:
        run(['-m', 'py_compile'] + [str(p) for p in new_sources + [config]], output/'compile.log')
        run(['-m', 'unittest', 'test_detection_quality', 'test_prototype_even_readout',
             'test_spatial_intraorth_loss_routing', 'test_quality_aux_isolation', '-q'], output/'tests.log')
        audit['status'] = 'smoke_running'; save()
        smoke = output/'smoke'; smoke.mkdir(exist_ok=True)
        run(['tools/smoke_detection_quality.py', str(config), '--work-dir', str(smoke)], smoke/'launcher.log')
        checked = json.loads((smoke/'smoke_results.json').read_text())
        assert checked['status'] == 'passed' and checked['iterations'] == 10
        audit['status'] = 'training'; save()
        print('SMOKE PASSED; starting fresh one-epoch training, seed 3407, deterministic.', flush=True)
        run(['tools/train_with_validation_export.py', str(config), '--seed', '3407',
             '--deterministic', '--gpu-id', '0'], output/'launcher.log')
        rows = [json.loads(s) for s in sorted(output.glob('*.log.json'))[-1].read_text().splitlines() if s.strip()]
        evaluations = [r for r in rows if 'bbox_mAP' in r]
        assert len(evaluations) == 1 and evaluations[0]['epoch'] == 1
        metric = evaluations[0]
        checks = {p: sha256(Path(p)) == h for p, h in hashes.items()}
        assert all(checks.values()) and not list(output.rglob('*.pth'))
        export = json.loads((output/'validation_export.json').read_text())
        assert export['original_evaluator_called'] and export['images'] == 1503
        assert sha256(Path(export['predictions'])) == export['sha256']
        result = dict(reference=audit['reference_metric'], method=metric,
            delta_logged_ap1500=metric['bbox_mAP']-audit['reference_metric']['bbox_mAP'],
            source_hash_checks=checks, note='Target >= .450 must be checked using unrounded AP1500, not AP100 copypaste')
        (output/'completed.txt').write_text(json.dumps(metric, indent=2))
        (output/'comparison.json').write_text(json.dumps(result, indent=2))
        audit.update(status='completed', finished_at=datetime.now().astimezone().isoformat()); save()
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as exc:
        audit.update(status='failed', error=repr(exc), failed_at=datetime.now().astimezone().isoformat()); save()
        raise


if __name__ == '__main__':
    main()

"""Strict unchanged-reference repeat, fixing only observation wrapper scope."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from mmcv import Config
from run_fixed_prototype_experiment import ROOT, sha256
from run_prototype_bilinear_readout import config_differences, REFERENCE


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(); parser.add_argument('config'); args = parser.parse_args()
    config = (ROOT / args.config).resolve()
    ref, cfg = [Config.fromfile(str(p)) for p in (REFERENCE, config)]
    differences = config_differences(ref._cfg_dict.to_dict(), cfg._cfg_dict.to_dict())
    assert {d['path'] for d in differences} == {'.work_dir', '.custom_imports.imports', '.custom_hooks'}
    assert cfg.model == ref.model and cfg.custom_hooks[:-1] == ref.custom_hooks
    assert cfg.custom_imports.imports[:-1] == ref.custom_imports.imports
    hook = cfg.custom_hooks[-1]
    assert hook.type == 'DetectorErrorObservationHook' and hook.source_config == str(REFERENCE)
    assert hook.get('diagnostic_images', 512) == 512
    assert cfg.checkpoint_config is None and cfg.runner.max_epochs == 1 and cfg.data.samples_per_gpu == 4
    selection = Path(hook.selection_report); sample = json.loads(selection.read_text())
    assert sample['split'] == 'train only' and sample['annotation'] == cfg.data.train.ann_file
    for p in (cfg.load_from, cfg.data.train.ann_file, cfg.model.roi_head.bbox_head.dosl_visual_axis_path):
        assert sample['hashes'][str(p)] == sha256(Path(p))
    previous = Path(ref.work_dir); old = json.loads((previous / 'protocol_audit.json').read_text())
    assert old['status'] == 'completed'
    assert all(sha256(Path(p)) == h for p, h in old['hashes'].items())
    files = ['tools/detector_error_observation.py', 'tools/train_with_detector_error_probe.py',
        'tools/train_with_detector_error_probe_v2.py', 'tools/smoke_detector_error_probe_v2.py',
        'tools/run_detector_error_probe_v2.py', 'tools/smoke_detector_error_probe.py',
        'tools/train_with_validation_export.py', 'tools/roi_geometry_observation.py',
        'tools/train_with_prototype_drift_probe.py', 'tools/smoke_prototype_even_readout.py',
        'tests/test_detector_error_entrypoint.py', 'tests/test_detector_error_observation.py',
        'tests/test_detector_error_coco_matching.py', 'tests/test_actual_detector_errors.py']
    parent = ROOT / 'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protoevenreadout_errorprobe_polyak_e1_20260927.py'
    paths = [Path(p) for p in old['hashes']] + [config, parent, selection] + [ROOT / p for p in files]
    hashes = {str(p): sha256(p) for p in paths}
    out = Path(cfg.work_dir); out.mkdir(parents=True, exist_ok=True)
    audit_path = out / 'protocol_audit.json'
    assert not audit_path.exists() and not list(out.glob('*.log.json')), 'Refusing overwrite'
    audit = dict(status='testing', started_at=datetime.now().astimezone().isoformat(),
        seed=3407, deterministic=True, checkpoint_saving=False, minimum_target_ap=.450,
        differences=differences, hashes=hashes,
        purpose='Unchanged best28 reference; final-only actual error feature observation',
        repaired_failure='No stage/proposal exporters installed around resized-coordinate final observation')
    def save():
        audit_path.write_text(json.dumps(audit, indent=2))
    save()
    env = dict(os.environ, PYTHONPATH=str(ROOT) + ':' + str(ROOT / 'tools') + ':' + str(ROOT / 'tests'),
        CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def run(arguments, log):
        with log.open('x') as stream:
            subprocess.run([sys.executable, '-u'] + arguments, env=env, stdout=stream,
                           stderr=subprocess.STDOUT, check=True)
    try:
        run(['-m', 'py_compile'] + files + [str(config)], out / 'compile.log')
        run(['-m', 'unittest', 'test_detector_error_entrypoint', 'test_detector_error_observation',
             'test_detector_error_coco_matching', 'test_actual_detector_errors',
             'test_roi_geometry_observation', '-q'], out / 'tests.log')
        audit['status'] = 'smoke_running'; save()
        smoke = out / 'smoke'; smoke.mkdir()
        run(['tools/smoke_detector_error_probe_v2.py', str(config), '--work-dir', str(smoke)], smoke / 'launcher.log')
        s = json.loads((smoke / 'smoke_results.json').read_text())
        o = json.loads((smoke / 'observer_smoke_checks.json').read_text())
        assert s['status'] == o['status'] == 'passed' and s['iterations'] == 10
        assert o['model_rng_and_state_restored'] and o['original_nms_exact']
        audit['status'] = 'training'; save()
        print('Same-wrapper GPU smoke passed; starting one unchanged reference epoch.', flush=True)
        run(['tools/train_with_detector_error_probe_v2.py', str(config), '--seed', '3407',
             '--deterministic', '--gpu-id', '0'], out / 'launcher.log')
        rows = [json.loads(s) for f in out.glob('*.log.json') for s in f.read_text().splitlines() if s]
        values = [r for r in rows if 'bbox_mAP' in r]
        assert len(values) == 1 and values[0]['epoch'] == 1
        report = json.loads((out / 'detector_error_report.json').read_text())
        source = json.loads(Path(report['json']).read_text())
        assert source['images'] == 512 and source['gt'] == 4633 and source['polyak_count'] == 988
        assert source['feature_cache_sha256'] == sha256(Path(source['feature_cache']))
        export = json.loads((out / 'validation_export.json').read_text())
        assert export['images'] == 1503 and export['original_evaluator_called']
        assert export['sha256'] == sha256(Path(export['predictions']))
        checks = {p: sha256(Path(p)) == h for p, h in hashes.items()}
        assert all(checks.values()) and not list(out.rglob('*.pth'))
        result = dict(method=values[0], reference=json.loads((previous / 'completed.txt').read_text()),
            report=report, source_hash_checks=checks, scope='Observation only; not a new architecture')
        (out / 'comparison.json').write_text(json.dumps(result, indent=2))
        (out / 'completed.txt').write_text(json.dumps(values[0], indent=2))
        audit.update(status='completed', finished_at=datetime.now().astimezone().isoformat()); save()
        print(json.dumps(result, indent=2), flush=True)
    except BaseException as exc:
        audit.update(status='failed', error=repr(exc)); save(); raise


if __name__ == '__main__':
    main()

"""One unchanged best28 epoch followed by a train-only fitted calibration."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from mmcv import Config
from run_fixed_prototype_experiment import ROOT, sha256
from run_prototype_bilinear_readout import REFERENCE, config_differences


def main():
    os.chdir(ROOT)
    config = (ROOT / sys.argv[1]).resolve()
    ref, cfg = [Config.fromfile(str(p)) for p in (REFERENCE, config)]
    differences = config_differences(ref._cfg_dict.to_dict(), cfg._cfg_dict.to_dict())
    assert {d['path'] for d in differences} == {'.work_dir', '.custom_imports.imports', '.custom_hooks'}
    assert cfg.model == ref.model and cfg.custom_hooks[:-1] == ref.custom_hooks
    assert cfg.custom_imports.imports[:-1] == ref.custom_imports.imports
    hook = cfg.custom_hooks[-1]
    assert hook.type == 'FinalPrototypeCalibrationHook' and hook.source_config == str(REFERENCE)
    assert cfg.checkpoint_config is None and cfg.runner.max_epochs == 1 and cfg.data.samples_per_gpu == 4
    head = cfg.model.roi_head.bbox_head
    assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
    assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
    assert cfg.model.backbone.lora_r == 0 and not cfg.model.backbone.freeze_backbone
    assert cfg.model.text_encoder.freeze and cfg.model.text_encoder.r == 0
    previous = Path(ref.work_dir); old = json.loads((previous / 'protocol_audit.json').read_text())
    assert old['status'] == 'completed' and all(sha256(Path(p)) == h for p,h in old['hashes'].items())
    selection = Path(hook.selection_report); sample = json.loads(selection.read_text())
    assert sample['split'] == 'train only' and sample['annotation'] == cfg.data.train.ann_file
    for p in (cfg.load_from, cfg.data.train.ann_file, head.dosl_visual_axis_path):
        assert sha256(Path(p)) == sample['hashes'][str(p)]
    files = ['tools/final_prototype_calibration.py', 'tools/run_final_calibration.py',
        'tools/smoke_final_calibration.py', 'tools/train_with_final_calibration.py',
        'tests/test_final_prototype_calibration.py', 'tools/probe_matched_mixture_objective.py',
        'tests/test_matched_mixture_objective.py', 'tools/probe_multimodal_private_prototypes.py',
        'tests/test_multimodal_private_prototypes.py', 'tools/probe_multimodal_seen_preservation.py',
        'tools/probe_spatial_boundary_evidence.py', 'tools/probe_loso_prototype_evidence.py',
        'tools/probe_private_proposal_ranking.py', 'tools/probe_private_background_evidence.py',
        'tools/train_with_detector_error_probe.py', 'tools/train_with_prototype_drift_probe.py',
        'tools/roi_geometry_observation.py', 'tools/detector_error_observation.py',
        'tools/train_with_validation_export.py', 'tools/smoke_prototype_even_readout.py']
    hashes = {str(p):sha256(p) for p in [Path(p) for p in old['hashes']] + [ROOT / f for f in files] + [config, selection]}
    out = Path(cfg.work_dir); out.mkdir(parents=True, exist_ok=True); path = out / 'protocol_audit.json'
    assert not path.exists(), 'Refusing overwrite'
    audit = dict(status='testing', started_at=datetime.now().astimezone().isoformat(), hashes=hashes,
        differences=differences, seed=3407, deterministic=True, checkpoint_saving=False, minimum_target_ap=.450,
        method='Final-Polyak train-only three-parameter convex prototype calibration',
        base_training_unchanged=True, inference_protocol_unchanged=False,
        extra_learning='Fresh final-model training-bank collection and convex coefficient fit',
        comparison='Raw/corrected scores from same weights AND same forward; threshold/NMS before correction')
    def save(): path.write_text(json.dumps(audit, indent=2))
    save()
    env = dict(os.environ, PYTHONPATH=f'{ROOT}:{ROOT}/tools:{ROOT}/tests', CUDA_VISIBLE_DEVICES='0',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def run(argv, log):
        with log.open('x') as stream:
            subprocess.run([sys.executable, '-u'] + argv, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    try:
        run(['-m', 'py_compile'] + files + [str(config)], out / 'compile.log')
        run(['-m', 'unittest', 'test_final_prototype_calibration', 'test_matched_mixture_objective',
            'test_multimodal_private_prototypes', 'test_detector_error_observation',
            'test_detector_error_coco_matching', 'test_prototype_even_readout', '-q'], out / 'tests.log')
        audit['status'] = 'smoke_running'; save(); smoke = out / 'smoke'; smoke.mkdir()
        run(['tools/smoke_final_calibration.py', str(config), '--work-dir', str(smoke)], smoke / 'launcher.log')
        check = json.loads((smoke / 'smoke_results.json').read_text())
        extra = json.loads((smoke / 'calibration_smoke_checks.json').read_text())
        assert check['status'] == extra['status'] == 'passed' and check['iterations'] == 10
        audit['status'] = 'training'; save(); print('Ten GPU iterations and paired calibration passed; starting one epoch.', flush=True)
        run(['tools/train_with_final_calibration.py', str(config), '--seed', '3407', '--deterministic', '--gpu-id', '0'], out / 'launcher.log')
        paired = json.loads((out / 'paired_calibration_results.json').read_text())
        assert paired['fit']['images'] == 512 and paired['fit']['gt'] == 4633
        for name in ('paired_raw', 'paired_calibrated'):
            export = json.loads((out / name / 'validation_export.json').read_text())
            assert export['images'] == 1503 and export['original_evaluator_called']
            assert sha256(Path(export['predictions'])) == export['sha256']
        checks = {p:sha256(Path(p)) == h for p,h in hashes.items()}
        assert all(checks.values()) and not list(out.rglob('*.pth'))
        result = dict(paired=paired['metrics'], historical=json.loads((previous / 'completed.txt').read_text()), source_hash_checks=checks)
        (out / 'completed.txt').write_text(json.dumps(result, indent=2))
        audit.update(status='completed', finished_at=datetime.now().astimezone().isoformat()); save()
        print(json.dumps(result['paired'], indent=2), flush=True)
    except BaseException as error:
        audit.update(status='failed', error=repr(error)); save(); raise


if __name__ == '__main__': main()

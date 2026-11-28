"""One preregistered three-parameter prototype-mixture experiment."""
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
    config = (ROOT/sys.argv[1]).resolve(); ref, cfg = [Config.fromfile(str(p)) for p in (REFERENCE, config)]
    differences = config_differences(ref._cfg_dict.to_dict(), cfg._cfg_dict.to_dict())
    assert {d['path'] for d in differences} == {'.custom_imports.imports', '.model.roi_head.type',
        '.model.roi_head.bbox_head.type', '.custom_hooks', '.work_dir'}
    assert cfg.custom_hooks[:-1] == ref.custom_hooks
    head = cfg.model.roi_head.bbox_head
    assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
    assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
    assert cfg.model.backbone.lora_r == 0 and not cfg.model.backbone.freeze_backbone
    assert cfg.model.text_encoder.freeze and cfg.model.text_encoder.r == 0
    assert cfg.checkpoint_config is None and cfg.data.samples_per_gpu == 4
    assert cfg.runner.max_epochs == 1 and cfg.optimizer.lr == 1e-5
    old = json.loads((Path(ref.work_dir)/'protocol_audit.json').read_text())
    assert old['status'] == 'completed'
    assert all(sha256(Path(p)) == h for p,h in old['hashes'].items())
    selection = Path(cfg.custom_hooks[-1].selection_report); sample = json.loads(selection.read_text())
    assert sample['split'] == 'train only' and sample['annotation'] == cfg.data.train.ann_file
    for p in (cfg.load_from, cfg.data.train.ann_file, head.dosl_visual_axis_path):
        assert sha256(Path(p)) == sample['hashes'][str(p)]
    files = ['mmdet/models/SLIP_RS/prototype_mixture_readout_head.py', 'tools/mixture_prototype_bank_hook.py',
        'tools/smoke_mixture_readout.py','tools/run_mixture_readout.py','tests/test_prototype_mixture_readout.py',
        'tools/probe_multimodal_private_prototypes.py','tools/probe_spatial_boundary_evidence.py',
        'tools/train_with_detector_error_probe.py','tools/train_with_prototype_drift_probe.py',
        'tools/detector_error_observation.py','tools/roi_geometry_observation.py',
        'tools/train_with_validation_export.py','tools/probe_private_proposal_ranking.py',
        'tools/probe_loso_prototype_evidence.py']
    hashes = {str(p):sha256(p) for p in [Path(p) for p in old['hashes']] +
              [ROOT/p for p in files] + [config, selection]}
    out = Path(cfg.work_dir); out.mkdir(parents=True, exist_ok=True); audit_path = out/'protocol_audit.json'
    assert not audit_path.exists(), 'Refusing overwrite'
    audit = dict(status='testing', started_at=datetime.now().astimezone().isoformat(), hashes=hashes,
        differences=differences, seed=3407, deterministic=True, checkpoint_saving=False,
        minimum_target_ap=.450, method='Three-parameter detached private multimodal score residual',
        bank='Fresh current-model train detections initially and at inherited warmup500; never prior trained cache',
        optimizer_trajectory_identical_claimed=False)
    def save(): audit_path.write_text(json.dumps(audit, indent=2))
    save()
    env = dict(os.environ, PYTHONPATH=f'{ROOT}:{ROOT}/tools:{ROOT}/tests', CUDA_VISIBLE_DEVICES='0',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def run(argv, log):
        with log.open('x') as stream:
            subprocess.run([sys.executable, '-u']+argv, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    try:
        run(['-m','py_compile']+files+[str(config)], out/'compile.log')
        run(['-m','unittest','test_prototype_mixture_readout','test_multimodal_private_prototypes',
             'test_detector_error_observation','test_detector_error_coco_matching','test_prototype_even_readout',
             'test_spatial_boundary_evidence','-q'], out/'tests.log')
        audit['status'] = 'smoke_running'; save(); smoke = out/'smoke'; smoke.mkdir()
        run(['tools/smoke_mixture_readout.py',str(config),'--work-dir',str(smoke)], smoke/'launcher.log')
        check = json.loads((smoke/'smoke_results.json').read_text())
        assert check['status'] == 'passed' and check['iterations'] == 10
        assert check['con_intraorth_route_unchanged'] and check['refresh_preserves_parameters_and_axis']
        audit['status'] = 'training'; save(); print('GPU smoke passed; starting one strict epoch.', flush=True)
        run(['tools/train_with_validation_export.py',str(config),'--seed','3407','--deterministic','--gpu-id','0'], out/'launcher.log')
        rows = [json.loads(s) for p in out.glob('*.log.json') for s in p.read_text().splitlines() if s]
        metrics = [r for r in rows if 'bbox_mAP' in r]; assert len(metrics)==1 and metrics[0]['epoch']==1
        for phase in ('initial','warmup_end'):
            bank = json.loads((out/(phase+'_mixture_bank.json')).read_text())
            assert bank['images']==512 and bank['gt']==4633 and bank['original_nms_exact']
        assert bank['revision']==2
        export = json.loads((out/'validation_export.json').read_text())
        assert export['images']==1503 and export['original_evaluator_called']
        assert sha256(Path(export['predictions']))==export['sha256']
        checks = {p:sha256(Path(p))==h for p,h in hashes.items()}
        assert all(checks.values()) and not list(out.rglob('*.pth'))
        (out/'completed.txt').write_text(json.dumps(metrics[0], indent=2))
        (out/'comparison.json').write_text(json.dumps(dict(method=metrics[0],
            reference=json.loads((Path(ref.work_dir)/'completed.txt').read_text()), source_hash_checks=checks), indent=2))
        audit.update(status='completed', finished_at=datetime.now().astimezone().isoformat()); save()
        print(json.dumps(metrics[0], indent=2), flush=True)
    except BaseException as error:
        audit.update(status='failed', error=repr(error)); save(); raise


if __name__ == '__main__': main()

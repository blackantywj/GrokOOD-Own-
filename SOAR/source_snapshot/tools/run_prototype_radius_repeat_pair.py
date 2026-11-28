"""Repeat exactly the matched control and radius method, retaining val output.

No search, automatic retries, or continuation epochs. Each subprocess loads
the original initialization and runs seed 3407, deterministic, one epoch.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
from mmcv import Config
from run_fixed_prototype_experiment import ROOT, sha256


ARMS = ('protosplit_control', 'protoradius')


def main():
    os.chdir(ROOT)
    pair = ROOT/'work_dirs/sliprs_l_vehicle_freight_protoradius_repeat_pair_20260926'
    pair.mkdir(parents=True, exist_ok=True)
    audit_path = pair/'protocol_audit.json'
    if audit_path.exists():
        raise RuntimeError('Refusing to repeat or overwrite an existing audited pair')
    dependencies = [ROOT/name for name in (
        'tools/run_prototype_radius_repeat_pair.py', 'tools/run_fixed_prototype_experiment.py',
        'tools/train_with_validation_export.py', 'tests/test_validation_export.py',
        'tools/train.py', 'mmdet/apis/train.py',
        'mmdet/models/SLIP_RS/prototype_radius_head.py',
        'mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py',
        'mmdet/models/SLIP_RS/slip_rs_roi_head.py', 'mmdet/models/SLIP_RS/slip_rs.py',
        'mmdet/models/roi_heads/roi_extractors/single_level_roi_extractor.py',
        'mmdet/datasets/rs_dataset.py', 'mmdet/core/hook/polyak_average_hook.py')]
    plans = []
    for name in ARMS:
        root_name = f'slip-rs_convnext-l_vehicle_freight_{name}_polyak_e1_20260926.py'
        repeat_name = f'slip-rs_convnext-l_vehicle_freight_{name}_repeat1_polyak_e1_20260926.py'
        source, config = [ROOT/'sliprs_configs'/v for v in (root_name, repeat_name)]
        original, repeat = [Config.fromfile(str(p)) for p in (source, config)]
        left, right = original._cfg_dict.to_dict(), repeat._cfg_dict.to_dict()
        old_work, new_work = left.pop('work_dir'), right.pop('work_dir')
        assert left == right, f'Non-output configuration difference in {name}'
        assert old_work != new_work
        output = Path(new_work)
        if output.exists() and (list(output.glob('*.log.json')) or
                                (output/'completed.txt').exists()):
            raise RuntimeError(f'Existing experiment found: {output}')
        old_run = Path(old_work)
        assert (old_run/'completed.txt').exists()
        if name == 'protoradius':
            smoke = json.loads((old_run/'smoke/smoke_results.json').read_text())
            assert smoke['status'] == 'passed'
        head = repeat.model.roi_head.bbox_head
        assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
        assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert repeat.model.backbone.lora_r == 0 and not repeat.model.backbone.freeze_backbone
        assert repeat.model.text_encoder.freeze and repeat.model.text_encoder.r == 0
        assert repeat.data.samples_per_gpu == 4 and repeat.runner.max_epochs == 1
        assert repeat.optimizer.lr == 1e-5 and repeat.checkpoint_config is None
        assert not repeat.get('resume_from')
        dependencies += [source, config, Path(repeat.load_from),
                         Path(head.dosl_visual_axis_path), Path(repeat.data.train.ann_file),
                         Path(repeat.data.val.ann_file)]
        plans.append(dict(name=name, config=str(config), work_dir=new_work,
            original_config=str(source), original_work_dir=old_work,
            differences=['work_dir'], original_metrics=json.loads(
                (old_run/'completed.txt').read_text())))
    hashes = {str(path): sha256(path) for path in dict.fromkeys(dependencies)}
    audit_path.write_text(json.dumps(dict(seed=3407, deterministic=True,
        status='running', plans=plans, hashes=hashes, checkpoint_saving=False,
        observation_only='Export original validation predictions before unchanged evaluation'), indent=2))
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='0',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    results = {}
    for plan in plans:
        output = Path(plan['work_dir'])
        output.mkdir(parents=True, exist_ok=True)
        (pair/'progress.json').write_text(json.dumps(dict(active=plan['name'], completed=list(results)), indent=2))
        print('Starting fixed repeat:', plan['name'], flush=True)
        with (output/'launcher.log').open('x') as log:
            subprocess.run([sys.executable, '-u', 'tools/train_with_validation_export.py',
                plan['config'], '--seed', '3407', '--deterministic', '--gpu-id', '0'],
                env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        logs = sorted(output.glob('*.log.json'), key=lambda p:p.stat().st_mtime_ns)
        rows = [json.loads(v) for v in logs[-1].read_text().splitlines() if v.strip()]
        evaluations = [v for v in rows if 'bbox_mAP' in v]
        assert len(evaluations) == 1 and evaluations[0]['epoch'] == 1
        metric = evaluations[0]
        exported = json.loads((output/'validation_export.json').read_text())
        assert exported['original_evaluator_called'] and exported['images'] == 1503
        assert exported['original_metrics']['bbox_mAP'] == metric['bbox_mAP']
        assert sha256(Path(exported['predictions'])) == exported['sha256']
        assert not list(output.glob('*.pth')), 'Unexpected checkpoint'
        checks = {name:sha256(Path(name)) == digest for name,digest in hashes.items()}
        assert all(checks.values()), 'Audited dependency changed during repeat'
        result = dict(metrics=metric, original_metrics=plan['original_metrics'],
            source_hash_checks=checks, predictions=exported['predictions'],
            export_manifest=str(output/'validation_export.json'),
            delta_vs_original=metric['bbox_mAP']-plan['original_metrics']['bbox_mAP'])
        results[plan['name']] = result
        (output/'completed.txt').write_text(json.dumps(metric, indent=2))
        (output/'repeat_comparison.json').write_text(json.dumps(result, indent=2))
        (pair/'results.json').write_text(json.dumps(results, indent=2))
        print('Completed:', plan['name'], metric['bbox_mAP'], flush=True)
    control, method = [results[name]['metrics'] for name in ARMS]
    summaries = [float(m['bbox_mAP_copypaste'].split()[0]) for m in (control, method)]
    results['repeat_delta'] = dict(logged_ap=method['bbox_mAP']-control['bbox_mAP'],
                                   summary_ap=summaries[1]-summaries[0])
    results['target_met_in_repeat'] = (method['bbox_mAP'] >= .445 and summaries[1] >= .445)
    (pair/'results.json').write_text(json.dumps(results, indent=2))
    (pair/'progress.json').write_text(json.dumps(dict(active=None, completed=list(ARMS)), indent=2))
    (pair/'completed.txt').write_text(json.dumps(results['repeat_delta'], indent=2))
    audit = json.loads(audit_path.read_text())
    audit['status'] = 'completed'
    audit_path.write_text(json.dumps(audit, indent=2))
    print('Paired repeat complete:', results['repeat_delta'], flush=True)


if __name__ == '__main__':
    main()

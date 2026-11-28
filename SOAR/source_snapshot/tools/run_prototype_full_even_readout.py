"""One fixed full-private magnitude readout experiment; no hyperparameter search."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from mmcv import Config
from run_fixed_prototype_experiment import ROOT, REFERENCE, sha256
from run_prototype_common_upstream import legacy_source_check


def config_differences(a,b,prefix=''):
    result = []
    for key in sorted(set(a)|set(b)):
        x,y = a.get(key),b.get(key)
        name = prefix+'.'+key
        if isinstance(x,dict) and isinstance(y,dict):
            result.extend(config_differences(x,y,name))
        elif x != y:
            result.append(dict(path=name,reference=x,method=y))
    return result


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    args = parser.parse_args()
    config = (ROOT/args.config).resolve()
    reference,method = [Config.fromfile(str(p)) for p in (REFERENCE,config)]
    differences = config_differences(reference._cfg_dict.to_dict(),method._cfg_dict.to_dict())
    assert {d['path'] for d in differences} == {'.work_dir','.custom_imports','.model.roi_head.bbox_head.type'}
    linear_config = ROOT/'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protocommonupstream_polyak_e1_20260927.py'
    linear = Config.fromfile(str(linear_config))
    assert {d['path'] for d in config_differences(linear._cfg_dict.to_dict(),method._cfg_dict.to_dict())} == {
        '.work_dir','.custom_imports.imports','.model.roi_head.bbox_head.type'}
    head = method.model.roi_head.bbox_head
    assert head.type == 'PrototypeFullEvenReadoutBBoxHead'
    assert (head.dosl_lambda_con,head.dosl_lambda_intraorth) == (.08,.10)
    assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
    assert method.model.backbone.lora_r == 0 and not method.model.backbone.freeze_backbone
    assert method.model.text_encoder.freeze and method.model.text_encoder.r == 0
    assert method.data.samples_per_gpu == 4 and method.runner.max_epochs == 1
    assert method.checkpoint_config is None and method.optimizer.lr == 1e-5
    staged = ROOT/'work_dirs/sliprs_l_vehicle_freight_protosplit_control_stagediag_polyak_e1_20260926'
    old = json.loads((staged/'protocol_audit.json').read_text())
    source = ROOT/'mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py'
    restored = legacy_source_check(source,old['hashes'][str(source)])
    cross = {p:sha256(Path(p))==h for p,h in old['hashes'].items() if p!=str(source)}
    assert all(cross.values())
    linear_dir = Path(linear.work_dir)
    assert json.loads((linear_dir/'protocol_audit.json').read_text())['status'] == 'completed'
    output = Path(method.work_dir)
    output.mkdir(parents=True,exist_ok=True)
    audit_path = output/'protocol_audit.json'
    if audit_path.exists() or list(output.glob('*.log.json')):
        raise RuntimeError('Refusing to overwrite or restart an existing experiment')
    paths = [config,REFERENCE,linear_config,source,Path(__file__).resolve(),Path(method.load_from),
             Path(head.dosl_visual_axis_path),Path(method.data.train.ann_file),Path(method.data.val.ann_file)]
    paths += [Path(p) for p in old['hashes']]
    paths += [ROOT/p for p in (
        'mmdet/models/SLIP_RS/prototype_dual_output_head.py',
        'mmdet/models/SLIP_RS/prototype_private_readout_head.py',
        'mmdet/models/SLIP_RS/prototype_common_upstream_head.py',
        'mmdet/models/SLIP_RS/prototype_full_even_readout_head.py',
        'tools/run_prototype_common_upstream.py','tools/smoke_prototype_common_upstream.py',
        'tools/smoke_prototype_full_even_readout.py','tools/smoke_private_readout_export.py',
        'tools/smoke_prototype_even_readout.py','tools/smoke_prototype_orbit.py',
        'tools/train_with_private_readout_export.py','tools/train_with_stage_export.py',
        'tests/test_private_readout_export.py','tests/test_prototype_full_even_readout.py',
        'tests/test_prototype_common_upstream.py','tests/test_prototype_private_readout.py',
        'tests/test_prototype_dual_output.py',
        'work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/smoke/smoke_results.json')]
    hashes = {str(p):sha256(p) for p in paths}
    audit = dict(status='smoke_running',started_at=datetime.now().astimezone().isoformat(),
        seed=3407,deterministic=True,differences=differences,hashes=hashes,
        unchanged_reference_hashes=cross,legacy_source_restores_archived_hash=restored,
        checkpoint_saving=False,minimum_target_ap=.448)
    audit_path.write_text(json.dumps(audit,indent=2))
    env = dict(os.environ,PYTHONPATH=str(ROOT),CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    try:
        smoke = output/'smoke'
        smoke.mkdir(exist_ok=True)
        with (smoke/'launcher.log').open('x') as log:
            subprocess.run([sys.executable,'-u','tools/smoke_prototype_full_even_readout.py',str(config),
                '--work-dir',str(smoke)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        checked = json.loads((smoke/'smoke_results.json').read_text())
        assert checked['status']=='passed' and checked['iterations']==10
        assert checked['actual_intraorth_gradient_route_verified'] and checked['upstream_intraorth']
        assert checked['records'][-1]['counterfactual_checked']
        audit['status'] = 'training'
        audit_path.write_text(json.dumps(audit,indent=2))
        print('Full-private magnitude readout smoke passed; starting one fixed epoch.',flush=True)
        with (output/'launcher.log').open('x') as log:
            subprocess.run([sys.executable,'-u','tools/train_with_private_readout_export.py',str(config),
                '--seed','3407','--deterministic','--gpu-id','0'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        rows = [json.loads(l) for f in output.glob('*.log.json') for l in f.read_text().splitlines() if l.strip()]
        val = [r for r in rows if 'bbox_mAP' in r]
        assert len(val)==1 and val[0]['epoch']==1
        metric = val[0]
        checks = {p:sha256(Path(p))==h for p,h in hashes.items()}
        assert all(checks.values())
        exported = json.loads((output/'validation_export.json').read_text())
        stages = json.loads((output/'validation_stages_export.json').read_text())
        cf = json.loads((output/'private_readout_counterfactual.json').read_text())
        assert exported['original_evaluator_called'] and exported['images']==stages['images']==cf['images']==1503
        assert stages['retained_boxes_exactly_match_original_predictions']
        assert exported['original_metrics']['bbox_mAP']==metric['bbox_mAP']==cf['factual_metrics']['bbox_mAP']
        assert all(cf[k] for k in ('private_readout_parameter_restored','bbox_predictions_identical',
                                  'original_pre_nms_scores_and_retained_boxes_exact'))
        assert exported['sha256']==sha256(Path(exported['predictions']))
        assert stages['sha256']==sha256(Path(stages['stages']))
        assert not list(output.rglob('*.pth'))
        ref = json.loads((staged/'completed.txt').read_text())
        linear_result = json.loads((linear_dir/'completed.txt').read_text())
        result = dict(reference=ref,method=metric,source_hash_checks=checks,
            delta_ap1500=metric['bbox_mAP']-ref['bbox_mAP'],matched_full_linear_control=linear_result,
            delta_ap1500_vs_linear=metric['bbox_mAP']-linear_result['bbox_mAP'],
            same_weights_readout_ablation=cf,prediction_manifest=str(output/'validation_export.json'),
            meets_numeric_target=metric['bbox_mAP']>=.448 and float(metric['bbox_mAP_copypaste'].split()[0])>=.448)
        (output/'comparison.json').write_text(json.dumps(result,indent=2))
        (output/'completed.txt').write_text(json.dumps(metric,indent=2))
        audit.update(status='completed',finished_at=datetime.now().astimezone().isoformat())
        audit_path.write_text(json.dumps(audit,indent=2))
        print(json.dumps(result,indent=2),flush=True)
    except BaseException as exc:
        audit.update(status='failed',error=repr(exc),failed_at=datetime.now().astimezone().isoformat())
        audit_path.write_text(json.dumps(audit,indent=2))
        raise


if __name__ == '__main__':
    main()

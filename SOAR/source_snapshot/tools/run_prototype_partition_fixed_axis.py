"""Single learned partition/anchor experiment, unchanged best28 hyperparameters."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from mmcv import Config
from run_fixed_prototype_experiment import ROOT,sha256
from run_prototype_bilinear_readout import config_differences,REFERENCE


def main():
    os.chdir(ROOT)
    parser=argparse.ArgumentParser()
    parser.add_argument('config')
    args=parser.parse_args()
    config=(ROOT/args.config).resolve()
    reference,method=[Config.fromfile(str(p)) for p in (REFERENCE,config)]
    differences=config_differences(reference._cfg_dict.to_dict(),method._cfg_dict.to_dict())
    assert {d['path'] for d in differences}=={'.work_dir','.custom_imports.imports','.model.roi_head.bbox_head.type'},differences
    head=method.model.roi_head.bbox_head
    assert head.type=='PrototypePartitionFixedAxisBBoxHead'
    assert (head.dosl_lambda_con,head.dosl_lambda_intraorth)==(.08,.10)
    assert head.dosl_intraorth_mode=='instance_topquality_frozenvisualaxis_margin'
    assert method.model.backbone.lora_r==0 and not method.model.backbone.freeze_backbone
    assert method.model.text_encoder.freeze and method.model.text_encoder.r==0
    assert method.data.samples_per_gpu==4 and method.runner.max_epochs==1
    assert method.checkpoint_config is None and method.optimizer.lr==1e-5
    previous=Path(reference.work_dir)
    old=json.loads((previous/'protocol_audit.json').read_text())
    assert old['status']=='completed'
    checks={p:sha256(Path(p))==h for p,h in old['hashes'].items()}
    assert all(checks.values()),'Prior reference dependency changed'
    adaptive_dir=ROOT/'work_dirs/sliprs_l_vehicle_freight_protoadaptivepartition_polyak_e1_20260927'
    adaptive_audit=json.loads((adaptive_dir/'protocol_audit.json').read_text())
    assert adaptive_audit['status']=='completed'
    checks.update({p:sha256(Path(p))==h for p,h in adaptive_audit['hashes'].items()})
    assert all(checks.values()),'Adaptive35 dependency changed'
    paths=[Path(p) for p in checks]+[config,Path(__file__).resolve()]
    paths += [ROOT/p for p in ('mmdet/models/SLIP_RS/prototype_partition_fixed_axis_head.py',
        'tests/test_prototype_partition_fixed_axis.py')]
    paths += [ROOT/p for p in ('mmdet/models/SLIP_RS/prototype_adaptive_partition_head.py',
        'tools/smoke_prototype_partition_fixed_axis.py','tools/train_with_fixed_axis_partition_export.py',
        'tests/test_prototype_adaptive_partition.py','tools/run_prototype_bilinear_readout.py',
        'mmdet/models/SLIP_RS/prototype_transport_head.py','tests/test_learned_partition_geometry.py')]
    hashes={str(p):sha256(p) for p in paths}
    output=Path(method.work_dir)
    output.mkdir(parents=True,exist_ok=True)
    audit_path=output/'protocol_audit.json'
    if audit_path.exists() or list(output.glob('*.log.json')):
        raise RuntimeError('Refusing to overwrite an experiment')
    audit=dict(status='smoke_running',started_at=datetime.now().astimezone().isoformat(),
        seed=3407,deterministic=True,checkpoint_saving=False,minimum_target_ap=.450,
        differences=differences,hashes=hashes,unchanged_reference_hashes=checks)
    def save():
        audit_path.write_text(json.dumps(audit,indent=2))
    save()
    env=dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT/'tools'),CUDA_VISIBLE_DEVICES='0',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def run(script,arguments,log):
        with log.open('x') as f:
            subprocess.run([sys.executable,'-u',script,str(config)]+arguments,
                env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    try:
        smoke=output/'smoke'
        smoke.mkdir(exist_ok=True)
        run('tools/smoke_prototype_partition_fixed_axis.py',['--work-dir',str(smoke)],smoke/'launcher.log')
        checked=json.loads((smoke/'smoke_results.json').read_text())
        assert checked['status']=='passed' and checked['iterations']==10
        assert any(r['partition_detector_grad_norm']>0 and r['partition_con_grad_norm']>0 for r in checked['records'])
        audit['status']='training'
        save()
        print('Fixed-axis partition smoke passed; starting the single fixed one-epoch experiment.',flush=True)
        run('tools/train_with_fixed_axis_partition_export.py',['--seed','3407','--deterministic','--gpu-id','0'],output/'launcher.log')
        rows=[json.loads(s) for p in output.glob('*.log.json') for s in p.read_text().splitlines() if s]
        vals=[r for r in rows if 'bbox_mAP' in r]
        assert len(vals)==1 and vals[0]['epoch']==1
        checks={p:sha256(Path(p))==h for p,h in hashes.items()}
        assert all(checks.values())
        exported=json.loads((output/'validation_export.json').read_text())
        stages=json.loads((output/'validation_stages_export.json').read_text())
        assert exported['original_evaluator_called'] and stages['images']==exported['images']==1503
        assert stages['retained_boxes_exactly_match_original_predictions']
        assert exported['sha256']==sha256(Path(exported['predictions']))
        assert stages['sha256']==sha256(Path(stages['stages']))
        assert not list(output.rglob('*.pth'))
        ablation=json.loads((output/'partition_counterfactual.json').read_text())
        assert ablation['images']==1503 and ablation['parameters_never_mutated']
        assert ablation['factual_pre_nms_and_nms_exact']
        assert ablation['intraorth_target_provenance']=='fixed original visual anchors; not partition prototypes'
        assert ablation['factual_metrics']['bbox_mAP']==vals[0]['bbox_mAP']
        previous_metrics=json.loads((previous/'completed.txt').read_text())
        result=dict(method=vals[0],reference=previous_metrics,source_hash_checks=checks,
            delta_vs_reference=vals[0]['bbox_mAP']-previous_metrics['bbox_mAP'],
            meets_numeric_target=vals[0]['bbox_mAP']>=.450,
            same_weights_partition_ablation=ablation)
        (output/'comparison.json').write_text(json.dumps(result,indent=2))
        (output/'completed.txt').write_text(json.dumps(vals[0],indent=2))
        audit.update(status='completed',finished_at=datetime.now().astimezone().isoformat())
        save()
        print(json.dumps(dict(method=vals[0],counterfactual=ablation['disabled_metrics'],
            hash_checks_passed=all(checks.values())),indent=2),flush=True)
    except BaseException as exc:
        audit.update(status='failed',error=repr(exc),failed_at=datetime.now().astimezone().isoformat())
        save()
        raise


if __name__=='__main__':
    main()

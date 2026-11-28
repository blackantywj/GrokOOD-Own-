"""One controlled moment-readout experiment; never overwrite or sweep."""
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
    assert {d['path'] for d in differences}=={'.work_dir','.custom_imports.imports','.model.roi_head.bbox_head.type','.model.roi_head.bbox_head.private_moment_bank_path'},differences
    head=method.model.roi_head.bbox_head
    assert head.type=='PrototypeMomentReadoutBBoxHead'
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
    assert all(checks.values()),'Reference dependencies changed'
    bank=Path(head.private_moment_bank_path)
    meta=json.loads(bank.with_suffix('.json').read_text())
    assert meta['stage']=='initial' and meta['split']=='train only'
    assert sha256(bank)==meta['sha256'] and sha256(Path(meta['source']))==meta['source_sha256']
    files=['mmdet/models/SLIP_RS/prototype_moment_readout_head.py','tests/test_prototype_moment_readout.py',
        'tools/build_private_moment_bank.py','tools/smoke_prototype_moment_readout.py',
        'tools/train_with_moment_export.py','tools/run_prototype_moment_readout.py']
    paths=[Path(p) for p in old['hashes']]+[config,bank,bank.with_suffix('.json'),Path(meta['source'])]+[ROOT/p for p in files]
    hashes={str(p):sha256(p) for p in paths}
    output=Path(method.work_dir)
    output.mkdir(parents=True,exist_ok=True)
    audit_path=output/'protocol_audit.json'
    assert not audit_path.exists() and not list(output.glob('*.log.json')),'Refusing to overwrite'
    audit=dict(status='testing',started_at=datetime.now().astimezone().isoformat(),seed=3407,
        deterministic=True,checkpoint_saving=False,minimum_target_ap=.450,
        differences=differences,hashes=hashes,unchanged_reference_hashes=checks)
    def save():
        audit_path.write_text(json.dumps(audit,indent=2))
    save()
    env=dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT/'tools')+':'+str(ROOT/'tests'),
        CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def run(arguments,log):
        with log.open('x') as stream:
            subprocess.run([sys.executable,'-u']+arguments,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        run(['-m','py_compile']+files,output/'compile.log')
        run(['-m','unittest','test_prototype_moment_readout','test_actual_private_transfer','test_residual_second_moment','-q'],output/'tests.log')
        audit['status']='smoke_running';save()
        smoke=output/'smoke';smoke.mkdir()
        run(['tools/smoke_prototype_moment_readout.py',str(config),'--work-dir',str(smoke)],smoke/'launcher.log')
        results=json.loads((smoke/'smoke_results.json').read_text())
        assert results['status']=='passed' and results['iterations']==10
        audit['status']='training';save()
        print('Moment smoke passed; starting one strict epoch.',flush=True)
        run(['tools/train_with_moment_export.py',str(config),'--seed','3407','--deterministic','--gpu-id','0'],output/'launcher.log')
        rows=[json.loads(s) for p in output.glob('*.log.json') for s in p.read_text().splitlines() if s]
        vals=[r for r in rows if 'bbox_mAP' in r]
        assert len(vals)==1 and vals[0]['epoch']==1
        checks={p:sha256(Path(p))==h for p,h in hashes.items()}
        assert all(checks.values())
        assert not list(output.rglob('*.pth'))
        manifest=json.loads((output/'validation_export.json').read_text())
        assert manifest['images']==1503 and manifest['original_evaluator_called']
        assert manifest['sha256']==sha256(Path(manifest['predictions']))
        ablation=json.loads((output/'moment_counterfactual.json').read_text())
        assert ablation['parameters_never_mutated'] and ablation['factual_pre_nms_and_nms_exact']
        previous_metrics=json.loads((previous/'completed.txt').read_text())
        result=dict(method=vals[0],reference=previous_metrics,source_hash_checks=checks,
            delta_vs_reference=vals[0]['bbox_mAP']-previous_metrics['bbox_mAP'],
            meets_numeric_target=vals[0]['bbox_mAP']>=.450,same_weights_ablation=ablation)
        (output/'comparison.json').write_text(json.dumps(result,indent=2))
        (output/'completed.txt').write_text(json.dumps(vals[0],indent=2))
        audit.update(status='completed',finished_at=datetime.now().astimezone().isoformat());save()
        print(json.dumps(result,indent=2),flush=True)
    except BaseException as exc:
        audit.update(status='failed',error=repr(exc),failed_at=datetime.now().astimezone().isoformat());save()
        raise


if __name__=='__main__':
    main()

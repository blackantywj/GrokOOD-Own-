"""Audited matched follow-up to anchor-only transport, one strict experiment."""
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
    config=ROOT/'sliprs_configs/slip-rs_convnext-l_vehicle_freight_pairedpartition_polyak_e1_20261009.py'
    axis_config=ROOT/'sliprs_configs/slip-rs_convnext-l_vehicle_freight_pairedaxis_polyak_e1_20261009.py'
    ref,axis,cfg=[Config.fromfile(str(p)) for p in (REFERENCE,axis_config,config)]
    differences=config_differences(ref._cfg_dict.to_dict(),cfg._cfg_dict.to_dict())
    assert {d['path'] for d in differences}=={'.custom_hooks','.custom_imports.imports','.work_dir'}
    assert cfg.custom_hooks[:-1]==ref.custom_hooks and cfg.model==ref.model
    expected=axis.custom_hooks[-1].copy();expected['type']='PairedPartitionTransportHook'
    assert cfg.custom_hooks[-1]==expected
    assert cfg.checkpoint_config is None and cfg.runner.max_epochs==1 and cfg.data.samples_per_gpu==4
    old=json.loads((Path(ref.work_dir)/'protocol_audit.json').read_text())
    previous=json.loads((Path(axis.work_dir)/'protocol_audit.json').read_text())
    assert old['status']==previous['status']=='completed'
    inherited=dict(old['hashes']);inherited.update(previous['hashes'])
    historical={p:sha256(Path(p))==h for p,h in inherited.items()}
    assert all(historical.values()),[p for p,v in historical.items() if not v]
    sources=[ROOT/p for p in ('tools/paired_partition_transport_hook.py',
        'tools/smoke_paired_partition_transport.py','tools/run_paired_partition_transport.py',
        'tests/test_paired_partition_transport.py')]
    paths=list(dict.fromkeys([Path(p) for p in inherited]+sources+[config,REFERENCE,axis_config]))
    hashes={str(p):sha256(p) for p in paths}
    output=Path(cfg.work_dir);output.mkdir(parents=True,exist_ok=True)
    audit_path=output/'protocol_audit.json'
    if audit_path.exists() or list(output.glob('*.log.json')):raise RuntimeError('Refusing overwrite')
    audit=dict(status='testing',started_at=datetime.now().astimezone().isoformat(),
        seed=3407,deterministic=True,checkpoint_saving=False,minimum_target_ap=.450,
        differences=differences,hashes=hashes,reference_hash_checks=historical,
        method='Paired transport at unchanged warmup500; synchronized rank4 common/rank3 private allocation; unchanged learned parameters and frozen scale')
    def save():audit_path.write_text(json.dumps(audit,indent=2))
    save()
    env=dict(os.environ,PYTHONPATH=f'{ROOT}:{ROOT}/tools:{ROOT}/tests',CUDA_VISIBLE_DEVICES='0',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def run(argv,path):
        with path.open('x') as log:
            subprocess.run([sys.executable,'-u']+argv,stdout=log,stderr=subprocess.STDOUT,env=env,check=True)
    try:
        run(['-m','py_compile']+[str(p) for p in sources+[config]],output/'compile.log')
        run(['-m','unittest','test_paired_partition_transport','test_paired_prototype_transport',
             'test_prototype_drift_probe','test_prototype_even_readout','test_spatial_intraorth_loss_routing','-q'],output/'tests.log')
        audit['status']='smoke_running';save()
        smoke=output/'smoke';smoke.mkdir(exist_ok=True)
        run(['tools/smoke_paired_partition_transport.py',str(config),'--work-dir',str(smoke)],smoke/'launcher.log')
        checked=json.loads((smoke/'smoke_results.json').read_text())
        assert checked['status']=='passed' and checked['coherent_refresh_smoke_verified']
        audit['status']='training';save()
        print('COHERENT PARTITION SMOKE PASSED; strict fresh one-epoch training.',flush=True)
        run(['tools/train_with_validation_export.py',str(config),'--seed','3407','--deterministic','--gpu-id','0'],output/'launcher.log')
        rows=[json.loads(s) for p in output.glob('*.log.json') for s in p.read_text().splitlines() if s.strip()]
        metrics=[r for r in rows if 'bbox_mAP' in r];assert len(metrics)==1 and metrics[0]['epoch']==1
        refresh=json.loads((output/'paired_transport_refresh.json').read_text())
        assert refresh['refresh_after_iteration']==500 and refresh['images']==512
        assert refresh['no_scale_reset'] and refresh['parameters_unchanged']
        assert abs(refresh['axis_common_plane_energy']-1)<1e-6
        meta=json.loads((output/'validation_export.json').read_text())
        assert meta['original_evaluator_called'] and meta['images']==1503
        assert sha256(Path(meta['predictions']))==meta['sha256']
        checks={p:sha256(Path(p))==h for p,h in hashes.items()}
        assert all(checks.values()) and not list(output.rglob('*.pth'))
        result=dict(reference=json.loads((Path(ref.work_dir)/'completed.txt').read_text()),
            axis_only=json.loads((Path(axis.work_dir)/'completed.txt').read_text()),
            method=metrics[0],refresh=refresh,source_hash_checks=checks)
        (output/'comparison.json').write_text(json.dumps(result,indent=2))
        (output/'completed.txt').write_text(json.dumps(metrics[0],indent=2))
        audit.update(status='completed',finished_at=datetime.now().astimezone().isoformat());save()
        print(json.dumps(result,indent=2),flush=True)
    except BaseException as exc:
        audit.update(status='failed',error=repr(exc),failed_at=datetime.now().astimezone().isoformat());save()
        raise


if __name__=='__main__':main()

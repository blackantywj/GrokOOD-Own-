"""One observation-only repeat of best28, smoke and protocol gates first."""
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
    assert {d['path'] for d in differences}=={'.work_dir','.custom_imports.imports','.custom_hooks'},differences
    assert method.custom_hooks[:-1]==reference.custom_hooks
    observer=method.custom_hooks[-1]
    assert observer.type=='RoIGeometryObservationHook' and observer.source_config==str(REFERENCE)
    assert method.custom_imports.imports[:-1]==reference.custom_imports.imports
    assert method.model==reference.model
    assert method.checkpoint_config is None and method.runner.max_epochs==1 and method.data.samples_per_gpu==4
    selection=Path(observer.selection_report)
    sample=json.loads(selection.read_text())
    assert sample['annotation']==method.data.train.ann_file and sample['split']=='train only'
    for p in (method.load_from,method.data.train.ann_file,method.model.roi_head.bbox_head.dosl_visual_axis_path):
        assert sample['hashes'][str(p)]==sha256(Path(p))
    previous=Path(reference.work_dir)
    old=json.loads((previous/'protocol_audit.json').read_text())
    checks={p:sha256(Path(p))==h for p,h in old['hashes'].items()}
    assert old['status']=='completed' and all(checks.values())
    paths=[Path(p) for p in old['hashes']]+[config,Path(__file__).resolve(),selection]
    paths += [ROOT/p for p in ('tools/train_with_roi_geometry_probe.py',
        'tools/smoke_roi_geometry_probe.py','tests/test_roi_geometry_observation.py',
        'tools/probe_loso_prototype_evidence.py','tools/probe_private_background_evidence.py',
        'tools/run_prototype_bilinear_readout.py')]
    paths += [ROOT/'tools/roi_geometry_observation.py',ROOT/'tools/train_with_prototype_drift_probe.py']
    hashes={str(p):sha256(p) for p in paths}
    output=Path(method.work_dir)
    output.mkdir(parents=True,exist_ok=True)
    audit_path=output/'protocol_audit.json'
    if audit_path.exists() or list(output.glob('*.log.json')):
        raise RuntimeError('Refusing to overwrite an experiment')
    audit=dict(status='smoke_running',started_at=datetime.now().astimezone().isoformat(),
        seed=3407,deterministic=True,checkpoint_saving=False,minimum_target_ap=.450,
        purpose='unchanged best28 repeat with train-only paired GT/proposal and raw branch observation',
        differences=differences,hashes=hashes)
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
        run('tools/smoke_roi_geometry_probe.py',['--work-dir',str(smoke)],smoke/'launcher.log')
        measured=json.loads((smoke/'smoke_results.json').read_text())
        observation=json.loads((smoke/'observer_smoke_checks.json').read_text())
        assert measured['status']==observation['status']=='passed' and measured['iterations']==10
        assert observation['initial_final_collected'] and observation['model_rng_and_state_restored']
        audit['status']='training'
        save()
        print('Observation smoke passed; launching unchanged reference repeat.',flush=True)
        run('tools/train_with_roi_geometry_probe.py',['--seed','3407','--deterministic','--gpu-id','0'],output/'launcher.log')
        rows=[json.loads(s) for f in output.glob('*.log.json') for s in f.read_text().splitlines() if s]
        vals=[r for r in rows if 'bbox_mAP' in r]
        assert len(vals)==1 and vals[0]['epoch']==1
        meta=json.loads((output/'validation_export.json').read_text())
        assert meta['original_evaluator_called'] and meta['images']==1503
        assert sha256(Path(meta['predictions']))==meta['sha256']
        report=json.loads((output/'roi_geometry_report.json').read_text())
        diagnostic=json.loads(Path(report['json']).read_text())
        assert diagnostic['images']==512 and diagnostic['polyak_count']==988
        assert not list(output.rglob('*.pth'))
        checks={p:sha256(Path(p))==h for p,h in hashes.items()}
        assert all(checks.values())
        result=dict(method=vals[0],reference=json.loads((previous/'completed.txt').read_text()),
                    roi_geometry_report=report,source_hash_checks=checks,
                    scope='Observation-only reference repeat; not a new improved architecture')
        (output/'comparison.json').write_text(json.dumps(result,indent=2))
        (output/'completed.txt').write_text(json.dumps(vals[0],indent=2))
        audit.update(status='completed',finished_at=datetime.now().astimezone().isoformat())
        save()
        print(json.dumps(result,indent=2),flush=True)
    except BaseException as exc:
        audit.update(status='failed',error=repr(exc),failed_at=datetime.now().astimezone().isoformat())
        save()
        raise


if __name__=='__main__':
    main()

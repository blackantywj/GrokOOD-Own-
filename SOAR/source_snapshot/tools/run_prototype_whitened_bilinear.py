"""One audited bilinear interaction experiment, smoke first, no checkpoint or sweep."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from mmcv import Config
from run_fixed_prototype_experiment import ROOT, sha256
REFERENCE=ROOT/'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protoevenreadout_polyak_e1_20260927.py'


def config_differences(a,b,prefix=''):
    result=[]
    for key in sorted(set(a)|set(b)):
        x,y=a.get(key),b.get(key)
        name=prefix+'.'+key
        if isinstance(x,dict) and isinstance(y,dict):
            result+=config_differences(x,y,name)
        elif x!=y:
            result.append(dict(path=name,reference=x,method=y))
    return result


def main():
    os.chdir(ROOT)
    parser=argparse.ArgumentParser()
    parser.add_argument('config')
    args=parser.parse_args()
    config=(ROOT/args.config).resolve()
    reference,method=[Config.fromfile(str(p)) for p in (REFERENCE,config)]
    differences=config_differences(reference._cfg_dict.to_dict(),method._cfg_dict.to_dict())
    assert {d['path'] for d in differences}=={'.work_dir','.custom_imports.imports','.model.roi_head.bbox_head.type','.model.roi_head.bbox_head.interaction_cache_report'}, differences
    head=method.model.roi_head.bbox_head
    assert head.type=='PrototypeWhitenedBilinearBBoxHead'
    assert (head.dosl_lambda_con,head.dosl_lambda_intraorth)==(.08,.10)
    assert head.dosl_intraorth_mode=='instance_topquality_frozenvisualaxis_margin'
    assert method.model.backbone.lora_r==0 and not method.model.backbone.freeze_backbone
    assert method.model.text_encoder.freeze and method.model.text_encoder.r==0
    assert method.data.samples_per_gpu==4 and method.runner.max_epochs==1
    assert method.checkpoint_config is None and method.optimizer.lr==1e-5
    previous=ROOT/'work_dirs/sliprs_l_vehicle_freight_protoevenreadout_polyak_e1_20260927'
    old=json.loads((previous/'protocol_audit.json').read_text())
    assert old['status']=='completed'
    checks={p:sha256(Path(p))==h for p,h in old['hashes'].items()}
    assert all(checks.values()),'Prior candidate dependency changed'
    paths=[Path(p) for p in old['hashes']]+[config,Path(__file__).resolve()]
    paths+=[ROOT/p for p in ('mmdet/models/SLIP_RS/prototype_whitened_bilinear_head.py',
        'tools/smoke_prototype_whitened_bilinear.py','tests/test_prototype_whitened_bilinear.py',
        'tools/train_with_bilinear_readout_export.py')]
    cache_report=Path(head.interaction_cache_report)
    cache_meta=json.loads(cache_report.read_text())
    assert cache_meta['annotation']==method.data.train.ann_file
    assert sha256(Path(cache_meta['feature_cache']))==cache_meta['feature_cache_sha256']
    for p in (method.load_from,method.data.train.ann_file,head.dosl_visual_axis_path):
        assert cache_meta['hashes'][str(p)]==sha256(Path(p))
    paths += [cache_report,Path(cache_meta['feature_cache']),
        ROOT/'mmdet/models/SLIP_RS/prototype_bilinear_readout_head.py',
        ROOT/'tests/test_prototype_bilinear_readout.py']
    hashes={str(p):sha256(p) for p in paths}
    output=Path(method.work_dir)
    output.mkdir(parents=True,exist_ok=True)
    audit_path=output/'protocol_audit.json'
    if audit_path.exists() or list(output.glob('*.log.json')):
        raise RuntimeError('Refusing to overwrite an experiment')
    audit=dict(status='smoke_running',started_at=datetime.now().astimezone().isoformat(),
        seed=3407,deterministic=True,checkpoint_saving=False,minimum_target_ap=.450,
        differences=differences,hashes=hashes,unchanged_predecessor_hashes=checks)
    def save_audit():
        audit_path.write_text(json.dumps(audit,indent=2))
    save_audit()
    env=dict(os.environ,PYTHONPATH=str(ROOT),CUDA_VISIBLE_DEVICES='0',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def run(script,arguments,logfile):
        with logfile.open('x') as log:
            subprocess.run([sys.executable,'-u',script,str(config)]+arguments,
                env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    try:
        smoke=output/'smoke'
        smoke.mkdir(exist_ok=True)
        run('tools/smoke_prototype_whitened_bilinear.py',['--work-dir',str(smoke)],smoke/'launcher.log')
        checked=json.loads((smoke/'smoke_results.json').read_text())
        assert checked['status']=='passed' and checked['iterations']==10
        assert checked['records'][-1]['counterfactual_checked']
        assert all(r['bilinear_detector_grad_norm']>0 for r in checked['records'])
        audit['status']='training'
        save_audit()
        print('Smoke passed; launching the only fixed one-epoch experiment.',flush=True)
        run('tools/train_with_bilinear_readout_export.py',
            ['--seed','3407','--deterministic','--gpu-id','0'],output/'launcher.log')
        rows=[json.loads(line) for line in sorted(output.glob('*.log.json'))[-1].read_text().splitlines() if line.strip()]
        vals=[r for r in rows if 'bbox_mAP' in r]
        assert len(vals)==1 and vals[0]['epoch']==1
        metric=vals[0]
        checks={p:sha256(Path(p))==h for p,h in hashes.items()}
        assert all(checks.values()),'Audited source changed during run'
        exported=json.loads((output/'validation_export.json').read_text())
        stages=json.loads((output/'validation_stages_export.json').read_text())
        assert exported['original_evaluator_called'] and stages['images']==exported['images']==1503
        assert stages['retained_boxes_exactly_match_original_predictions']
        assert exported['original_metrics']['bbox_mAP']==metric['bbox_mAP']
        assert exported['sha256']==sha256(Path(exported['predictions']))
        assert stages['sha256']==sha256(Path(stages['stages']))
        assert not list(output.rglob('*.pth'))
        ablation=json.loads((output/'bilinear_readout_counterfactual.json').read_text())
        assert ablation['images']==1503 and ablation['bilinear_parameters_never_mutated']
        assert ablation['bbox_predictions_identical'] and ablation['original_pre_nms_scores_and_retained_boxes_exact']
        assert ablation['factual_metrics']['bbox_mAP']==metric['bbox_mAP']
        control=json.loads((ROOT/'work_dirs/sliprs_l_vehicle_freight_protocommonupstream_polyak_e1_20260927/completed.txt').read_text())
        old_metric=json.loads((previous/'completed.txt').read_text())
        result=dict(method=metric,source_hash_checks=checks,
            even_readout_predecessor=old_metric,matched_full_linear_control=control,
            delta_ap1500_vs_even_readout=metric['bbox_mAP']-old_metric['bbox_mAP'],
            delta_ap1500_vs_full_linear_control=metric['bbox_mAP']-control['bbox_mAP'],
            meets_numeric_target=metric['bbox_mAP']>=.450,
            same_weights_bilinear_ablation=ablation)
        (output/'completed.txt').write_text(json.dumps(metric,indent=2))
        (output/'comparison.json').write_text(json.dumps(result,indent=2))
        audit.update(status='completed',finished_at=datetime.now().astimezone().isoformat())
        save_audit()
        print(json.dumps(result,indent=2),flush=True)
    except BaseException as exc:
        audit.update(status='failed',error=repr(exc),failed_at=datetime.now().astimezone().isoformat())
        save_audit()
        raise


if __name__=='__main__':
    main()

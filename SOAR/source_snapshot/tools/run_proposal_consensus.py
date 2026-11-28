"""One unchanged reference epoch; train geometry screen before candidate test."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from mmcv import Config
from run_fixed_prototype_experiment import ROOT,sha256
from run_prototype_bilinear_readout import REFERENCE,config_differences


def main():
    os.chdir(ROOT);config=(ROOT/sys.argv[1]).resolve()
    ref,cfg=[Config.fromfile(str(p)) for p in (REFERENCE,config)]
    differences=config_differences(ref._cfg_dict.to_dict(),cfg._cfg_dict.to_dict())
    assert {r['path'] for r in differences}=={'.work_dir','.custom_hooks','.custom_imports.imports'}
    assert cfg.model==ref.model and cfg.custom_hooks[:-1]==ref.custom_hooks
    assert cfg.custom_imports.imports[:-1]==ref.custom_imports.imports
    assert cfg.checkpoint_config is None and cfg.runner.max_epochs==1 and cfg.data.samples_per_gpu==4
    hook=cfg.custom_hooks[-1]; assert hook.type=='ProposalConsensusObservationHook' and hook.source_config==str(REFERENCE)
    head=cfg.model.roi_head.bbox_head
    assert (head.dosl_lambda_con,head.dosl_lambda_intraorth)==(.08,.10)
    assert head.dosl_intraorth_mode=='instance_topquality_frozenvisualaxis_margin'
    assert cfg.model.backbone.lora_r==0 and not cfg.model.backbone.freeze_backbone
    assert cfg.model.text_encoder.freeze and cfg.model.text_encoder.r==0
    old=json.loads((Path(ref.work_dir)/'protocol_audit.json').read_text())
    assert old['status']=='completed' and all(sha256(Path(p))==h for p,h in old['hashes'].items())
    selection=Path(hook.selection_report);sample=json.loads(selection.read_text())
    assert sample['split']=='train only' and sample['annotation']==cfg.data.train.ann_file
    for p in (cfg.load_from,cfg.data.train.ann_file,head.dosl_visual_axis_path):
        assert sha256(Path(p))==sample['hashes'][str(p)]
    files=['tools/proposal_consensus_observation.py','tools/smoke_proposal_consensus.py',
        'tools/run_proposal_consensus.py','tests/test_proposal_consensus.py',
        'tools/probe_prototype_bbox_residual.py','tests/test_prototype_bbox_residual_probe.py',
        'tools/diagnose_calibration_train_ap.py','tools/final_prototype_calibration.py',
        'tests/test_final_prototype_calibration.py','tools/train_with_final_calibration.py',
        'tools/train_with_detector_error_probe.py','tools/train_with_prototype_drift_probe.py',
        'tools/roi_geometry_observation.py','tools/detector_error_observation.py',
        'tools/train_with_validation_export.py','tools/smoke_prototype_even_readout.py',
        'tools/analyze_common_private_subtypes.py','tools/probe_matched_mixture_objective.py',
        'tools/probe_multimodal_private_prototypes.py','tools/probe_multimodal_seen_preservation.py',
        'tools/probe_loso_prototype_evidence.py','tools/probe_private_background_evidence.py']
    hashes={str(p):sha256(p) for p in [Path(p) for p in old['hashes']]+[ROOT/f for f in files]+[config,selection]}
    out=Path(cfg.work_dir);out.mkdir(parents=True,exist_ok=True);audit_path=out/'protocol_audit.json'
    assert not audit_path.exists(),'Refusing overwrite'
    audit=dict(status='testing',started_at=datetime.now().astimezone().isoformat(),differences=differences,
        hashes=hashes,seed=3407,deterministic=True,checkpoint_saving=False,minimum_target_ap=.450,
        method='Original-score weighted within-original-NMS-cluster box consensus',
        base_training_unchanged=True,inference_protocol_unchanged=False,
        candidate_test_gate='Train AP strictly better AND car/van AP each not worse; no tuned tolerance')
    def save():audit_path.write_text(json.dumps(audit,indent=2))
    save();env=dict(os.environ,PYTHONPATH=f'{ROOT}:{ROOT}/tools:{ROOT}/tests',CUDA_VISIBLE_DEVICES='0',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def run(argv,log):
        with log.open('x') as stream:subprocess.run([sys.executable,'-u']+argv,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        run(['-m','py_compile']+files+[str(config)],out/'compile.log')
        run(['-m','unittest','test_proposal_consensus','test_prototype_bbox_residual_probe',
            'test_final_prototype_calibration','test_detector_error_observation',
            'test_detector_error_coco_matching','test_prototype_even_readout','-q'],out/'tests.log')
        audit['status']='smoke_running';save();smoke=out/'smoke';smoke.mkdir()
        run(['tools/smoke_proposal_consensus.py',str(config),'--work-dir',str(smoke)],smoke/'launcher.log')
        a=json.loads((smoke/'smoke_results.json').read_text());b=json.loads((smoke/'consensus_smoke_checks.json').read_text())
        assert a['status']==b['status']=='passed' and a['iterations']==10
        audit['status']='training';save();print('Ten GPU iterations passed; unchanged reference training started.',flush=True)
        run(['tools/train_with_final_calibration.py',str(config),'--seed','3407','--deterministic','--gpu-id','0'],out/'launcher.log')
        screen=json.loads((out/'consensus_train_screen.json').read_text())
        assert screen['images']==512 and screen['gt']==4633
        assert sha256(Path(screen['cache']))==screen['cache_sha256']
        assert sha256(Path(screen['consensus_cache']))==screen['consensus_cache_sha256']
        paired=None
        if screen['gate_passed']:
            paired=json.loads((out/'paired_consensus_results.json').read_text())
            for name in ('paired_raw','paired_consensus'):
                export=json.loads((out/name/'validation_export.json').read_text())
                assert export['images']==1503 and export['original_evaluator_called']
                assert sha256(Path(export['predictions']))==export['sha256']
        else:assert not (out/'paired_consensus').exists()
        checks={p:sha256(Path(p))==h for p,h in hashes.items()}
        assert all(checks.values()) and not list(out.rglob('*.pth'))
        normal=json.loads((out/'validation_export.json').read_text())
        assert normal['original_evaluator_called'] and normal['images']==1503
        assert sha256(Path(normal['predictions']))==normal['sha256']
        summary=dict(screen=screen,paired=paired,ordinary_metrics=normal['original_metrics'],source_hash_checks=checks)
        (out/'completed.txt').write_text(json.dumps(summary,indent=2))
        now=datetime.now().astimezone();prefix=ROOT/'dataset_stats'/('atr_umod_proposal_consensus_'+now.strftime('%Y%m%d_%H%M%S'))
        payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=cfg.data.train.img_prefix,
            annotation=cfg.data.train.ann_file,split='512 selected training images',**summary)
        prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
        lines=['# Original-NMS proposal consensus','', 'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],
            'Annotation: '+payload['annotation'],'Split: '+payload['split'],'Command: '+payload['command'],
            screen['caveat'],f'Images: {screen["images"]}; GT: {screen["gt"]}.','',
            '| Train method | AP1500 | AP50 | AP75 |','|---|---:|---:|---:|']
        for name,arm in screen['train'].items():
            m=arm['vehicle'];lines.append(f'| {name} | {m["map"]:.6f} | {m["ap50"]:.6f} | {m["ap75"]:.6f} |')
        lines+=['','| Group | GT (% total) | Images (% selected) | Raw AP | Consensus AP |','|---|---:|---:|---:|---:|']
        for g,name in enumerate(('car','van','truck','bus')):
            c=screen['counts'][str(g)]
            lines.append(f'| {name} | {c["gt"]} ({c["gt"]/screen["gt"]:.2%}) | {c["images"]} ({c["images"]/screen["images"]:.2%}) | '
                f'{screen["train"]["raw"]["groups"][str(g)]["map"]:.6f} | {screen["train"]["consensus"]["groups"][str(g)]["map"]:.6f} |')
        lines+=['',f'Train gate passed: {screen["gate_passed"]}. Mean voters: {screen["mean_voters"]:.4f}. '
            f'Singleton fraction: {screen["singleton_fraction"]:.2%}.',
            'car includes SUV. Group images overlap. Test candidate evaluated only if preregistered train gate passed.','']
        if paired:lines+=['Paired original-test metrics: '+json.dumps(paired['metrics']),'']
        prefix.with_suffix('.md').write_text('\n'.join(lines))
        audit.update(status='completed',finished_at=now.isoformat(),report=str(prefix.with_suffix('.md')));save()
        print(json.dumps(dict(train_gate=screen['gate_passed'],train=screen['train'],paired=paired,report=str(prefix.with_suffix('.md'))),indent=2),flush=True)
    except BaseException as exc:
        audit.update(status='failed',error=repr(exc));save();raise


if __name__=='__main__':main()

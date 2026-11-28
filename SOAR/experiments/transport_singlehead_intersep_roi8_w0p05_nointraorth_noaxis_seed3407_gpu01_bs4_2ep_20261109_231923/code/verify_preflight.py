import difflib,hashlib,importlib.util,json,runpy,tempfile
from pathlib import Path
w=Path(__file__).resolve().parents[1];req=json.loads((w/'request.json').read_text());base=Path(req['source_experiment']);ref=Path(req['intersep_reference'])
read=lambda p:{k:v for k,v in runpy.run_path(str(p)).items() if not k.startswith('__')}
a=read(base/'config.py');b=read(w/'config.py');r=read(ref/'config.py')
def norm(x):
 if isinstance(x,str):return x.replace(str(w),str(base))
 if isinstance(x,dict):return {k:norm(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return type(x)(norm(v) for v in x)
 return x
c=norm(b)
assert c['model']['roi_contrastive_weight']==r['model']['roi_contrastive_weight']==.05
c['model']['roi_contrastive_weight']=0.
assert Path(b['model']['domain_mapping_path']).read_bytes()==Path(a['model']['domain_mapping_path']).read_bytes()
c['model']['domain_mapping_path']=a['model']['domain_mapping_path']
assert a==c,'Unexpected baseline config change'
for key in ('roi_contrastive_mode','roi_contrastive_temperature','ablation','auxiliary_chunk','roi_contrastive_balance_power'):
 assert b['model'][key]==r['model'][key],key
assert b['resume_from'] is None and not b['auto_resume']
assert b['runner']['max_epochs']==2 and b['data']['samples_per_gpu']==4
assert not b['model']['roi_head']['bbox_head']['use_dosl']
assert b['model']['extra_roi_heads']==[]
assert (w/'code/soar.py').read_text()==(base/'code/soar.py').read_text().replace('cap=16','cap=8')
assert (w/'code/sibling_ignore_no_query.py').read_bytes()==(ref/'code/sibling_ignore_no_query.py').read_bytes()
for name in ('train','val','test'):
 if name in b['data'] and 'ann_file' in b['data'][name]:
  assert Path(b['data'][name]['ann_file']).exists()
# Queue predicates: a training-completed marker alone is insufficient; automatic tests must finish.
spec=importlib.util.spec_from_file_location('queue_check',w/'code/queue_after_predecessor.py');q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
with tempfile.TemporaryDirectory() as temp:
 p=Path(temp)
 assert q.baseline_state(p)=='waiting_predecessor'
 (p/'completed.json').write_text('{"status":"completed"}')
 (p/'launch.json').write_text('{"status":"inference_best"}')
 assert q.baseline_state(p)=='waiting_predecessor'
 (p/'pipeline_completed.json').write_text('{"status":"completed"}');(p/'launch.json').write_text('{"status":"completed"}')
 assert q.baseline_state(p)=='completed'
 (p/'launch.json').write_text('{"status":"failed"}');assert q.baseline_state(p)=='failed'
 original=q.subprocess.check_output
 try:
  q.subprocess.check_output=lambda cmd,**kw:'A, 20\nB, 20\n' if '--query-gpu=uuid,memory.used' in cmd else ''
  assert q.gpu_idle(['A','B'])
  q.subprocess.check_output=lambda cmd,**kw:'A, 20\nB, 20\n' if '--query-gpu=uuid,memory.used' in cmd else 'B, 123\n'
  assert not q.gpu_idle(['A','B'])
 finally:q.subprocess.check_output=original
record=dict(status='passed',only_training_change='roi_contrastive_weight: 0 -> 0.05; activate existing single-head InterSep ROI8 path (cap 16 -> 8)',other_changes=['local output paths','identical local mapping copy','GPU placement'],baseline_unchanged=True,reference_loss_settings_match=True,shared_head_only_change_roi_cap=True,queue_checks=['waits for training and best/final evaluation','rejects failed predecessor','requires both GPUs idle'])
(w/'preflight_verified.json').write_text(json.dumps(record,indent=2))
(w/'config.diff').write_text(''.join(difflib.unified_diff((base/'config.py').read_text().splitlines(True),(w/'config.py').read_text().splitlines(True),fromfile=str(base/'config.py'),tofile=str(w/'config.py'))))
print(json.dumps(record,indent=2))

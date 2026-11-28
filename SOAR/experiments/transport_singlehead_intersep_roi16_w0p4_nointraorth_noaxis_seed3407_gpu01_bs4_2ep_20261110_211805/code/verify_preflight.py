import difflib, hashlib, json, runpy
from pathlib import Path
w=Path(__file__).resolve().parents[1]
req=json.loads((w/'request.json').read_text())
src=Path(req['source_experiment'])
read=lambda p:{k:v for k,v in runpy.run_path(str(p)).items() if not k.startswith('__')}
a=read(src/'config.py'); b=read(w/'config.py')
def norm(x):
    if isinstance(x,str):return x.replace(str(w),str(src))
    if isinstance(x,dict):return {k:norm(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return type(x)(norm(v) for v in x)
    return x
c=norm(b)
assert a['model']['roi_contrastive_weight']==.05
assert c['model']['roi_contrastive_weight']==.4
c['model']['roi_contrastive_weight']=.05
assert a==c, 'Unexpected configuration difference'
assert (src/'domain_mapping.json').read_bytes()==(w/'domain_mapping.json').read_bytes()
assert b['resume_from'] is None and not b['auto_resume']
assert Path(b['load_from']).is_file()
assert b['runner']['max_epochs']==2 and b['data']['samples_per_gpu']==4
hashes={}
for folder in ('source_snapshot','code'):
    for p in (src/folder).rglob('*'):
        if not p.is_file() or '__pycache__' in p.parts or p.suffix=='.pyc':continue
        rel=p.relative_to(src)
        q=w/rel
        if str(rel) not in ('code/ddp_ablation_audit.py','code/verify_preflight.py'):
            assert p.read_bytes()==q.read_bytes(), str(rel)
        hashes[str(rel)]=hashlib.sha256(q.read_bytes()).hexdigest()
(w/'source_hashes.json').write_text(json.dumps(hashes,indent=2))
for name in ('config.py','code/ddp_ablation_audit.py','code/verify_preflight.py'):
    (w/(Path(name).stem+'.diff')).write_text(''.join(difflib.unified_diff((src/name).read_text().splitlines(True),(w/name).read_text().splitlines(True),fromfile=str(src/name),tofile=str(w/name))))
record=dict(status='passed',source_experiment=str(src),only_training_change='InterSep weight 0.05 -> 0.4',source_snapshot_identical=True,model_code_identical=True,audit_change='Expected InterSep weight and warmup loss check updated to 0.4',other_changes=['GPU 0,1','local output paths'],initialization='original SLIP_RS_L.pth; no resume',verified_files=len(hashes))
(w/'preflight_verified.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))

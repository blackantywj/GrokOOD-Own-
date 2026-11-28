from pathlib import Path
import json,sys,os,hashlib,inspect
from unittest.mock import patch
w=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(w/'code'),str(w/'source_snapshot'),str(w/'source_snapshot/transport_migration'),str(w/'source_snapshot/tools')]
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
os.environ['OMP_NUM_THREADS']='1'
import torch
from mmcv import Config
from mmcv.runner import set_random_seed,load_checkpoint
from transport_migration.compat import install
install()
from mmdet.models import build_detector
from transport_migration.model import TransportSLIP
from dual_domain_intersep import DualDomainInterSepTransportSLIP
from sibling_ignore_no_query import SiblingIgnoreNoQueryTransportSLIP
req=json.loads((w/'request.json').read_text());parent=Path(req['parent_experiment'])
cfg=Config.fromfile(str(w/'config.py'));ref=Config.fromfile(str(w/'reference_parent_config.py'),import_custom_modules=False)
intersep=Config.fromfile(str(w/'reference_intersep_config.py'),import_custom_modules=False)
changes=[]
def compare(a,b,path=''):
    if isinstance(a,dict) and isinstance(b,dict):
        assert set(a)==set(b),path
        for k in a:compare(a[k],b[k],path+'.'+k)
    elif isinstance(a,(list,tuple)) and isinstance(b,(list,tuple)):
        if len(a)!=len(b):changes.append(dict(path=path,before=a,after=b))
        else:
            for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+f'[{i}]')
    elif a!=b:changes.append(dict(path=path,before=a,after=b))
compare(ref._cfg_dict.to_dict(),cfg._cfg_dict.to_dict())
allowed=['.work_dir','.model.domain_mapping_path']
for root in ['.model.roi_head.bbox_head','.model.extra_roi_heads[0].bbox_head','.model.extra_roi_heads[1].bbox_head']:
    allowed.extend(root+'.'+k for k in ['dosl_domain_prompts','dosl_group_prompts','dosl_domain_group_map'])
assert len(changes)==11,changes
assert set(x['path'] for x in changes)==set(allowed),changes
(w/'config_diff.json').write_text(json.dumps(changes,indent=2))
manifest={}
for f in (w/'source_snapshot').rglob('*.py'):
    rel=f.relative_to(w);assert f.read_bytes()==(parent/rel).read_bytes(),str(rel)
    manifest[str(rel)]=hashlib.sha256(f.read_bytes()).hexdigest()
for name in ['sibling_ignore_no_query.py','intersep_ablation.py','ddp_ablation_audit.py','three_balance.py','supervise_ddp.py']:
    assert (w/'code'/name).read_bytes()==(parent/'code'/name).read_bytes(),name
assert cfg.data==ref.data and cfg.optimizer==ref.optimizer and cfg.custom_hooks==ref.custom_hooks
set_random_seed(3407,deterministic=True)
model=build_detector(cfg.model);model.init_weights();load_checkpoint(model,cfg.load_from,map_location='cpu')
hash_init=hashlib.sha256()
for name,param in model.named_parameters():
    hash_init.update(name.encode());hash_init.update(param.detach().cpu().contiguous().numpy().tobytes())
init=hash_init.hexdigest();expected=json.loads((parent/'startup_verified_rank0.json').read_text())['initial_parameter_sha256']
assert init==expected,(init,expected)
for n,branch,refhead in zip([10,48,34],model.branches,[intersep.model.roi_head,*intersep.model.extra_roi_heads]):
    head=branch.bbox_head
    assert list(head.dosl_domain_prompts)==list(refhead.bbox_head.dosl_domain_prompts)
    assert len(head.dosl_domain_prompts)==n
    assert head.dosl_lambda_intraorth==.05 and head.dosl_lambda_con==0 and head.dosl_intraorth_local_gradient_protection
    assert not head.dosl_intraorth_use_class_prototypes
major=torch.cat([torch.full((n+1,),i,dtype=torch.long) for i,n in enumerate([10,48,34])])
fine=torch.cat([torch.arange(-1,n,dtype=torch.long) for n in [10,48,34]])
saved=fine.clone();mapped=model.intraorth_domains_from_original([major],[fine])[0]
assert torch.equal(mapped,fine) and mapped.data_ptr()!=fine.data_ptr()
assert model.intraorth_domains_from_original([torch.empty(0,dtype=torch.long)],[torch.empty(0,dtype=torch.long)])[0].numel()==0
x=torch.tensor([2.],requires_grad=True);seen={}
def det(self,*args,gt_domains=None,**kwargs):
    seen['intraorth']=gt_domains[0].clone();return {'vehicle_loss_dosl_intraorth':x.square().sum()*.05}
def con(*args):
    seen['con']=args[-1][0].clone();return {'loss_roi_intersep_major_prototype':x.sum()*.05}
old=model._contrastive_losses;model._contrastive_losses=con
rng=torch.random.get_rng_state().clone()
with patch.object(TransportSLIP,'roi_head_loss',det):
    losses=model.roi_head_loss([x],[],[],[],[major],[],None,gt_domains=[fine])
model._contrastive_losses=old
assert torch.equal(torch.random.get_rng_state(),rng)
assert torch.equal(seen['intraorth'],fine) and torch.equal(seen['con'],fine) and torch.equal(fine,saved)
torch.testing.assert_close(torch.autograd.grad(sum(losses.values()),x)[0],torch.tensor([.25]))
assert DualDomainInterSepTransportSLIP._contrastive_losses is SiblingIgnoreNoQueryTransportSLIP._contrastive_losses
record=dict(status='passed',initial_parameter_sha256=init,initial_parameters_identical_to_parent=True,training_snapshot_identical_to_parent=True,only_configuration_changes=allowed,all_annotations_identity_verified=json.loads((w/'domain_mapping.json').read_text())['all_annotation_pairs_verified'],all_domain_ids_and_unknown_checked=True,domain_counts=[10,48,34],both_losses_receive_original_labels=True,independent_label_storage=True,routing_preserves_rng=True,combined_gradient_check=True,original_gradient_dispatch_preserved=True,original_axes_and_scale_algorithm_preserved=True)
(w/'validation.json').write_text(json.dumps(record,indent=2))
for f in (w/'code').glob('*.py'):manifest[str(f.relative_to(w))]=hashlib.sha256(f.read_bytes()).hexdigest()
(w/'source_hashes.json').write_text(json.dumps(manifest,indent=2))
print('VALIDATION_PASSED',json.dumps(record),flush=True)

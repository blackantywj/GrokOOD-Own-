from pathlib import Path
import sys,json,inspect,os,hashlib
from unittest.mock import patch
w=Path(__file__).resolve().parents[1];s=w/'source_snapshot'
sys.path[:0]=[str(w/'code'),str(s),str(s/'transport_migration'),str(s/'tools')]
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD']='1'
import torch
from mmcv import Config
from mmcv.runner import set_random_seed,load_checkpoint
from transport_migration.compat import install
install()
from mmdet.models import build_detector
from transport_migration.model import TransportSLIP
from sibling_ignore_no_query import SiblingIgnoreNoQueryTransportSLIP
from dual_domain_intersep import DualDomainInterSepTransportSLIP
cfg=Config.fromfile(str(w/'config.py'));o=Config.fromfile(str(w/'reference_intraorth_config.py'));b=Config.fromfile(str(w/'reference_intersep_config.py'))
for key in ['optimizer','optimizer_config','lr_config','runner','fp16','load_from','resume_from','evaluation']:
 assert cfg[key]==o[key]==b[key],key
assert cfg.data==b.data
o.model.roi_head.bbox_head.dosl_lambda_intraorth = .05
for h in o.model.extra_roi_heads: h.bbox_head.dosl_lambda_intraorth = .05
for key in o.model:
 if key!='type':assert cfg.model[key]==o.model[key],key
for key in ['roi_contrastive_mode','roi_contrastive_weight','roi_contrastive_temperature','ablation','auxiliary_chunk','roi_contrastive_balance_power']:assert cfg.model[key]==b.model[key]
assert cfg.data.samples_per_gpu==4 and cfg.runner.max_epochs==2
assert DualDomainInterSepTransportSLIP._contrastive_losses is SiblingIgnoreNoQueryTransportSLIP._contrastive_losses
assert DualDomainInterSepTransportSLIP._ablation_loss is SiblingIgnoreNoQueryTransportSLIP._ablation_loss
assert 'cap=16' in inspect.getsource(SiblingIgnoreNoQueryTransportSLIP._contrastive_losses)
for key in ['sibling_ignore_no_query.py','intersep_ablation.py']:
 assert (w/'code'/key).read_bytes()==(Path(json.loads((w/'request.json').read_text())['source_experiment'])/'code'/key).read_bytes()
set_random_seed(3407,deterministic=True)
model=build_detector(cfg.model);model.init_weights();load_checkpoint(model,cfg.load_from,map_location='cpu')
for roi in model.branches:
 h=roi.bbox_head
 assert h.use_dosl and h.dosl_lambda_intraorth==.05 and h.dosl_lambda_con==0
 assert h.dosl_intraorth_local_gradient_protection and not h.dosl_intraorth_use_class_prototypes
labels=[torch.tensor([0,0,1,1,2,2,0])];original=[torch.tensor([6,9,28,31,33,0,-1])]
saved=[x.clone() for x in original]
filtered=model.intraorth_domains_from_original(labels,original)
assert filtered[0].tolist()==[-1,8,-1,29,-1,0,-1]
assert torch.equal(original[0],saved[0]);assert original[0].data_ptr()!=filtered[0].data_ptr()
empty=model.intraorth_domains_from_original([torch.empty(0,dtype=torch.long)],[torch.empty(0,dtype=torch.long)]);assert empty[0].numel()==0
x=torch.tensor([2.],requires_grad=True);seen={}
def det(self,*args,gt_domains=None,**kwargs):
 seen['intraorth']=[d.clone() for d in gt_domains];return {'vehicle_loss_dosl_intraorth':x.square().sum()*.05}
def cl(features,metas,boxes,major,domain):
 seen['intersep']=[d.clone() for d in domain];return {'loss_roi_intersep_major_prototype':x.sum()*.05}
old=model._contrastive_losses;model._contrastive_losses=cl
rng=torch.random.get_rng_state().clone()
with patch.object(TransportSLIP,'roi_head_loss',det):
 losses=model.roi_head_loss([x],[],[],[],labels,[],None,gt_domains=original)
model._contrastive_losses=old
assert torch.equal(torch.random.get_rng_state(),rng)
assert torch.equal(seen['intersep'][0],saved[0]);assert torch.equal(seen['intraorth'][0],filtered[0]);assert torch.equal(original[0],saved[0])
torch.testing.assert_close(torch.autograd.grad(sum(losses.values()),x)[0],torch.tensor([.25]))
# Reference InterSep loss and feature gradients with original labels are identical.
features=[torch.randn(8,512,requires_grad=True) for _ in range(3)]
major=torch.tensor([0,0,0,1,1,1,2,2]);fine=torch.tensor([6,1,6,28,0,28,33,0]);image=torch.tensor([1,2,3,1,2,3,1,2]);rois=torch.zeros(8,5);zero=features[0].sum()*0
model._memory_bounded_embedding=lambda branch,x,r: features[list(model.branches).index(branch)]
a=model._ablation_loss(None,rois,major,image,zero,fine)
bb=SiblingIgnoreNoQueryTransportSLIP._ablation_loss(model,None,rois,major,image,zero,fine)
assert a.keys()==bb.keys()
for key in a:torch.testing.assert_close(a[key],bb[key],rtol=0,atol=0)
ga=torch.autograd.grad(a['loss_roi_intersep_major_prototype'],features,retain_graph=True);gb=torch.autograd.grad(bb['loss_roi_intersep_major_prototype'],features)
for u,v in zip(ga,gb):torch.testing.assert_close(u,v,rtol=0,atol=0)
record=dict(status='passed',all_annotations_mapping_verified=True,intersep_labels_original=True,intraorth_labels_exact_reference=True,original_tensor_unchanged=True,independent_storage=True,routing_and_gradient_composition='passed',rng_preserved=True,intersep_reference_loss_and_gradients_identical=True,empty_gt_supported=True,detector_and_intraorth_config_match_reference=True,intersep_config_and_source_match_reference=True,intersep_weight=.05,intraorth_weight=.05,roi_cap=16,initial_checkpoint=cfg.load_from)
(w/'verification.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2),flush=True)
manifest={str(p.relative_to(w)):hashlib.sha256(p.read_bytes()).hexdigest() for base in [w/'source_snapshot',w/'code'] for p in base.rglob('*.py')}
(w/'source_hashes.json').write_text(json.dumps(manifest,indent=2))

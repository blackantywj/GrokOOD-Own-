"""Check reference loss/gradient equivalence and actual shared-head ROI backward."""
import ast, hashlib, json, types
from pathlib import Path
import torch
from torch.nn import functional as F
from mmcv import Config
from mmcv.runner import load_checkpoint
from transport_migration.compat import install
install()
from mmdet.apis import set_random_seed
from mmdet.models import build_detector
from soar import SOAR as Shared
from intersep_ablation import sample_indices
w=Path(__file__).resolve().parents[1]
req=json.loads((w/'request.json').read_text())
ref=Path(req['intersep_reference'])
# Execute exactly the supplied reference method without registering its detector twice.
tree=ast.parse((ref/'code/sibling_ignore_no_query.py').read_text())
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
func=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_ablation_loss')
ns={'torch':torch,'F':F}
exec(compile(ast.Module(body=[func],type_ignores=[]),'reference_intersep','exec'),ns)
reference_loss=ns['_ablation_loss']
# Identical grouped sampler implementation in baseline and supplied reference.
def function_ast(p,name):
 t=ast.parse(p.read_text());return ast.dump(next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
assert function_ast(w/'code/intersep_ablation.py','sample_indices')==function_ast(ref/'code/intersep_ablation.py','sample_indices')
torch.manual_seed(3407)
major=torch.tensor([0,0,0,0,0,1,1,1,2,2,2,2])
fine=torch.tensor([0,0,1,1,-1,0,0,1,0,0,1,-1])
images=torch.tensor([0,1,2,3,0,0,1,2,0,1,2,3])
for step in (0,249,499,900):
 emb=torch.randn(len(major),512,requires_grad=True)
 obj=types.SimpleNamespace(roi_head=object(),branches=[object() for _ in range(3)],roi_contrastive_temperature=.1,roi_contrastive_balance_power=1.,roi_contrastive_weight=.4,contrastive_step=step,ablation='sibling_ignore_no_query_balance')
 obj._memory_bounded_embedding=lambda branch,x,rois:emb
 rois=torch.zeros(len(major),5);zero=emb.sum()*0
 actual=Shared._single_head_contrastive_loss(obj,None,rois,major,fine,images,zero)
 expected=reference_loss(obj,None,rois,major,images,zero,fine)
 for key in ('loss_roi_intersep_major_prototype','roi_intersep_major_prototype_raw','roi_intersep_major_prototype_active'):
  torch.testing.assert_close(actual[key],expected[key])
 ga,=torch.autograd.grad(actual['loss_roi_intersep_major_prototype'],emb,retain_graph=True)
 ge,=torch.autograd.grad(expected['loss_roi_intersep_major_prototype'],emb)
 torch.testing.assert_close(ga,ge,atol=1e-7,rtol=1e-5)
 assert ga.abs().sum()>0
 # No cross-image pairs must yield differentiable zero.
 empty=Shared._single_head_contrastive_loss(obj,None,rois,major,fine,torch.zeros_like(images),zero)
 assert empty['loss_roi_intersep_major_prototype']==0
cfg=Config.fromfile(str(w/'config.py'))
set_random_seed(3407,deterministic=True)
m=build_detector(cfg.model,train_cfg=cfg.get('train_cfg'),test_cfg=cfg.get('test_cfg'))
m.init_weights();load_checkpoint(m,cfg.load_from,map_location='cpu')
h=hashlib.sha256()
for n,v in m.named_parameters():
 h.update(n.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
assert h.hexdigest()=='f37f2efac4e5ec97efe598d5ae8e0775f668737b3c0530181a129df6e7fa24db'
assert len(m.branches)==1 and m.roi_head.bbox_head.use_dosl
assert m.roi_head.bbox_head.dosl_lambda_intraorth==0.05
assert m.roi_head.bbox_head.dosl_visual_axis_path is not None
assert m.roi_contrastive_weight == 0.4
(w/'initialization_verified.json').write_text(json.dumps(dict(status='passed',matches_baseline=True,initial_parameter_sha256=h.hexdigest(),trainable_parameters=sum(p.numel() for p in m.parameters() if p.requires_grad)),indent=2))
# Actual ROIAlign, shared FC embedding, grouped sampling and backward.
m.contrastive_step=499
x=[torch.randn(4,256,max(16//2**i,1),max(16//2**i,1),requires_grad=True) for i in range(4)]
boxes=[torch.tensor([[0.,0.,32.,32.],[4.,4.,48.,48.],[8.,8.,40.,40.]]).repeat(8,1) for _ in range(4)]
labels=[torch.arange(3).repeat(8) for _ in range(4)]
domains=[torch.arange(8).remainder(2).repeat_interleave(3) for _ in range(4)]
meta=[dict(filename=f'check_{i}.png') for i in range(4)]
result=m._contrastive_losses(x,meta,boxes,labels,domains)
assert result['roi_contrastive_rois']==64
loss=result['loss_roi_intersep_major_prototype'];assert torch.isfinite(loss)
assert result['roi_intersep_major_prototype_active']>0
loss.backward()
assert m.roi_head.bbox_head.fc_cls.weight.grad.abs().sum()>0
assert any(v.grad is not None and v.grad.abs().sum()>0 for v in x)
record=dict(status='passed',reference_loss_and_gradient_match=True,weight=.4,roi_cap=16,actual_sampled_rois=int(result['roi_contrastive_rois']),actual_active_queries=float(result['roi_intersep_major_prototype_active']),actual_loss=float(loss.detach()),actual_roi_forward_backward=True,unknown_labels_and_sibling_ignore=True,zero_pairs=True,warmup_steps_checked=[0,249,499,900])
(w/'intersep_tests.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))

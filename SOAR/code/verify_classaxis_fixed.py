import os,sys,json
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1'
w=Path(sys.argv[1]);sys.path[:0]=[str(w/'code'),str(w/'source_snapshot'),str(w/'source_snapshot/tools')]
import torch
from torch.nn import functional as F
from mmcv import Config
from transport_migration.compat import install
install()
from mmdet.models.builder import build_head
import allfine_withinmajor
cfg=Config.fromfile(str(w/'config.py'));head=build_head(cfg.model.roi_head.bbox_head)
head.intraorth_step = max(head.intraorth_warmup_steps - 1, 0)
torch.manual_seed(3407)
anchors=dict(generic=F.normalize(torch.randn(512),dim=0),background=F.normalize(torch.randn(512),dim=0),domain=F.normalize(torch.randn(92,512),dim=-1),domain_residual=F.normalize(torch.randn(92,512),dim=-1),domain_group_map=torch.arange(92))
def evaluate(x,ids,majors,inds=None,q=None):
 n=len(x);inds=torch.arange(n) if inds is None else inds;q=torch.ones(n) if q is None else q
 return head.loss_dosl([x],[torch.zeros(n,4)],[torch.tensor(majors)],[inds],[torch.tensor(ids)],anchors,pos_iou_list=[q],individual_embedding_list=[x])
checks=[]
for missing in [-1,92,93,94,999]:
 for major,known in [(0,0),(1,10),(2,58)]:
  for unknown_major in [0,1,2]:
   x=torch.randn(2,512,requires_grad=True)
   r=evaluate(x,[known,missing],[major,unknown_major])
   assert float(r['intraorth_finepair_count'])==0,('UNKNOWN_PAIR',missing,major,unknown_major,float(r['intraorth_finepair_count']))
   g,=torch.autograd.grad(r['loss_dosl_intraorth'],x);assert not g.any()
checks.append('45 missing/out-of-range and real coarse-class combinations excluded with zero gradients')
# Valid integer IDs that disagree with true coarse labels must also be excluded.
for ids,majors in [([58,10],[2,0]),([0,58],[0,0]),([10,1],[1,1])]:
 x=torch.randn(2,512,requires_grad=True);r=evaluate(x,ids,majors);assert float(r['intraorth_finepair_count'])==0
checks.append('coarse-inconsistent legal fine IDs excluded')
head.frozen_visual_class_axes.zero_();head.frozen_visual_class_axes[:,0]=1
head.frozen_visual_class_scales.copy_(torch.tensor([.2,.3,.4]))
x=torch.zeros(10,512)
for p,delta in enumerate([.2,.4,.6,.8,1.]):x[2*p:2*p+2,p+1]=1;x[2*p+1,0]=delta
x.requires_grad_();ids=[0,1,0,2,0,2,10,11,58,59];maj=[0]*6+[1]*2+[2]*2
r=evaluate(x,ids,maj);z=F.normalize(x,dim=-1);edges=(z[::2,0]-z[1::2,0]).square()
v=torch.stack([edges[:3].mean(),edges[0],edges[1:3].mean()]).mean()/.2**2
expected=(v+edges[3]/.3**2+edges[4]/.4**2)/3
assert float(r['intraorth_finepair_count'])==5
torch.testing.assert_close(r['dosl_intraorth_raw'],expected.detach());torch.testing.assert_close(r['loss_dosl_intraorth'],expected*.05)
g,=torch.autograd.grad(r['loss_dosl_intraorth'],x,retain_graph=True);eg,=torch.autograd.grad(expected*.05,x);torch.testing.assert_close(g,eg)
checks.append('actual head forward and backward match class-scale + subclass/superclass oracle at weight 0.05')
for i in [0,1]:
 head.frozen_visual_task_axis.zero_();head.frozen_visual_task_axis[i]=1;head.intraorth_support_margin_scale.fill_(.01 if i==0 else 10);head.intraorth_support_margin_scale_updates.zero_()
 rr=evaluate(x,ids,maj);torch.testing.assert_close(rr['loss_dosl_intraorth'],r['loss_dosl_intraorth'])
checks.append('loss invariant to old global axis and scale')
xx=torch.cat([x.detach(),torch.randn(1,512)]).requires_grad_();rr=evaluate(xx,ids,maj+[0],torch.tensor(list(range(10))+[0]),torch.tensor([1.]*10+[.1]))
torch.testing.assert_close(rr['loss_dosl_intraorth'],r['loss_dosl_intraorth']);gg,=torch.autograd.grad(rr['loss_dosl_intraorth'],xx);assert not gg[-1].any()
checks.append('lower-quality duplicate proposal receives no IntraOrth gradient')
x2=torch.randn(2,512,requires_grad=True)
for ids2 in [[0,0],[0,10],[9,10]]:
 rr=evaluate(x2,ids2,[0,0] if ids2==[0,0] else [0,1]);assert float(rr['intraorth_finepair_count'])==0
checks.append('same fine and different true coarse groups do not pair')
record=dict(status='passed',checks=checks,expected_raw=float(expected),actual_raw=float(r['dosl_intraorth_raw']),weight=.05)
(w/'regression_tests.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))

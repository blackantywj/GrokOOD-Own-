import json, runpy, sys, types
from pathlib import Path
import torch

w=Path(sys.argv[1])
ns=runpy.run_path(str(w/'code/verify_classaxis_fixed.py'),run_name='__main__')
head,evaluate=ns['head'],ns['evaluate']
from transport_migration.roi_contrastive import RoIContrastiveStepHook
hook=RoIContrastiveStepHook()
model=types.SimpleNamespace(roi_head=types.SimpleNamespace(bbox_head=head))
cases=[]
for step in [0, 99, 249, 498, 499, 500, 998, 999, 1000, 1500]:
 runner=types.SimpleNamespace(iter=step,model=types.SimpleNamespace(module=model))
 hook.before_train_iter(runner)
 assert model.contrastive_step==head.intraorth_step==step
 for ids,majors in [([0,1,10,11,58,59],[0,0,1,1,2,2]),([0,0],[0,0])]:
  torch.manual_seed(912)
  x=torch.randn(len(ids),512,requires_grad=True)
  head.intraorth_warmup_steps=0
  reference=evaluate(x,ids,majors)
  g_ref,=torch.autograd.grad(reference['loss_dosl_intraorth'],x)
  head.intraorth_warmup_steps=1000
  actual=evaluate(x,ids,majors)
  gradient,=torch.autograd.grad(actual['loss_dosl_intraorth'],x)
  factor=min((step+1)/1000.,1.)
  torch.testing.assert_close(actual['loss_dosl_intraorth'],reference['loss_dosl_intraorth']*factor)
  torch.testing.assert_close(gradient,g_ref*factor,rtol=2e-5,atol=1e-7)
  torch.testing.assert_close(actual['intraorth_effective_weight'],torch.tensor(.05*factor))
  for key in reference:
   if key not in ['loss_dosl_intraorth','intraorth_warmup_factor','intraorth_effective_weight']:
    torch.testing.assert_close(actual[key],reference[key])
  if len(ids)==6:assert g_ref.norm()>0
  else:assert not gradient.any()
 cases.append(dict(step=step,factor=factor,effective_weight=.05*factor))
record=dict(status='passed',checks=['actual head forward/backward warmup','raw IntraOrth and all other outputs unchanged','hook synchronizes InterSep and IntraOrth global iteration','no-pair connected zero'],cases=cases)
(w/'intraorth_warmup_tests.json').write_text(json.dumps(record,indent=2))
print(json.dumps(record,indent=2))

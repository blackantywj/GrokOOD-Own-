import sys, runpy, json, importlib.util
from pathlib import Path
w=Path(sys.argv[1])
ns=runpy.run_path(str(w/'code/verify_classaxis_fixed.py'), run_name='__main__')
import torch
from importlib import import_module; reduction = import_module('mmdet.models.SLIP_RS.finepair_reduction')
source=Path(json.loads((w/'request.json').read_text())['reduction_reference_experiment'])
spec=importlib.util.spec_from_file_location('reference_reduction',source/'source_snapshot/mmdet/models/SLIP_RS/finepair_reduction.py')
reference=importlib.util.module_from_spec(spec);spec.loader.exec_module(reference)
actual=reduction.superclass_mean
evaluate=ns['evaluate']
cases=[]
for active in [[],[0],[1],[2],[0,1],[0,2],[1,2],[0,1,2]]:
    if not active:
        x=torch.randn(2,512,requires_grad=True);ids=[0,0];majors=[0,0]
    else:
        x=torch.zeros(2*len(active),512);ids=[];majors=[]
        for j,c in enumerate(active):
            x[2*j:2*j+2,c+1]=1
            x[2*j+1,0]=.2+.1*c
            base=[0,10,58][c];ids.extend([base,base+1]);majors.extend([c,c])
        x.requires_grad_()
    reduction.superclass_mean=reference.superclass_mean
    old=evaluate(x,ids,majors);g_old,=torch.autograd.grad(old['loss_dosl_intraorth'],x)
    reduction.superclass_mean=actual
    new=evaluate(x,ids,majors);g_new,=torch.autograd.grad(new['loss_dosl_intraorth'],x)
    factor=len(active)/3
    torch.testing.assert_close(new['loss_dosl_intraorth'],old['loss_dosl_intraorth']*factor)
    torch.testing.assert_close(g_new,g_old*factor)
    torch.testing.assert_close(new['intraorth_finepair_count'],old['intraorth_finepair_count'])
    if active:assert float(new['intraorth_finepair_count'])==len(active) and float(g_new.norm())>0
    cases.append(dict(active=active,reference=float(old['loss_dosl_intraorth']),fixed3=float(new['loss_dosl_intraorth']),expected_ratio=factor))
record=dict(status='passed',checks=['actual head loss and gradients scale by active_superclasses / 3 for all 8 subsets','pair counts unchanged','no-pair case remains connected zero','existing class-scale, unknown filtering, subclass balance and top-quality regression checks passed'],cases=cases)
(w/'fixed3_tests.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))

import json
from pathlib import Path
from types import SimpleNamespace
import torch
from mmcv import Config
from mmdet.models.builder import DETECTORS
from major_only_roi_sampling import MajorOnlySamplingTransportSLIP
from transport_migration.roi_contrastive import ContrastiveTransportSLIP
work=Path(__file__).resolve().parent
cfg=Config.fromfile(str(work/'major_only_sampling_config.py'))
assert DETECTORS.get(cfg.model.type) is MajorOnlySamplingTransportSLIP
assert MajorOnlySamplingTransportSLIP._intersep_major_prototype_loss is ContrastiveTransportSLIP._intersep_major_prototype_loss
stub=SimpleNamespace(roi_contrastive_mode='intersep_major_prototype',_intersep_major_prototype_loss=lambda x,r,m,i,z:(r,m,i))
def sample(labels,domains=None):
    labs=[torch.tensor(v,dtype=torch.long) for v in labels]
    boxes=[torch.arange(len(v)*4,dtype=torch.float32).reshape(-1,4) for v in labels]
    torch.manual_seed(3407)
    return MajorOnlySamplingTransportSLIP._contrastive_losses(stub,[torch.ones(1)], [{'filename':f'image_{i}'} for i in range(len(labs))],boxes,labs,domains)
r,m,_=sample([[0]*100+[1]*20+[2]*20])
assert torch.bincount(m,minlength=3).tolist()==[11,11,10]
assert len(torch.unique(r,dim=0))==32
r,m,_=sample([[0]*100+[1]*2])
assert torch.bincount(m,minlength=3).tolist()==[30,2,0]
r,m,_=sample([[0,1,2],[2]*100,[]])
assert len(r)==35 and torch.bincount(r[:,0].long(),minlength=3).tolist()==[3,32,0]
r1,m1,_=sample([[0]*80+[1]*80], [torch.arange(160)])
r2,m2,_=sample([[0]*80+[1]*80], [torch.full((160,),-1)])
assert torch.equal(r1,r2) and torch.equal(m1,m2)
report={'status':'passed','checks':['config registration','unchanged InterSep loss implementation','three-major balance 11/11/10','no duplicate selected RoIs','exhausted major skipped','per-image 32 cap and empty image','independence from fine labels']}
(work/'validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))

import json
from pathlib import Path
from types import SimpleNamespace
import torch
from mmcv import Config
from mmdet.models.builder import DETECTORS
from allgt_no_sampling import AllGTNoSamplingTransportSLIP
from transport_migration.roi_contrastive import ContrastiveTransportSLIP
work = Path(__file__).resolve().parent
cfg = Config.fromfile(str(work / 'allgt_no_sampling_config.py'))
assert DETECTORS.get(cfg.model.type) is AllGTNoSamplingTransportSLIP
assert AllGTNoSamplingTransportSLIP._intersep_major_prototype_loss is ContrastiveTransportSLIP._intersep_major_prototype_loss
assert cfg.data.samples_per_gpu == 4
assert all(not h['bbox_head']['use_dosl'] for h in [cfg.model.roi_head] + list(cfg.model.extra_roi_heads))
stub = SimpleNamespace(roi_contrastive_mode='intersep_major_prototype', _intersep_major_prototype_loss=lambda x,r,m,i,z:(r,m,i))
labs=[torch.tensor([0]*100+[1]*20+[2]*20),torch.tensor([0]*2192),torch.empty(0,dtype=torch.long)]
boxes=[torch.arange(len(v)*4,dtype=torch.float32).reshape(-1,4) for v in labs]
metas=[{'filename':f'image_{i}'} for i in range(len(labs))]
before=torch.random.get_rng_state().clone()
a=AllGTNoSamplingTransportSLIP._contrastive_losses(stub,[torch.ones(1)],metas,boxes,labs,None)
after=torch.random.get_rng_state()
assert torch.equal(before,after)
assert len(a[0]) == sum(map(len,labs)) == 2332
assert torch.equal(a[0][:,1:],torch.cat(boxes))
assert torch.equal(a[1],torch.cat(labs))
assert torch.bincount(a[0][:,0].long(),minlength=3).tolist()==[140,2192,0]
b=AllGTNoSamplingTransportSLIP._contrastive_losses(stub,[torch.ones(1)],metas,boxes,labs,[torch.full_like(l,-1) for l in labs])
assert all(torch.equal(x,y) for x,y in zip(a,b))
empty=AllGTNoSamplingTransportSLIP._contrastive_losses(stub,[torch.ones(1)],[metas[0]],[boxes[2]],[labs[2]],None)
assert empty[0].shape==(0,5)
report={'status':'passed','selected_rois':2332,'checks':['config registration','unchanged inherited InterSep objective','IntraOrth disabled on all heads','all GT retained including 2192-object image','no RNG consumed by RoI selection','no fine-label dependency','empty-image handling','batch size unchanged']}
(work/'validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))

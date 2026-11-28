"""Train-only, original-checkpoint calibration; no optimization or test metrics."""
import os,sys,json,random,hashlib
from pathlib import Path
from collections import defaultdict
import torch
from torch.nn import functional as F
from mmcv import Config
from mmcv.utils import import_modules_from_strings
from mmcv.runner import load_checkpoint
from transport_migration.compat import install
install()
from mmdet.models import build_detector
from mmdet.apis import set_random_seed
from mmdet.core import bbox_overlaps
from transport_migration.full_train_axes import valid_annotations,boxes_for,image_features,embeddings,digest

base=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
cfg=Config.fromfile(str(base/'config.py'));import_modules_from_strings(**cfg.custom_imports)
set_random_seed(3407,deterministic=True)
data=json.loads(Path(cfg.data.train.ann_file).read_text());by_image=defaultdict(list)
for a in data['annotations']:by_image[a['image_id']].append(a)
infos={i['id']:i for i in data['images']};eligible=[[] for _ in range(3)]
for info in data['images']:
 anns=valid_annotations(info,by_image[info['id']])
 for c in range(3):
  if any(a['category_id']==c+1 and 0<=a.get('domain_id',-1)<[10,48,34][c] for a in anns):eligible[c].append(info['id'])
rng=random.Random(3407);selected=[rng.sample(sorted(ids),128) for ids in eligible]
all_ids=sorted(set(sum(selected,[])))
(out/'selection.json').write_text(json.dumps(dict(seed=3407,images_per_class=128,selected_by_class=selected,union=all_ids),indent=2))
model=build_detector(cfg.model);model.init_weights();load_checkpoint(model,cfg.load_from,map_location='cpu')
model.cuda().eval().requires_grad_(False)
head=model.roi_head.bbox_head;axes=head.frozen_visual_class_axes.float();scales=head.frozen_visual_class_scales.float()
records=[[] for _ in range(3)];noise=[[] for _ in range(3)]
with torch.no_grad():
 for k,image_id in enumerate(all_ids):
  info=infos[image_id];anns=valid_annotations(info,by_image[image_id])
  features,scale,meta=image_features(model,cfg,info)
  boxes=boxes_for(anns,'cuda')*scale
  proposals=model.rpn_head.simple_test_rpn(features,[meta])[0][:,:4]
  # Assign each proposal to its maximum-IoU GT, then take the best proposal per GT.
  overlaps=bbox_overlaps(proposals,boxes)
  quality,assigned=overlaps.max(1)
  for c in range(3):
   if image_id not in selected[c]:continue
   ids=[j for j,a in enumerate(anns) if a['category_id']==c+1 and 0<=a.get('domain_id',-1)<[10,48,34][c]]
   if len(ids)>32:ids=rng.sample(ids,32)
   ids.sort();gt_feat=embeddings(model.roi_head,features,boxes[ids])
   records[c].append(dict(image_id=image_id,fine=torch.tensor([anns[j]['domain_id'] for j in ids]),features=gt_feat.cpu()))
   prop_ids=[];gt_ids=[]
   for local,j in enumerate(ids):
    ix=torch.nonzero((assigned==j)&(quality>=.7),as_tuple=False).flatten()
    if ix.numel():
     # One vote per object, highest-IoU non-appended RPN proposal.
     prop_ids.append(int(ix[quality[ix].argmax()]));gt_ids.append(local)
   if prop_ids:
    pfeat=embeddings(model.roi_head,features,proposals[prop_ids])
    delta=((pfeat-gt_feat[gt_ids])@axes[c]).abs()/scales[c]
    noise[c].extend(delta.cpu().tolist())
  if (k+1)%16==0:print('CALIBRATION',k+1,len(all_ids),'noise_counts',[len(x) for x in noise],flush=True)

similarities=[];summary=[]
for c in range(3):
 rows=records[c];rng.shuffle(rows);sims=[]
 # Four images per calibration batch, matching rank-local batch size.
 for start in range(0,len(rows),4):
  group=rows[start:start+4];z=F.normalize(torch.cat([a['features'] for a in group]),dim=-1)
  fine=torch.cat([a['fine'] for a in group]);im=torch.cat([torch.full((len(a['fine']),),a['image_id']) for a in group])
  allowed=(fine[:,None]!=fine[None,:])&(im[:,None]!=im[None,:])
  sim=z@z.T;nearest=sim.masked_fill(~allowed,-torch.inf).argmax(1);idx=torch.arange(len(z));has=allowed.any(1)
  keep=has&has[nearest]&(nearest[nearest]==idx)&(idx<nearest)
  sims.extend(sim[idx[keep],nearest[keep]].tolist())
 assert len(sims)>=20 and len(noise[c])>=50,(c,len(sims),len(noise[c]))
 t=torch.tensor(sims);n=torch.tensor(noise[c]);tau=float(t.quantile(.25));epsilon=float(n.quantile(.75))
 assert -1<tau<1 and epsilon>0
 summary.append(dict(class_name=['vehicle','ship','plane'][c],pair_count=len(sims),proposal_pair_count=len(noise[c]),similarity_quantiles={str(q):float(t.quantile(q)) for q in [0.,.1,.25,.5,.75,.9,1.]},noise_quantiles={str(q):float(n.quantile(q)) for q in [0.,.25,.5,.75,.9,1.]},similarity_threshold=tau,tolerance=epsilon))
 similarities.append(sims)
torch.save(dict(records=records,similarities=similarities,normalized_projection_noise=noise),out/'calibration_samples.pth')
report=dict(status='passed',split='train only',checkpoint=cfg.load_from,checkpoint_sha256=digest(cfg.load_from),annotation=cfg.data.train.ann_file,annotation_sha256=digest(cfg.data.train.ann_file),axis_sha256=digest(base/'class_visual_axes.pth'),images=len(all_ids),seed=3407,similarity_rule='25th percentile of cross-image different-known-fine mutual nearest GT ROI pairs; 128 images/class; 4 images/batch; <=32 GT/image/class',tolerance_rule='75th percentile of |projection(GT)-projection(best assigned RPN proposal IoU>=0.7)| / unchanged class scale; one vote per selected known GT',classes=summary)
(out/'calibration.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)

import os,json,hashlib
from pathlib import Path
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
torch.set_num_threads(1)
w=Path(__file__).resolve().parents[1]
cache=Path('/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_baseline_ort_fulltrain_axes_test5_20261019/all_train_axes');audit=json.loads((cache/'complete.json').read_text())
payload=torch.load(w/'class_visual_axes.pth',map_location='cpu',weights_only=False);axes=payload['axes'].double()
sums=torch.zeros(3,dtype=torch.float64);squares=sums.clone();counts=torch.zeros(3,dtype=torch.long)
for j,shard in enumerate(audit['shards']):
 for row in torch.load(cache/shard,map_location='cpu',weights_only=False):
  for c in range(3):
   f=row['positive_features'][row['labels']==c+1].double()
   if not len(f):continue
   projections=f@axes[c];sums[c]+=projections.mean();squares[c]+=projections.square().mean();counts[c]+=1
 if j%100==0:print('CALIBRATION',j,'/',len(audit['shards']),flush=True)
assert counts.tolist()==payload['positive_images']
variance=squares/counts-(sums/counts).square();assert bool((variance>1e-6).all()),variance
payload['scales']=variance.sqrt().float();payload['scale_policy']='Centered RMS of initial class-axis projection across all positive GT; equal weight per class-positive image; frozen throughout rotation and training'
payload['projection_means']=(sums/counts).tolist()
torch.save(payload,w/'class_visual_axes.pth')
metadata={k:v for k,v in payload.items() if not torch.is_tensor(v)};metadata.update(scales=payload['scales'].tolist(),axis_norms=payload['axes'].norm(dim=-1).tolist(),sha256=hashlib.sha256((w/'class_visual_axes.pth').read_bytes()).hexdigest())
(w/'class_visual_axes.json').write_text(json.dumps(metadata,indent=2));print(json.dumps(metadata,indent=2))

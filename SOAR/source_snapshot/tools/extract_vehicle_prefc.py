#!/usr/bin/env python3
"""Extract the shared-FC output and final fc_cls embedding for paired geometry."""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
import mmcv
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet.core import bbox2roi
from mmdet.models import build_detector

from tools.build_hard_negative_visual_axis import resize_norm_pad

def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True); p.add_argument('--checkpoint',required=True)
    p.add_argument('--json',required=True); p.add_argument('--image-root',required=True)
    p.add_argument('--test-json'); p.add_argument('--test-image-root')
    p.add_argument('--anchor-manifest'); p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda:0'); return p.parse_args()

def load_model(cfg, path, device):
    model=build_detector(cfg.model); model.init_weights()
    load_checkpoint(model,path,map_location='cpu',strict=False)
    return model.to(device).eval().requires_grad_(False)

def data(path):
    d=json.loads(Path(path).read_text()); by=defaultdict(list)
    for a in d['annotations']: by[a['image_id']].append(a)
    return d,by

@torch.no_grad()
def one(model,cfg,root,info,anns,device):
    image=mmcv.imread(str(Path(root)/info['file_name']))
    tensor,scale,shape,padded=resize_norm_pad(image,cfg)
    boxes=torch.tensor([[a['bbox'][0],a['bbox'][1],a['bbox'][0]+a['bbox'][2],a['bbox'][1]+a['bbox'][3]] for a in anns],dtype=torch.float32,device=device)*scale
    feats=model.extract_feat(tensor.to(device)); head=model.roi_head.bbox_head; ext=model.roi_head.bbox_roi_extractor
    rois=bbox2roi([boxes]); value=ext(feats[:ext.num_inputs],rois); value,_=head._object_style_normalize(value); value=value.flatten(1)
    for layer in head.shared_fcs: value=head.relu(layer(value))
    pre=value.float().cpu().numpy(); final=F.normalize(head.fc_cls(value).float(),dim=-1,eps=1e-6).cpu().numpy()
    return pre,final

def collect(model,cfg,root,infos,by,device):
    pre,final,labels,ids=[],[],[],[]
    for n,info in enumerate(infos):
        anns=[a for a in by[info['id']] if a['category_id']==1 and a.get('domain_id',-1)>=0]
        if anns:
            a,b=one(model,cfg,root,info,anns,device); pre.append(a); final.append(b)
            labels.extend([a0['domain_id'] for a0 in anns]); ids.extend([info['id']]*len(anns))
        if (n+1)%64==0: print('EXTRACT',n+1,'/',len(infos),flush=True)
    return dict(prefc=np.concatenate(pre).astype('float32'),features=np.concatenate(final).astype('float32'),labels=np.asarray(labels,np.int64),image_ids=np.asarray(ids,np.int64))

def main():
    a=parse_args(); cfg=Config.fromfile(a.config); device=torch.device(a.device); d,by=data(a.json)
    infos=d['images']
    if a.anchor_manifest:
        infos=json.loads(Path(a.anchor_manifest).read_text())['images']['vehicle']
    model=load_model(cfg,a.checkpoint,device); print('COLLECT',a.checkpoint,flush=True)
    r=collect(model,cfg,a.image_root,infos,by,device)
    result={f'train_{k}':v for k,v in r.items()}
    if a.test_json:
        td,tby=data(a.test_json); tr=collect(model,cfg,a.test_image_root,td['images'],tby,device)
        result.update({f'test_{k}':v for k,v in tr.items()})
    np.savez_compressed(a.output,**result)
    print('SAVED',a.output,{k:v.shape for k,v in result.items()},flush=True)
if __name__=='__main__': main()

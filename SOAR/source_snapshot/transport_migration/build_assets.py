"""Fit visual axes and fine-group contrasts on 512 TRAIN images per major."""
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import mmcv
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet.models import build_detector
from mmdet.core import bbox2roi,bbox_overlaps
from build_hard_negative_visual_axis import resize_norm_pad,roi_embeddings
from probe_loso_prototype_evidence import balanced_weights
ROOT=Path(__file__).resolve().parent
NAMES=('vehicle','ship','plane')
def main():
    torch.set_num_threads(1)
    cfg=Config.fromfile(str(ROOT/'base_extract.py'))
    model=build_detector(cfg.model);model.init_weights()
    load_checkpoint(model,cfg.load_from,map_location='cpu')
    model=model.cuda().eval()
    manifest=json.loads((ROOT/'assets/anchor_manifest.json').read_text())['images']
    groups=json.loads((ROOT/'assets/fine_groups.json').read_text())
    for ci,name in enumerate(NAMES,1):
        output=ROOT/'assets'/f'{name}_features.npz'
        if output.exists():
            bank=dict(np.load(output))
        else:
            ps=[];ns=[];gs=[];pi=[];ni=[]
            with torch.no_grad():
                for step,row in enumerate(manifest[name],1):
                    anns=row['annotations']
                    target=[a for a in anns if a['category_id']==ci and a['domain_id']>=0]
                    def boxes(rows):
                        return torch.tensor([[a['bbox'][0],a['bbox'][1],a['bbox'][0]+a['bbox'][2],a['bbox'][1]+a['bbox'][3]] for a in rows],device='cuda',dtype=torch.float32).reshape(-1,4)
                    image=mmcv.imread(str(Path(cfg.data.train.img_prefix)/row['file_name']))
                    if image is None:raise FileNotFoundError(row['file_name'])
                    tensor,scale,(h,w),(ph,pw)=resize_norm_pad(image,cfg)
                    allboxes=boxes(anns)*scale; positive=boxes(target)*scale
                    meta=dict(ori_shape=image.shape,img_shape=(h,w,3),pad_shape=(ph,pw,3),scale_factor=np.array([scale]*4,dtype=np.float32),flip=False)
                    feat=model.extract_feat(tensor.cuda())
                    prop=model.rpn_head.simple_test_rpn(feat,[meta])[0]
                    neg=prop[bbox_overlaps(prop[:,:4],allboxes).max(1).values==0,:4][:16]
                    p=roi_embeddings(model,feat,positive,'cuda').cpu().numpy()
                    if len(neg):
                        n=roi_embeddings(model,feat,neg,'cuda').cpu().numpy();ns.append(n);ni.extend([row['id']]*len(n))
                    ps.append(p);gs.extend(a['domain_id'] for a in target);pi.extend([row['id']]*len(p))
                    if step%64==0:print(name,step,len(manifest[name]),flush=True)
            bank=dict(positives=np.concatenate(ps),negatives=np.concatenate(ns),groups=np.asarray(gs),positive_image_ids=np.asarray(pi),negative_image_ids=np.asarray(ni))
            np.savez_compressed(output,**bank)
        p,n,g,pi,ni=[bank[k] for k in ('positives','negatives','groups','positive_image_ids','negative_image_ids')]
        wp,wn=balanced_weights(g,pi,ni)
        normalize=lambda x:x/np.linalg.norm(x)
        pos=normalize(np.average(p,axis=0,weights=wp));neg=normalize(np.average(n,axis=0,weights=wn));axis=normalize(pos-neg)
        torch.save(dict(axis=torch.tensor(axis,dtype=torch.float32),pos_proto=torch.tensor(pos,dtype=torch.float32),neg_proto=torch.tensor(neg,dtype=torch.float32),split='train only'),ROOT/'assets'/f'{name}_axis.pth')
        with torch.no_grad():text=model.extract_text_embedding([name],device='cuda',train_mode=False).float().cpu().numpy()
        text=text/np.linalg.norm(text,axis=1,keepdims=True)
        matrix=np.stack((axis,pos+neg,text[0],text[1]),axis=1).astype(np.float64)
        assert np.linalg.matrix_rank(matrix)==4
        u=np.linalg.qr(matrix)[0]
        means=[]
        for d in range(len(groups[name])):
            mask=g==d; ids=pi[mask]
            assert mask.any(),(name,d)
            means.append(np.stack([p[mask][ids==i].mean(0) for i in np.unique(ids)]).mean(0))
        means=np.asarray(means,dtype=np.float64)
        contrast=(means-means.mean(0)).T
        residual=contrast-u@(u.T@contrast)
        rank=min(len(means)-1,np.linalg.matrix_rank(residual))
        q=np.linalg.svd(residual,full_matrices=False)[0][:,:rank]
        assert np.linalg.norm(u.T@q)<1e-7
        payload=dict(basis=q.tolist(),task_basis=u.tolist(),group_means=means.tolist(),rank=int(rank),split='train only',groups=[c['id'] for c in groups[name]])
        (ROOT/'assets'/f'{name}_basis.json').write_text(json.dumps(payload))
        print('ASSETS_READY',name,'rank',rank,'positives',len(p),'negatives',len(n),flush=True)
if __name__=='__main__':main()

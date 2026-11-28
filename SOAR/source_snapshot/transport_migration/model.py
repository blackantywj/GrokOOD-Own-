"""Three binary paired-axis branches sharing the foundation and RPN.

Each branch preserves the reference binary loss and rank-four task plane.
Missing fine labels fall back to the first-level category for detection and
CON. Only annotated seen leaf labels enter fine-pair IntraOrth.
"""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from mmdet.models.builder import DETECTORS, HEADS, build_head
from mmdet.models.SLIP_RS.slip_rs import SLIP_RS
from mmdet.models.SLIP_RS.prototype_even_readout_head import PrototypeEvenReadoutBBoxHead
from mmdet.models.SLIP_RS.prototype_dual_output_head import PrototypeDualOutputBBoxHead
from mmdet.datasets.builder import DATASETS
from mmdet.datasets.rs_dataset import RS_Dataset

NAMES = ('vehicle', 'ship', 'plane')

@DATASETS.register_module()
class TransportDataset(RS_Dataset):
    def _parse_ann_info(self, img_info, ann_info):
        boxes, labels, domains, ignored = [], [], [], []
        for ann in ann_info:
            if ann.get('ignore', False): continue
            x, y, w, h = ann['bbox']
            iw=max(0,min(x+w,img_info['width'])-max(x,0))
            ih=max(0,min(y+h,img_info['height'])-max(y,0))
            if iw*ih==0 or ann['area']<=0 or w<1 or h<1: continue
            if ann['category_id'] not in self.cat_ids: continue
            box=[x,y,x+w,y+h]
            if ann.get('iscrowd',False): ignored.append(box)
            else:
                boxes.append(box)
                labels.append(self.cat2label[ann['category_id']])
                domains.append(ann.get('domain_id',-1))
        return dict(
            bboxes=np.asarray(boxes,dtype=np.float32).reshape(-1,4),
            labels=np.asarray(labels,dtype=np.int64),
            domains=np.asarray(domains,dtype=np.int64),
            texts=list(NAMES),
            bboxes_ignore=np.asarray(ignored,dtype=np.float32).reshape(-1,4))

@HEADS.register_module()
class TransportEvenHead(PrototypeEvenReadoutBBoxHead):
    def __init__(self, *args, private_group_basis_path, **kwargs):
        PrototypeDualOutputBBoxHead.__init__(self,*args,**kwargs)
        bank=json.loads(Path(private_group_basis_path).read_text())
        q=torch.tensor(bank['basis'],dtype=torch.float32)
        u=torch.tensor(bank['task_basis'],dtype=torch.float32)
        means=torch.tensor(bank['group_means'],dtype=torch.float64)
        rank=bank['rank']; count=len(self.dosl_group_prompts)
        assert means.shape==(count,512) and q.shape==(512,rank) and u.shape==(512,4)
        assert 0<rank<=count-1
        assert torch.allclose(q.T@q,torch.eye(rank),atol=1e-5)
        assert (u.T@q).norm()<1e-5
        self.register_buffer('private_group_basis',q)
        self.register_buffer('private_group_task_basis',u)
        self.register_buffer('private_group_means',means)
        self.private_task_readout=nn.Parameter(torch.zeros(4,rank))

    @torch.no_grad()
    def _prepare(self, texts):
        already_ready=bool(self.dual_ready)
        PrototypeDualOutputBBoxHead._prepare(self,texts)
        if already_ready: return
        with torch.autocast(device_type=self.dual_basis.device.type,enabled=False):
            u=torch.linalg.qr(self.dual_basis.double(),mode='reduced').Q
            means=self.private_group_means.double()
            residual=(means-means.mean(0)).T
            residual=residual-u@(u.T@residual)
            rank=self.private_group_basis.shape[1]
            if int(torch.linalg.matrix_rank(residual))<rank:
                raise ValueError('Runtime fine-group contrast rank is too small')
            q=torch.linalg.svd(residual,full_matrices=False).U[:,:rank]
            pivots=q.abs().argmax(0)
            q*=torch.sign(q[pivots,torch.arange(rank,device=q.device)])[None]
            if float((u.T@q).norm())>=1e-7:
                raise ValueError('Private group basis is not orthogonal to task plane')
            self.private_group_basis.copy_(q.float())

    def loss_dosl(self, embeddings, scores, labels, assigned, gt_domains,
                  anchors, ood=None, individual=None, quality=None,
                  intraorth_embedding_list=None, **kwargs):
        original_embeddings=embeddings
        original_count=[len(x) for x in assigned]
        selected=[]; positive_selected=[]; fine_assigned=[]; fine_quality=[]
        for i,ids in enumerate(assigned):
            ids=ids.long()
            known=gt_domains[i][ids]>=0
            foreground=torch.nonzero(known,as_tuple=False).flatten()
            positive_selected.append(foreground)
            background=torch.arange(len(ids),len(labels[i]),device=ids.device)
            selected.append(torch.cat((foreground,background)))
            fine_assigned.append(ids[foreground])
            if quality is not None: fine_quality.append(quality[i][foreground])
        def filter_rows(values):
            if values is None:return None
            return [v[index] if v is not None else None for v,index in zip(values,selected)]
        fine_embeddings=filter_rows(embeddings)
        fine_scores=filter_rows(scores)
        fine_labels=[]
        for i,index in enumerate(selected):
            fine_labels.append(labels[i][index])
        for key in ('intraorth_embedding_list','style_embedding_list','roi_feature_map_list',
                    'shared_embedding_list','vehicle_embedding_list','fine_embedding_list',
                    'teacher_cls_score_list','teacher_dosl_embedding_list'):
            if kwargs.get(key) is not None: kwargs[key]=filter_rows(kwargs[key])
        if intraorth_embedding_list is not None: intraorth_embedding_list=filter_rows(intraorth_embedding_list)
        if individual is not None: individual=filter_rows(individual)
        if ood is not None: ood=filter_rows(ood)
        if kwargs.get('pos_gt_bboxes_list') is not None:
            kwargs['pos_gt_bboxes_list']=[v[index] for v,index in zip(kwargs['pos_gt_bboxes_list'],positive_selected)]
        result=super().loss_dosl(fine_embeddings,fine_scores,fine_labels,
            fine_assigned,gt_domains,anchors,ood,individual,fine_quality,
            intraorth_embedding_list=intraorth_embedding_list,**kwargs)
        all_positive=[]
        for emb,count in zip(original_embeddings,original_count):
            if count:all_positive.append(emb[:count].float())
        if all_positive:
            unit=F.normalize(torch.cat(all_positive),dim=-1,eps=1e-6)
            generic=F.normalize(anchors['generic'].float(),dim=0,eps=1e-6)
            con=(1-(unit*generic).sum(-1)).mean()
            result['loss_dosl_con']=con*self.dosl_lambda_con*self._dosl_scale()
        return result

@DETECTORS.register_module()
class TransportSLIP(SLIP_RS):
    def __init__(self,*args,extra_roi_heads,domain_counts,**kwargs):
        super().__init__(*args,**kwargs)
        self.domain_counts=list(domain_counts)
        self.extra_roi_heads=nn.ModuleList()
        for config in extra_roi_heads:
            config=copy.deepcopy(config)
            config.update(train_cfg=self.train_cfg.rcnn,test_cfg=self.test_cfg.rcnn)
            self.extra_roi_heads.append(build_head(config))
        # Partial labels remain coarse detection positives. Never clamp an
        # unknown fine label to group zero when enabling the plain head's IntraOrth.
        for head in self.branches:
            head.bbox_head.preserve_missing_domains = True

    @property
    def branches(self): return [self.roi_head,*self.extra_roi_heads]

    def _load_from_state_dict(self,state_dict,prefix,*args,**kwargs):
        # Foundation checkpoints contain a single head. Initialize all three
        # from the same pretrained detector; trained checkpoints retain each.
        for i in range(2):
            dest=prefix+f'extra_roi_heads.{i}.'
            if not any(k.startswith(dest) for k in state_dict):
                source=prefix+'roi_head.'
                for k,v in list(state_dict.items()):
                    if k.startswith(source): state_dict[dest+k[len(source):]]=v
        return super()._load_from_state_dict(state_dict,prefix,*args,**kwargs)

    def set_epoch(self,epoch):
        super().set_epoch(epoch)
        for h in self.extra_roi_heads: h.set_epoch(epoch)

    def branch_anchors(self,index,device):
        # Reuse the source text-anchor construction with the selected head.
        head=self.roi_head
        try:
            self.roi_head=self.branches[index]
            return super().extract_dosl_text_anchors(device)
        finally: self.roi_head=head

    def roi_head_loss(self,x,img_metas,proposal_list,gt_bboxes,gt_labels,
                      text_prompts,gt_bboxes_ignore,gt_domains=None,**kwargs):
        losses={}
        for c,(name,head) in enumerate(zip(NAMES,self.branches)):
            masks=[lab==c for lab in gt_labels]
            boxes=[b[m] for b,m in zip(gt_bboxes,masks)]
            labels=[l[m]*0 for l,m in zip(gt_labels,masks)]
            domains=[d[m] for d,m in zip(gt_domains,masks)]
            ignores=[]
            for i,(b,m) in enumerate(zip(gt_bboxes,masks)):
                ignore=b[~m]
                if gt_bboxes_ignore is not None:
                    ignore=torch.cat((ignore,gt_bboxes_ignore[i]))
                ignores.append(ignore)
            texts=self.extract_text_embedding([name],x[0].device,False)
            out=head.forward_train(x,img_metas,proposal_list,boxes,labels,
                [texts]*len(boxes),gt_bboxes_ignore=ignores,gt_domains=domains,
                dosl_text_anchors=self.branch_anchors(c,x[0].device))
            for k,v in out.items():
                losses[name+'_'+k]=v/3 if 'loss' in k else v
        return losses

    def simple_test(self,img,img_metas,rescale=False,text_prompts=None,**kwargs):
        x=self.extract_feat(img)
        proposals=self.rpn_head.simple_test_rpn(x,img_metas)
        results=[[] for _ in img_metas]
        for name,head in zip(NAMES,self.branches):
            texts=self.extract_text_embedding([name],x[0].device,False)
            output=head.simple_test(x,proposals,texts,img_metas,rescale=rescale)
            for target,pred in zip(results,output): target.append(pred[0])
        return results

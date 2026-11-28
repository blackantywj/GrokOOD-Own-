"""Read-only GT/proposal selection and exact best28 branch capture."""
import numpy as np
import torch
from torch.nn import functional as F

KINDS={0:'gt',1:'current_best',2:'current_boundary_positive',3:'current_background',
       4:'initial_best',5:'initial_background'}


def select_records(gt,proposals):
    """Assign each proposal to its maximum-IoU GT before per-GT selection.

    Retain the best overlapping assigned proposal and the lowest-IoU assigned
    positive (IoU>=.5) per GT. Background is the top16 RPN objectness among
    strictly IoU-zero proposals. No GT-injected proposals or invented matches.
    """
    from mmdet.core import bbox_overlaps
    if gt.ndim!=2 or gt.shape[1]!=4 or proposals.ndim!=2 or proposals.shape[1]!=5:
        raise ValueError('Require GT Nx4 and RPN proposals Mx5 including objectness')
    if not torch.isfinite(gt).all() or not torch.isfinite(proposals).all():
        raise ValueError('Nonfinite boxes or objectness')
    boxes=[gt]; kinds=[gt.new_zeros(len(gt),dtype=torch.long)]
    indices=[torch.arange(len(gt),device=gt.device)]; overlaps=[gt.new_ones(len(gt))]
    if len(proposals):
        matrix=bbox_overlaps(proposals[:,:4],gt)
        if len(gt):
            best_iou,assignment=matrix.max(1)
            for kind in (1,2):
                chosen,chosen_gt=[],[]
                for j in range(len(gt)):
                    valid=(assignment==j)&(best_iou>0)
                    if kind==2:
                        valid &= best_iou>=.5
                    ix=torch.where(valid)[0]
                    if len(ix):
                        position=best_iou[ix].argmax() if kind==1 else best_iou[ix].argmin()
                        chosen.append(ix[position]);chosen_gt.append(j)
                if chosen:
                    ix=torch.stack(chosen)
                    boxes.append(proposals[ix,:4]);kinds.append(torch.full_like(ix,kind))
                    indices.append(torch.tensor(chosen_gt,device=gt.device));overlaps.append(best_iou[ix])
        else:
            best_iou=proposals.new_zeros(len(proposals))
        neg=torch.where(best_iou==0)[0]
        order=torch.argsort(proposals[neg,4],descending=True,stable=True)[:16]
        neg=neg[order]
        if len(neg):
            boxes.append(proposals[neg,:4]);kinds.append(torch.full_like(neg,3))
            indices.append(torch.full_like(neg,-1));overlaps.append(best_iou[neg])
    return dict(boxes=torch.cat(boxes),kind=torch.cat(kinds),gt_index=torch.cat(indices),
                iou=torch.cat(overlaps))


def append_initial_records(current,initial):
    result={k:[v] for k,v in current.items()}
    for source_kind,new_kind in ((1,4),(3,5)):
        mask=initial['kind']==source_kind
        for key in result:
            value=initial[key][mask].to(current[key].device)
            result[key].append(torch.full_like(value,new_kind) if key=='kind' else value)
    return {k:torch.cat(v) for k,v in result.items()}


def capture_components(head,roi,texts,rois):
    """Capture REAL fused output plus raw encoders, without changing outputs.

    The fc_cls composition hook has already run when this observer fires.
    Recompute its raw Linear output with the same autocast state, then require
    exact best28 fusion reconstruction and exact repeated-call equality.
    """
    if torch.is_grad_enabled() or head.training:
        raise RuntimeError('Component observation requires no-grad evaluation')
    if type(head).__name__!='PrototypeEvenReadoutBBoxHead':
        raise ValueError('Only the audited fixed best28 composition is supported')
    records=[]
    def observe(module,inputs,output):
        private=F.linear(inputs[0],module.weight,module.bias)
        common=head._common
        if common is None:
            raise RuntimeError('Common encoder capture outside active forward')
        with torch.autocast(device_type=private.device.type,enabled=False):
            p,c=private.float(),common.float()
            u,b=head.dual_basis.float(),head.private_group_basis.float()
            combined=p+((c-p)@u)@u.T
            residual=p-(p@u)@u.T
            correction=((residual@b).abs()@head.private_task_readout.float().T)@u.T
        rebuilt=combined.to(private.dtype)+correction.to(private.dtype)
        torch.testing.assert_close(rebuilt,output,atol=0,rtol=0)
        records.append(dict(private_raw=private.detach().clone(),common_raw=common.detach().clone(),
                            factual=output.detach().clone()))
    handle=head.fc_cls.register_forward_hook(observe)
    try:
        logits,bbox=head.forward_test(roi,texts,rois)
    finally:
        handle.remove()
    if len(records)!=2:
        raise RuntimeError('Expected two historical fc_cls calls')
    for name in records[0]:
        torch.testing.assert_close(records[0][name],records[1][name],atol=0,rtol=0)
    factual=records[0]['factual']
    t=texts/texts.norm(dim=1,keepdim=True).clamp_min(1e-6)
    expected=head.logit_scale.exp()*(factual/factual.norm(dim=1,keepdim=True).clamp_min(1e-6))@t.T
    torch.testing.assert_close(expected,logits,atol=0,rtol=0)
    result={k:v.cpu().numpy().copy() for k,v in records[0].items()}
    result['logits']=logits.detach().float().cpu().numpy().copy()
    result['bbox_delta']=bbox.detach().float().cpu().numpy().copy()
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError('Nonfinite branch observations')
    return result


def paired_geometry(cache):
    """Descriptive paired GT-proposal changes, never fits a classifier."""
    u=np.asarray(cache['task_basis'],dtype=float)
    p=np.asarray(cache['private_raw'],dtype=float)
    c=np.asarray(cache['common_raw'],dtype=float)@u
    r=p-(p@u)@u.T
    kind,group,images,gt=[cache[k] for k in ('kind','group','image_id','gt_index')]
    index={(int(images[i]),int(gt[i])):i for i in np.where(kind==0)[0]}
    def cosine(a,b):
        return np.sum(a*b,axis=1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-12)
    result={}
    for g in np.unique(group[group>=0]):
        total=int(((kind==0)&(group==g)).sum())
        rows={}
        for k in (1,2,4):
            q=np.where((kind==k)&(group==g))[0]
            target=np.array([index[(int(images[i]),int(gt[i]))] for i in q],dtype=int)
            if not len(q):
                rows[KINDS[k]]=dict(pairs=0,total_gt=total)
                continue
            old,new=cache['logits'][target,0],cache['logits'][q,0]
            rows[KINDS[k]]=dict(pairs=len(q),images=len(np.unique(images[q])),total_gt=total,
                mean_iou=float(cache['iou'][q].mean()),fraction_iou50=float((cache['iou'][q]>=.5).mean()),
                gt_mean_logit=float(old.mean()),proposal_mean_logit=float(new.mean()),
                mean_logit_change=float((new-old).mean()),fraction_logit_decreased=float((new<old).mean()),
                common_cosine=float(cosine(c[q],c[target]).mean()),
                private_cosine=float(cosine(r[q],r[target]).mean()),
                factual_cosine=float(cosine(cache['factual'][q].astype(float),cache['factual'][target].astype(float)).mean()))
        result[int(g)]=rows
    return result

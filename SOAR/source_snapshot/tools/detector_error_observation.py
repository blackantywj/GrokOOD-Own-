"""Single-vehicle greedy matching and exact post-NMS row correspondence."""
import numpy as np

ERROR_NAMES={0:'true_positive',1:'pure_background',2:'localization',3:'duplicate'}


def match_errors(iou,scores,thresholds=np.linspace(.5,.95,10)):
    iou=np.asarray(iou,dtype=float);scores=np.asarray(scores,dtype=float)
    if iou.ndim!=2 or scores.shape!=(len(iou),) or not np.isfinite(iou).all() or not np.isfinite(scores).all():
        raise ValueError('Finite detection-by-GT IoUs and aligned scores required')
    if (iou<0).any() or (iou>1+1e-6).any():
        raise ValueError('IoUs must lie in [0,1]')
    statuses=np.ones((len(iou),len(thresholds)),dtype=np.int8)
    matched=np.full(statuses.shape,-1,dtype=np.int64)
    best=iou.max(1) if iou.shape[1] else np.zeros(len(iou))
    nearest=iou.argmax(1) if iou.shape[1] else np.full(len(iou),-1,dtype=np.int64)
    order=np.argsort(-scores,kind='stable')
    for k,thr in enumerate(thresholds):
        used=np.zeros(iou.shape[1],dtype=bool)
        for i in order:
            eligible=np.flatnonzero((iou[i]>=thr)&~used)
            if len(eligible):
                # COCO non-crowd matching uses a later GT on exact IoU ties.
                values=iou[i,eligible];j=eligible[np.where(values==values.max())[0][-1]]
                used[j]=True;statuses[i,k]=0;matched[i,k]=j
            elif best[i]>=thr:
                statuses[i,k]=3
            elif best[i]>0:
                statuses[i,k]=2
    return dict(status=statuses,matched_gt=matched,best_iou=best.astype(np.float32),nearest_gt=nearest)


def checked_nms_indices(boxes,scores,dets,labels,indices):
    import torch
    assert boxes.shape[1]==4 and scores.shape==(len(boxes),2)
    assert torch.all(labels==0) and len(torch.unique(indices))==len(indices)
    torch.testing.assert_close(boxes[indices],dets[:,:4],atol=0,rtol=0)
    torch.testing.assert_close(scores[indices,0],dets[:,4],atol=0,rtol=0)
    return indices

"""Class-specific hard background: IoU-zero to every annotation, class-logit top-k."""
import torch
from mmdet.core import bbox_overlaps


def select_highconfidence_per_class(boxes, logits, k=16, nms_iou=0.5):
    """Filter FIRST, then deterministic per-class NMS and cap; never fill."""
    assert boxes.shape == (len(logits), 4)
    assert logits.ndim == 2 and logits.shape[1] == 4
    assert torch.isfinite(logits).all() and torch.isfinite(boxes).all()
    assert k > 0 and 0 <= nms_iou <= 1
    selected = []
    for c in range(3):
        # sigmoid is monotonic: p_c>=0.5 iff z_c>=0, p_c>p_bg iff z_c>z_bg.
        eligible = torch.nonzero((logits[:, c] >= 0) &
                                 (logits[:, c] > logits[:, 3]), as_tuple=False).flatten()
        order = eligible[torch.argsort(logits[eligible, c], descending=True, stable=True)]
        keep = []
        while order.numel() and len(keep) < k:
            current = order[0]
            keep.append(current)
            rest = order[1:]
            if not rest.numel():
                break
            overlaps = bbox_overlaps(boxes[current].unsqueeze(0), boxes[rest]).flatten()
            order = rest[overlaps <= nms_iou]
        selected.append(torch.stack(keep) if keep else eligible[:0])
    return selected


def background_candidates(boxes, all_gt):
    maximum = boxes.new_zeros(len(boxes))
    for chunk in all_gt.split(256):
        if len(chunk) and len(boxes):
            maximum = torch.maximum(maximum, bbox_overlaps(boxes, chunk).max(1).values)
    return boxes[maximum == 0]


def select_per_class(logits, k=16):
    assert logits.ndim == 2 and logits.shape[1] == 4
    assert torch.isfinite(logits).all()
    # Stable sorting gives deterministic tie handling. Background output is
    # not subtracted: rank by the actual class score, monotonic with sigmoid.
    return [torch.argsort(logits[:, c], descending=True, stable=True)[:k]
            for c in range(3)]

"""Frozen-detector, set-conditioned detection quality (no CON/IntraOrth edits).

Inputs are inference RPN candidates, not injected GT/sampled positive RoIs.
GT enters targets only. Score permutation preserves the eligible multiset.
"""
import math

from scipy.optimize import linear_sum_assignment
import torch
from torch import nn
from torch.nn import functional as F

STATES = ('accurate', 'localization', 'duplicate', 'background')


def overlaps(a, b):
    wh = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) -
          torch.maximum(a[:, None, :2], b[None, :, :2])).clamp_min(0)
    inter = wh.prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    return inter / (area_a[:, None] + area_b[None, :] - inter).clamp_min(1e-12)


@torch.no_grad()
def detection_targets(boxes, gt):
    """One-to-one max cardinality then IoU, with four quality states.

    Matching is over decoded eligible boxes and source GT. At equal assignment
    cost SciPy deterministically uses the input row order; no GT is injected.
    Matched q is the fraction of evaluation IoUs .50:.05:.95 satisfied.
    """
    boxes, gt = boxes.detach().float(), gt.detach().float()
    n = len(boxes)
    target = boxes.new_zeros((n, 4))
    owner = torch.full((n,), -1, device=boxes.device, dtype=torch.long)
    matched = torch.zeros(n, device=boxes.device, dtype=torch.bool)
    if not n or not len(gt):
        target[:, 3] = 1
        return dict(target=target, owner=owner, matched=matched,
                    best_iou=boxes.new_zeros(n), matched_iou=boxes.new_zeros(n))
    iou = overlaps(boxes, gt)
    best, nearest = iou.max(1)
    owner[best > 0] = nearest[best > 0]
    # Bonus dominates the sum of all possible IoUs: cardinality comes first.
    valid = iou >= .5
    utility = valid.float() * (min(n, len(gt)) + 1 + iou)
    rows, cols = linear_sum_assignment(-utility.cpu().numpy())
    rows = torch.as_tensor(rows, device=boxes.device)
    cols = torch.as_tensor(cols, device=boxes.device)
    use = valid[rows, cols]
    rows, cols = rows[use], cols[use]
    matched[rows] = True
    owner[rows] = cols
    target[best == 0, 3] = 1
    target[(best > 0) & (best < .5), 1] = 1
    target[best >= .5, 2] = 1
    assigned = boxes.new_zeros(n)
    assigned[rows] = iou[rows, cols]
    thresholds = torch.arange(50, 100, 5, device=boxes.device) / 100
    q = (assigned[rows, None] >= thresholds).float().mean(1)
    target[rows] = 0
    target[rows, 0], target[rows, 1] = q, 1 - q
    return dict(target=target, owner=owner, matched=matched,
                best_iou=best, matched_iou=assigned)


def permute_scores(scores, order_signal, threshold):
    """Reassign original eligible values; preserve ties at identity initialization."""
    if scores.ndim != 1 or order_signal.shape != scores.shape:
        raise ValueError('Aligned one-dimensional scores and ranking required')
    if not torch.isfinite(scores).all() or not torch.isfinite(order_signal).all():
        raise ValueError('Nonfinite scores/ranking')
    eligible = torch.where(scores > threshold)[0]
    result = scores.clone()
    # Retain the original ordering when FP32/clamped rank signals tie, even
    # for sigmoid scores extremely close to one.
    original_order = eligible[torch.argsort(scores[eligible], descending=True, stable=True)]
    ranked = original_order[torch.argsort(
        order_signal[original_order], descending=True, stable=True)]
    result[ranked] = torch.sort(scores[eligible], descending=True, stable=True).values
    return result


class CandidateCompetition(nn.Module):
    """Spatial features + overlap-context attention + four learned prototypes.

    Architecture widths are fixed, not searched. All detector inputs detach.
    The residual output starts at zero: initialization gives original ordering.
    """
    def __init__(self, channels=256, roi_size=7, width=64):
        super().__init__()
        self.spatial = nn.Sequential(nn.Conv2d(channels, 16, 1), nn.GELU(),
                                     nn.Flatten(), nn.Linear(16 * roi_size**2, width))
        self.geometry = nn.Linear(6, width)
        self.norm = nn.LayerNorm(width)
        self.query, self.key, self.value = [nn.Linear(width, width) for _ in range(3)]
        self.relative = nn.Linear(5, 1, bias=False)
        self.context_norm = nn.LayerNorm(width)
        self.prototypes = nn.Parameter(torch.randn(4, width) / math.sqrt(width))
        self.readout = nn.Linear(width + 4, 4)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, roi, boxes, scores, objectness, image_hw, nms_threshold):
        roi, boxes, scores, objectness = [x.detach().float()
                                         for x in (roi, boxes, scores, objectness)]
        n = len(boxes)
        if roi.shape[0] != n or scores.shape != (n,) or objectness.shape != (n,):
            raise ValueError('Candidate feature/geometry/score rows must align')
        if not n:
            zero = sum(p.sum() * 0 for p in self.parameters())
            return dict(logits=zero.expand(0, 4), ranking=zero.expand(0),
                        prototype_cosine=zero.expand(0, 4), neighbors=scores,
                        correction_rms=zero)
        h, w = image_hw[:2]
        size = (boxes[:, 2:] - boxes[:, :2]).clamp_min(1e-6)
        center = (boxes[:, 2:] + boxes[:, :2]) / 2
        scale = boxes.new_tensor([w, h])
        geometric = torch.cat((center / scale, (size / scale).log(),
                               scores[:, None], objectness[:, None]), 1)
        features = self.norm(self.spatial(roi) + self.geometry(geometric))
        iou = overlaps(boxes, boxes)
        adjacency = iou > nms_threshold
        adjacency.fill_diagonal_(True)
        # Work only on NMS-overlap neighbours after producing the N-by-N IoU
        # matrix. This avoids materializing a dense N-by-N-by-5 geometry
        # tensor and dense attention activations for up to 3000 proposals.
        rows, cols = torch.where(adjacency)
        relative_center = (center[cols] - center[rows]) / size[rows]
        relative_size = (size[cols] / size[rows]).log()
        relative = torch.cat((relative_center, relative_size,
                              iou[rows, cols, None]), -1)
        query, key = self.query(features), self.key(features)
        edge_logits = ((query[rows] * key[cols]).sum(1) /
                       math.sqrt(features.shape[1]) +
                       self.relative(relative).squeeze(-1))
        row_max = edge_logits.new_full((n,), -torch.inf)
        row_max.scatter_reduce_(0, rows, edge_logits, reduce='amax',
                                include_self=True)
        edge_weights = (edge_logits - row_max[rows]).exp()
        row_sum = edge_logits.new_zeros(n).scatter_add_(0, rows, edge_weights)
        edge_weights = edge_weights / row_sum[rows].clamp_min(1e-12)
        values = self.value(features)
        context = values.new_zeros((n, values.shape[1]))
        context.index_add_(0, rows, values[cols] * edge_weights[:, None])
        contextual = self.context_norm(features + context)
        similarity = F.normalize(contextual, dim=1) @ F.normalize(self.prototypes, dim=1).T
        residual = self.readout(torch.cat((contextual, similarity), 1))
        p = scores.clamp(1e-6, 1 - 1e-6)
        base = torch.stack((torch.logit(p), p * 0, p * 0, p * 0), 1)
        logits = base + residual
        return dict(logits=logits, ranking=F.log_softmax(logits, 1)[:, 0],
                    prototype_cosine=similarity, neighbors=adjacency.sum(1),
                    correction_rms=residual.square().mean().sqrt())


def competition_loss(output, targets):
    """One fixed soft cross-entropy, normalized once over ALL candidate rows.

    Background, localization and duplicate rows are included, no additional
    positive-pair hinge, no group reweighting. The caller image-averages.
    """
    logits = output['logits']
    target = targets['target'].detach().to(logits)
    if not len(logits):
        return logits.sum() * 0
    if target.shape != logits.shape or not torch.allclose(target.sum(1), target.new_ones(len(target))):
        raise ValueError('Four-state target mass must sum to one per candidate')
    return -(target * F.log_softmax(logits, 1)).sum(1).mean()

"""CPU-only audit of encoded bbox-loss directions versus decoded IoU.

This is a diagnostic on a frozen TRAIN error cache.  It does not update a
model, fit a readout, inspect the freight TEST annotations, or change IntraOrth.
The cache contains post-NMS rows, so the result is evidence about a saved
candidate population, not the sampler's training distribution.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mmcv import Config
from mmdet.core import bbox_overlaps, build_bbox_coder
from mmdet.models.losses import GIoULoss, L1Loss


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = ROOT / "work_dirs/sliprs_l_vehicle_freight_boundaryprobe_polyak_e1_20261009/polyak_final_detector_errors.npz"
DEFAULT_CONFIG = ROOT / "sliprs_configs/slip-rs_convnext-l_vehicle_freight_protoevenreadout_polyak_e1_20260927.py"
DEFAULT_ANNOTATION = ROOT.parent / "ATR-UMOD/vehicle_finetune/annotations_dosl.json"
GROUP_NAMES = {0: "car", 1: "van", 2: "truck", 3: "bus"}
STATUS_NAMES = {0: "true_positive", 1: "pure_background", 2: "localization", 3: "duplicate"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _image_shapes(config_path: Path, annotation_path: Path, image_ids: np.ndarray):
    cfg = Config.fromfile(str(config_path))
    annotation = json.loads(annotation_path.read_text())
    infos = {int(x["id"]): x for x in annotation["images"]}
    resize = [x for x in cfg.data.train.pipeline if x["type"] == "Resize"]
    if len(resize) != 1 or not resize[0].get("keep_ratio", False):
        raise ValueError("expected one keep_ratio Resize in the reference config")
    target = tuple(resize[0]["img_scale"])
    from mmcv.image.geometric import rescale_size
    result = {}
    for image_id in np.unique(image_ids):
        info = infos[int(image_id)]
        (width, height), _ = rescale_size(
            (info["width"], info["height"]), target, return_scale=True)
        result[int(image_id)] = (int(height), int(width))
    return cfg, result


def decode_deltas(proposals: torch.Tensor, deltas: torch.Tensor,
                  max_shape: tuple[int, int], coder) -> torch.Tensor:
    """Differentiable equivalent of DeltaXYWHBBoxCoder.decode for Nx4 rows."""
    means = deltas.new_tensor(coder.means).view(1, 4)
    stds = deltas.new_tensor(coder.stds).view(1, 4)
    d = deltas * stds + means
    pxy = (proposals[:, :2] + proposals[:, 2:]) * 0.5
    pwh = proposals[:, 2:] - proposals[:, :2]
    dxy = d[:, :2]
    dwh = d[:, 2:].clamp(min=-float(np.abs(np.log(16 / 1000))),
                          max=float(np.abs(np.log(16 / 1000))))
    gxy = pxy + pwh * dxy
    gwh = pwh * dwh.exp()
    out = torch.cat((gxy - gwh * 0.5, gxy + gwh * 0.5), dim=1)
    if coder.clip_border:
        height, width = max_shape
        out = torch.cat((out[:, 0:1].clamp(0, width),
                         out[:, 1:2].clamp(0, height),
                         out[:, 2:3].clamp(0, width),
                         out[:, 3:4].clamp(0, height)), dim=1)
    return out


def giou_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Use the repository implementation so this audit cannot silently test a
    # different geometry loss than the candidate objective would use.
    return GIoULoss(reduction='none')(pred, target)


def _decode_all(raw: torch.Tensor, delta: torch.Tensor, image_ids: np.ndarray,
                shapes, coder) -> torch.Tensor:
    pieces = []
    for image_id in np.unique(image_ids):
        indices = np.flatnonzero(image_ids == image_id)
        ix = torch.as_tensor(indices, dtype=torch.long, device=raw.device)
        pieces.append((indices, decode_deltas(raw[ix], delta[ix], shapes[int(image_id)], coder)))
    out = raw.new_empty((len(raw), 4))
    for indices, value in pieces:
        out[torch.as_tensor(indices, dtype=torch.long, device=raw.device)] = value
    return out


def _finite_grad(loss: torch.Tensor, variable: torch.Tensor) -> torch.Tensor:
    grad = torch.autograd.grad(loss.sum(), variable, retain_graph=True, allow_unused=False)[0]
    return grad


def compare_bbox_objectives(proposals, predictions, gt_boxes, coder=None,
                            max_shape=None, image_ids=None, max_shapes=None,
                            weights=None):
    """Return per-row local gradient evidence for the two objectives.

    ``predictions`` is cloned before enabling autograd.  The caller's tensor
    therefore receives no gradient.  Rows whose IoU or either gradient norm is
    numerically unusable are retained with finite zero diagnostics and a false
    validity flag rather than silently discarded.
    """
    proposals = torch.as_tensor(proposals, dtype=torch.float32)
    predictions = torch.as_tensor(predictions, dtype=torch.float32).clone().detach().requires_grad_(True)
    gt_boxes = torch.as_tensor(gt_boxes, dtype=torch.float32)
    n = predictions.shape[0]
    if proposals.shape != (n, 4) or gt_boxes.shape != (n, 4):
        raise ValueError("proposals, predictions and gt_boxes must all be Nx4")
    if not torch.isfinite(proposals).all() or not torch.isfinite(predictions).all() or not torch.isfinite(gt_boxes).all():
        raise ValueError("nonfinite boxes or deltas")
    if (gt_boxes[:, 2:] <= gt_boxes[:, :2]).any() or (proposals[:, 2:] <= proposals[:, :2]).any():
        raise ValueError("boxes must have positive area")
    if image_ids is None:
        image_ids = np.zeros(n, dtype=np.int64)
    if coder is None:
        from mmdet.core.bbox.coder.delta_xywh_bbox_coder import DeltaXYWHBBoxCoder
        coder = DeltaXYWHBBoxCoder(target_stds=(0.1, 0.1, 0.2, 0.2))
    if max_shapes is None:
        max_shapes = {0: max_shape or (10**6, 10**6)}
    decoded = _decode_all(proposals, predictions, np.asarray(image_ids), max_shapes, coder)
    iou = bbox_overlaps(decoded, gt_boxes, is_aligned=True).clamp(0, 1)
    l1 = L1Loss(reduction='none')(
        predictions, coder.encode(proposals, gt_boxes)).sum(1)
    gl = giou_loss(decoded, gt_boxes)
    row_weight = (torch.ones(n, dtype=predictions.dtype) if weights is None
                  else torch.as_tensor(weights, dtype=predictions.dtype).reshape(-1))
    if row_weight.shape != (n,) or not torch.isfinite(row_weight).all():
        raise ValueError("weights must be a finite N-vector")
    if (row_weight < 0).any():
        raise ValueError("weights must be non-negative")
    grad_l1 = _finite_grad(l1 * row_weight, predictions)
    grad_iou_loss = _finite_grad((1.0 - iou) * row_weight, predictions)
    grad_giou = _finite_grad(gl * row_weight, predictions)
    descent_l1 = -grad_l1
    ascent_iou = -grad_iou_loss
    norm_l1 = grad_l1.norm(dim=1)
    norm_iou = grad_iou_loss.norm(dim=1)
    norm_giou = grad_giou.norm(dim=1)
    def cosine(a, b, na, nb):
        den = (na * nb).clamp_min(1e-12)
        return (a * b).sum(1) / den
    cos_l1_iou = cosine(descent_l1, ascent_iou, norm_l1, norm_iou)
    cos_l1_giou = cosine(descent_l1, -grad_giou, norm_l1, norm_giou)
    cos_giou_iou = cosine(-grad_giou, ascent_iou, norm_giou, norm_iou)
    valid_iou = torch.isfinite(cos_l1_iou) & (norm_l1 > 1e-8) & (norm_iou > 1e-8)
    valid_giou = torch.isfinite(cos_l1_giou) & (norm_l1 > 1e-8) & (norm_giou > 1e-8)
    valid_giou_iou = torch.isfinite(cos_giou_iou) & (norm_giou > 1e-8) & (norm_iou > 1e-8)
    return dict(decoded=decoded.detach(), iou=iou.detach(), l1_loss=l1.detach(), giou_loss=gl.detach(),
                grad_l1=grad_l1.detach(), grad_iou_loss=grad_iou_loss.detach(), grad_giou=grad_giou.detach(),
                l1_iou_cos=torch.where(valid_iou, cos_l1_iou, torch.zeros_like(cos_l1_iou)).detach(),
                l1_giou_cos=torch.where(valid_giou, cos_l1_giou, torch.zeros_like(cos_l1_giou)).detach(),
                giou_iou_cos=torch.where(valid_giou_iou, cos_giou_iou, torch.zeros_like(cos_giou_iou)).detach(),
                l1_iou_rate=torch.where(valid_iou, (descent_l1 * ascent_iou).sum(1), torch.zeros_like(norm_l1)).detach(),
                giou_iou_rate=torch.where(valid_giou_iou, (-grad_giou * ascent_iou).sum(1), torch.zeros_like(norm_giou)).detach(),
                l1_grad_norm=norm_l1.detach(), iou_grad_norm=norm_iou.detach(), giou_grad_norm=norm_giou.detach(),
                l1_rate_valid=valid_iou.detach(), giou_rate_valid=valid_giou.detach())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--annotation', type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument('--output-prefix', type=Path, default=None)
    args = parser.parse_args()
    cache_path, config_path, annotation_path = map(Path, (args.cache, args.config, args.annotation))
    data = dict(np.load(cache_path, allow_pickle=False))
    cfg, shapes = _image_shapes(config_path, annotation_path, data['image_id'])
    coder = build_bbox_coder(cfg.model.roi_head.bbox_head.bbox_coder)
    raw = torch.from_numpy(data['raw_boxes']).float()
    delta = torch.from_numpy(data['bbox_delta']).float()
    image_ids = data['image_id'].astype(np.int64)
    gt_boxes = torch.from_numpy(data['gt_boxes']).float()
    gt_image_ids = data['gt_image_id'].astype(np.int64)
    # The diagnostic assigns each saved proposal to its highest-overlap raw GT.
    assigned_boxes = torch.empty_like(raw)
    assigned_group = np.full(len(raw), -1, dtype=np.int64)
    for image_id in np.unique(image_ids):
        row_ix = np.flatnonzero(image_ids == image_id)
        gt_ix = np.flatnonzero(gt_image_ids == image_id)
        overlaps = bbox_overlaps(raw[row_ix], gt_boxes[gt_ix])
        best, owner = overlaps.max(1)
        assigned_boxes[row_ix] = gt_boxes[gt_ix[owner]]
        # This is an analysis-only nearest raw-proposal ownership.  The
        # evaluator's ``matched_group`` is score-ordered matching and is not a
        # training assignment, so it must not be used here.
        assigned_group[row_ix] = data['gt_group'][gt_ix[owner]].astype(np.int64)
        np.testing.assert_allclose(best.numpy(), data['raw_iou'][row_ix], atol=2e-5, rtol=2e-5)
    eligible = data['raw_iou'] >= 0.5
    if not eligible.any():
        raise RuntimeError('no raw-IoU>=.5 rows in cache')
    result = compare_bbox_objectives(raw[eligible], delta[eligible], assigned_boxes[eligible],
                                     image_ids=image_ids[eligible], coder=coder, max_shapes=shapes)
    # Verify the differentiable decoder against the saved final boxes before interpreting gradients.
    with torch.no_grad():
        saved = torch.from_numpy(data['boxes'][eligible]).float()
        rebuilt = result['decoded']
        max_decode_error = float((rebuilt - saved).abs().max())
    if max_decode_error > 3e-4:
        raise RuntimeError(
            f'differentiable decoder does not reproduce saved boxes: {max_decode_error}')
    groups = assigned_group[eligible]
    if (groups < 0).any():
        raise RuntimeError('raw nearest-GT group reconstruction produced invalid group')
    statuses = data['status'][eligible, 0].astype(np.int64)
    records = []
    for label, mask in [('all', np.ones(len(groups), dtype=bool))] + [(GROUP_NAMES[g], groups == g) for g in sorted(set(groups))] + [(STATUS_NAMES[s], statuses == s) for s in sorted(set(statuses))]:
        m = mask & result['l1_rate_valid'].numpy()
        mg = mask & result['giou_rate_valid'].numpy()
        records.append(dict(stratum=label, rows=int(mask.sum()),
            l1_iou_valid=int(m.sum()), l1_iou_positive_rate=float((result['l1_iou_cos'].numpy()[m] > 0).mean()) if m.any() else None,
            l1_iou_cos_mean=float(result['l1_iou_cos'].numpy()[m].mean()) if m.any() else None,
            l1_giou_valid=int(mg.sum()), l1_giou_positive_rate=float((result['l1_giou_cos'].numpy()[mg] > 0).mean()) if mg.any() else None,
            l1_giou_cos_mean=float(result['l1_giou_cos'].numpy()[mg].mean()) if mg.any() else None))
    now = datetime.now().astimezone()
    prefix = args.output_prefix or ROOT / 'dataset_stats' / ('ood450_bbox_direction_audit_' + now.strftime('%Y%m%d_%H%M%S'))
    prefix = Path(prefix)
    payload = dict(date=now.isoformat(), command=' '.join(__import__('sys').argv), split='train only; saved post-NMS rows',
                   cache=str(cache_path.resolve()), cache_sha256=sha256(cache_path), config=str(config_path.resolve()),
                   config_sha256=sha256(config_path), annotation=str(annotation_path.resolve()), annotation_sha256=sha256(annotation_path),
                   eligible_raw_iou_ge_05=int(eligible.sum()), total_cache_rows=int(len(data['raw_iou'])),
                   max_differentiable_decode_error=max_decode_error, rows=records,
                   objective=dict(l1='sum(abs(encoded_delta-target))', giou='1-GIoU(decoded_delta,assigned_GT)',
                                  direction='positive cosine means encoded-L1 descent and IoU-loss descent point in the same direction'),
                   caveat='The cache is a frozen TRAIN post-NMS population, not the original sampled positive distribution. '
                          'GT assignment is the highest raw proposal IoU and is analysis-only. Freight TEST is not used. '
                          'A positive local cosine is only a necessary-condition signal; it does not predict AP, NMS or OOD transfer. '
                          'Rows with zero/numerically invalid gradients are excluded from direction rates and reported by valid counts.')
    prefix.with_suffix('.json').write_text(json.dumps(payload, indent=2, allow_nan=False))
    lines=['# Encoded L1 versus decoded IoU direction audit','', 'Date: '+payload['date'],
           'Split: '+payload['split'], 'Cache: '+payload['cache'], 'Annotation: '+payload['annotation'],
           f'Rows: {payload["total_cache_rows"]}; raw-IoU eligible: {payload["eligible_raw_iou_ge_05"]}.',
           f'Max differentiable decoder error versus saved boxes: {max_decode_error:.8g}.', '',
           '| Stratum | Rows | Valid L1/IoU | Positive cosine rate | Mean cosine | Valid L1/GIoU | Positive cosine rate | Mean cosine |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in records:
        fmt=lambda x: 'NA' if x is None else f'{x:.6f}'
        lines.append(f'| {row["stratum"]} | {row["rows"]} | {row["l1_iou_valid"]} | {fmt(row["l1_iou_positive_rate"])} | {fmt(row["l1_iou_cos_mean"])} | {row["l1_giou_valid"]} | {fmt(row["l1_giou_positive_rate"])} | {fmt(row["l1_giou_cos_mean"])} |')
    lines += ['', payload['caveat'], '']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(prefix.with_suffix('.json')), markdown=str(prefix.with_suffix('.md')), rows=records), indent=2))


if __name__ == '__main__':
    main()

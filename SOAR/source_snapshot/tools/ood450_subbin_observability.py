"""Read-only, one-RoI sampling observability; no fit, optimizer or model edits.

Call on a fixed small prefix of actual TRAIN RoIs, never choose favorable rows.
The matrices implement MMCV aligned average RoIAlign with sampling_ratio=0.
Validate returned reconstructions against actual FP32 RoIAlign before using
the nullspace result.  A nonzero residual is not semantic or OOD evidence.
"""
import math

import numpy as np
import torch


def _sampling_rows(height, width, roi, bins, spatial_scale):
    x1, y1, x2, y2 = np.asarray(roi, dtype=np.float64)*spatial_scale-.5
    w, h = x2-x1, y2-y1
    if w <= 0 or h <= 0 or not np.isfinite([x1, y1, x2, y2]).all():
        raise ValueError('Require finite positive RoI geometry')
    qw, qh = int(math.ceil(w/bins)), int(math.ceil(h/bins))
    rows = []
    for iy in range(bins):
        for ix in range(bins):
            weights = {}
            for sy in range(qh):
                for sx in range(qw):
                    y = y1+(iy+(sy+.5)/qh)*h/bins
                    x = x1+(ix+(sx+.5)/qw)*w/bins
                    # Match MMCV's bilinear_interpolate boundary convention.
                    if y < -1 or y > height or x < -1 or x > width:
                        continue
                    y, x = max(y, 0), max(x, 0)
                    yl, xl = int(y), int(x)
                    if yl >= height-1:
                        yl = yh = height-1
                        y = float(yl)
                    else:
                        yh = yl+1
                    if xl >= width-1:
                        xl = xh = width-1
                        x = float(xl)
                    else:
                        xh = xl+1
                    dy, dx = y-yl, x-xl
                    for py, px, weight in ((yl,xl,(1-dy)*(1-dx)),
                            (yl,xh,(1-dy)*dx), (yh,xl,dy*(1-dx)), (yh,xh,dy*dx)):
                        if weight:
                            key = py*width+px
                            weights[key] = weights.get(key, 0.)+weight/(qh*qw)
            rows.append(weights)
    return rows, (qh, qw)


def analyze_subbin_observability(feature, roi, spatial_scale, bins=7,
                                 max_support=4096, aligned=True,
                                 sampling_ratio=0):
    """Return JSON-safe scalars plus array-valued reconstructions/new phases.

    feature: actual C x H x W FPN values (NumPy or detached Torch tensor).
    roi: original-image/resized-image x1,y1,x2,y2 matching spatial_scale.
    max_support is a CPU-memory guard, not a searched rank or model parameter;
    exceeding it fails explicitly instead of selecting a different RoI.
    """
    if not aligned or sampling_ratio != 0:
        raise ValueError('Diagnostic requires actual aligned=True, sampling_ratio=0')
    if not isinstance(bins, int) or isinstance(bins, bool) or bins <= 0:
        raise ValueError('Require positive integer bins')
    if hasattr(feature, 'detach'):
        feature = feature.detach().float().cpu().numpy()
    if hasattr(roi, 'detach'):
        roi = roi.detach().float().cpu().numpy()
    feature = np.asarray(feature, dtype=np.float64)
    if feature.ndim != 3 or not np.isfinite(feature).all():
        raise ValueError('Require finite C x H x W feature')
    channels, height, width = feature.shape
    rows7, grid7 = _sampling_rows(height, width, roi, bins, spatial_scale)
    rows14, grid14 = _sampling_rows(height, width, roi, 2*bins, spatial_scale)
    support = sorted({key for row in rows7+rows14 for key in row})
    if not support or len(support) > max_support:
        raise ValueError(f'Sampling support outside fixed budget: {len(support)}')
    index = {key: i for i, key in enumerate(support)}
    def matrix(rows):
        result = np.zeros((len(rows), len(support)), dtype=np.float64)
        for i, row in enumerate(rows):
            for key, weight in row.items():
                result[i, index[key]] = weight
        return result
    a, t = matrix(rows7), matrix(rows14)
    tiled = t.reshape(2*bins, 2*bins, -1)
    aa, bb = tiled[::2,::2], tiled[::2,1::2]
    cc, dd = tiled[1::2,::2], tiled[1::2,1::2]
    b = np.concatenate(((aa-bb+cc-dd).reshape(bins*bins,-1)/2,
        (aa+bb-cc-dd).reshape(bins*bins,-1)/2,
        (aa-bb-cc+dd).reshape(bins*bins,-1)/2), axis=0)
    _, singular, vt = np.linalg.svd(a, full_matrices=False)
    tolerance = np.finfo(np.float64).eps*max(a.shape)*singular[0]
    rank = int((singular > tolerance).sum())
    # Never build a K x K projector: only the at-most-49 row basis is needed.
    basis = vt[:rank]
    bnew = b-(b@basis.T)@basis
    values = feature.reshape(channels,-1)[:,support].T
    coarse, fine = a@values, t@values
    detail, new = b@values, bnew@values
    def rms(value):
        return float(np.sqrt(np.mean(value*value)))
    stats = dict(support_pixels=len(support), coarse_rank=rank,
        coarse_singular_values=singular.tolist(), rank_tolerance=float(tolerance),
        sample_grid7=list(grid7), sample_grid14=list(grid14),
        operator_norm=float(np.linalg.norm(b)),
        new_operator_norm=float(np.linalg.norm(bnew)),
        coarse_rms=rms(coarse), detail_rms=rms(detail),
        new_detail_rms=rms(new), recoverable_detail_rms=rms(detail-new),
        lowpass_coarse_max_abs=float(np.abs(
            fine.reshape(2*bins,2*bins,channels).reshape(bins,2,bins,2,channels)
            .mean(axis=(1,3)).reshape(bins*bins,channels)-coarse).max()))
    # Phase order is C-major within h/v/d, matching torch.cat on channel dim.
    def phases(value):
        return value.reshape(3,bins,bins,channels).transpose(0,3,1,2).reshape(
            3*channels,bins,bins)
    return dict(metrics=stats,
        pooled7=torch.from_numpy(coarse.T.reshape(channels,bins,bins)),
        pooled14=torch.from_numpy(fine.T.reshape(channels,2*bins,2*bins)),
        phase=torch.from_numpy(phases(detail)),
        new_phase=torch.from_numpy(phases(new)),
        recoverable_phase=torch.from_numpy(phases(detail-new)))

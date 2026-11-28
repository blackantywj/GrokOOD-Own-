"""Compact, read-only spatial evidence from the original 7x7 RoI tensor."""
from contextlib import contextmanager

import numpy as np
import torch
from mmcv.runner import HOOKS
import train_with_detector_error_probe as original


BOUNDARY_NAMES = ('left', 'right', 'top', 'bottom', 'interior_horizontal',
                  'interior_vertical')


def boundary_descriptors(roi):
    """Six RMS-normalized finite-difference magnitudes; no learned filters.

    Outer bands are the first/last adjacent cell transitions. Interior uses
    the remaining transitions and excludes the two outer rows/columns.
    No claim that feature differences are physical image edges.
    """
    if roi.ndim != 4 or roi.shape[-2:] != (7, 7):
        raise ValueError('Expected N x C x 7 x 7 RoI features')
    with torch.no_grad(), torch.autocast(device_type=roi.device.type, enabled=False):
        x = roi.detach().float()
        scale = x.square().mean((1, 2, 3)).sqrt().clamp_min(1e-12)
        dx = (x[:, :, :, 1:] - x[:, :, :, :-1]).square().mean(1)
        dy = (x[:, :, 1:, :] - x[:, :, :-1, :]).square().mean(1)
        bands = (dx[:, :, 0], dx[:, :, -1], dy[:, 0, :], dy[:, -1, :],
                 dx[:, 1:-1, 1:-1].flatten(1), dy[:, 1:-1, 1:-1].flatten(1))
        result = torch.stack([a.mean(1).sqrt() for a in bands], 1) / scale[:, None]
        if not torch.isfinite(result).all():
            raise ValueError('Nonfinite spatial boundary descriptor')
        return result


@contextmanager
def spatial_capture():
    """Extend observation records only; restore the callback even on errors."""
    capture = original.capture_components

    def wrapped(head, roi, texts, rois):
        result = capture(head, roi, texts, rois)
        result['boundary'] = boundary_descriptors(roi).cpu().numpy().copy()
        assert result['boundary'].shape == (len(result['logits']), 6)
        return result

    original.capture_components = wrapped
    try:
        yield
    finally:
        original.capture_components = capture


@HOOKS.register_module()
class SpatialBoundaryObservationHook(original.DetectorErrorObservationHook):
    def collect(self, runner, phase):
        with spatial_capture():
            path, data, rows = super().collect(runner, phase)
        assert data['boundary'].shape == (len(data['status']), 6)
        assert np.isfinite(data['boundary']).all()
        return path, data, rows

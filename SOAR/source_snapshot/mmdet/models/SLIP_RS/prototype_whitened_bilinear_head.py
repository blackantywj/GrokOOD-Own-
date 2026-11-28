"""Training-statistic coordinates for the existing 12-parameter interaction.

No fitted classifier, new loss, tuned gain or adaptive inference statistics.
The zero-initialized function is unchanged. AdamW is NOT invariant to this
reparameterization; that optimization change is exactly the experiment.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from mmdet.models.builder import HEADS
from .prototype_bilinear_readout_head import PrototypeBilinearReadoutBBoxHead


def inverse_root(gram):
    values, vectors = torch.linalg.eigh(gram.double())
    tolerance = torch.finfo(values.dtype).eps * len(values) * values[-1]
    if not torch.isfinite(values).all() or values[0] <= tolerance:
        raise ValueError('Interaction second moment must have full numerical rank')
    return (vectors/values.sqrt())@vectors.T


def roi_weights(groups, positive_ids, negative_ids):
    def equal_images(ids):
        _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
        w = 1./counts[inverse]
        return w/w.sum()
    unique = np.unique(groups)
    wp = np.zeros(len(groups))
    for g in unique:
        mask = groups == g
        wp[mask] = .5*equal_images(positive_ids[mask])/len(unique)
    return np.r_[wp, .5*equal_images(negative_ids)]


@HEADS.register_module()
class PrototypeWhitenedBilinearBBoxHead(PrototypeBilinearReadoutBBoxHead):
    def __init__(self, *args, interaction_cache_report, **kwargs):
        super().__init__(*args, **kwargs)
        self.interaction_cache_report = str(interaction_cache_report)
        size = self.bilinear_readout.numel()
        self.register_buffer('interaction_whitener', torch.eye(size))
        self.register_buffer('interaction_gram', torch.eye(size, dtype=torch.float64))
        self.register_buffer('interaction_ready', torch.zeros((), dtype=torch.bool))

    @torch.no_grad()
    def _prepare(self, texts):
        super()._prepare(texts)
        if self.interaction_ready:
            return
        source = json.loads(Path(self.interaction_cache_report).read_text())
        cache_path = Path(source['feature_cache'])
        if (source['split'] != 'train only' or source['group_map'] != [0, 0, 1, 2, 3] or
                hashlib.sha256(cache_path.read_bytes()).hexdigest() != source['feature_cache_sha256']):
            raise ValueError('Verified training-only merged-group feature cache required')
        with np.load(cache_path, allow_pickle=False) as data:
            x = torch.from_numpy(np.r_[data['positives'], data['negatives']]).double()
            w = torch.from_numpy(roi_weights(data['groups'], data['positive_image_ids'], data['negative_image_ids']))
        with torch.autocast(device_type=self.dual_basis.device.type, enabled=False):
            # Recompute coordinates using actual runtime prompt span, not its
            # slightly different offline FP32 approximation. Deterministic CPU.
            x = F.normalize(x, dim=-1, eps=1e-6)
            a = x@self.dual_basis.detach().cpu().double()
            b = x@self.private_group_basis.detach().cpu().double()
            phi = (a[:, :, None]*b[:, None, :]).flatten(1)
            gram = phi.T@(w[:, None]*phi)
            whiten = inverse_root(gram)
            torch.testing.assert_close(whiten@gram@whiten, torch.eye(len(gram), dtype=torch.double), atol=1e-7, rtol=1e-7)
            self.interaction_whitener.copy_(whiten.float())
            self.interaction_gram.copy_(gram)
            self.interaction_ready.fill_(True)

    def _interaction(self, feature):
        if not self.interaction_ready:
            raise RuntimeError('Training-only interaction statistics not initialized')
        with torch.autocast(device_type=feature.device.type, enabled=False):
            f = F.normalize(feature.float(), dim=-1, eps=1e-6)
            a = f@self.dual_basis.float()
            b = f@self.private_group_basis.float()
            phi = (a[:, :, None]*b[:, None, :]).flatten(1)
            coords = phi@self.interaction_whitener.float()
            self._dual_stats['proto_interaction_whitened_rms'] = coords.detach().square().mean().sqrt()
            return self.logit_scale.float().exp()*(coords@self.bilinear_readout.float().flatten())

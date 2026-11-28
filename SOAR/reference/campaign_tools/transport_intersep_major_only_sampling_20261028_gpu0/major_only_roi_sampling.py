"""Major-only auxiliary RoI sampling for the weight=0.1 InterSep experiment."""
import zlib
import torch
from mmdet.core import bbox2roi
from mmdet.models.builder import DETECTORS
from transport_migration.roi_contrastive import ContrastiveTransportSLIP


@DETECTORS.register_module()
class MajorOnlySamplingTransportSLIP(ContrastiveTransportSLIP):
    def _contrastive_losses(self, x, metas, boxes, labels, domains):
        if self.roi_contrastive_mode != 'intersep_major_prototype':
            raise ValueError('This experiment supports intersep_major_prototype only')
        selected, majors, images = [], [], []
        for b, lab, meta in zip(boxes, labels, metas):
            # Preserve the 32-RoI per-image budget; balance only major labels.
            groups = lab
            pools = [torch.where(groups == g)[0][torch.randperm(
                int((groups == g).sum()), device=b.device)]
                for g in groups.unique()]
            indices = []
            for depth in range(32):
                for pool in pools:
                    if depth < len(pool) and len(indices) < 32:
                        indices.append(pool[depth])
            ids = torch.stack(indices) if indices else lab.new_empty(0)
            selected.append(b[ids])
            majors.append(lab[ids])
            uid = zlib.crc32(str(meta['filename']).encode())
            images.append(lab.new_full((len(ids),), uid))
        rois = bbox2roi(selected)
        zero = x[0].float().sum() * 0
        major, image = map(torch.cat, (majors, images))
        return self._intersep_major_prototype_loss(x, rois, major, image, zero)

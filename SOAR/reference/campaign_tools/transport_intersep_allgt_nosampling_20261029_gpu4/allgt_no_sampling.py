"""Use every GT RoI for InterSep; no class grouping, random draw, or RoI cap."""
import zlib
import torch
from mmdet.core import bbox2roi
from mmdet.models.builder import DETECTORS
from transport_migration.roi_contrastive import ContrastiveTransportSLIP


@DETECTORS.register_module()
class AllGTNoSamplingTransportSLIP(ContrastiveTransportSLIP):
    def _contrastive_losses(self, x, metas, boxes, labels, domains):
        if self.roi_contrastive_mode != 'intersep_major_prototype':
            raise ValueError('This experiment supports intersep_major_prototype only')
        rois = bbox2roi(boxes)
        major = torch.cat(labels)
        image = torch.cat([
            lab.new_full((len(lab),), zlib.crc32(str(meta['filename']).encode()))
            for lab, meta in zip(labels, metas)
        ])
        zero = x[0].float().sum() * 0
        return self._intersep_major_prototype_loss(x, rois, major, image, zero)

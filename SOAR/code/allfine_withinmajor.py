"""Fine-label-only within-major IntraOrth using one visual axis per coarse class.

The detector retains its original text outputs and fine annotation vocabulary.
"""
import torch
from mmdet.models.builder import HEADS
from mmdet.models.SLIP_RS.slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead

BOUNDS = ((0, 10), (10, 58), (58, 92))


def route_auxiliary_groups(labels, scores, assigned_gt, domains):
    """Retain fine labels and route missing labels to non-pairing bins."""
    routed = []
    for lab, score, inds, fine in zip(labels, scores, assigned_gt, domains):
        fine = torch.as_tensor(fine, device=lab.device, dtype=torch.long)
        inds = torch.as_tensor(inds, device=lab.device, dtype=torch.long)
        pos = lab != score.shape[-1] - 1
        majors = lab[pos]
        assert len(inds) == len(majors)
        assert bool(((majors >= 0) & (majors < 3)).all())
        target = fine.clone()
        if inds.numel():
            assert bool(((inds >= 0) & (inds < len(fine))).all())
            assigned_fine = fine[inds]
            selected = assigned_fine.clone()
            for c, (lo, hi) in enumerate(BOUNDS):
                unknown = (majors == c) & ((assigned_fine < lo) | (assigned_fine >= hi))
                selected[unknown] = -1
            # All proposals of a GT must agree on its coarse class and group.
            for gt_id in inds.unique():
                values = selected[inds == gt_id]
                assert bool((values == values[0]).all())
                target[gt_id] = values[0]
        routed.append(target)
    return routed


@HEADS.register_module()
class AllFineWithinMajorBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, class_axis_path=None, intraorth_warmup_steps=0, **kwargs):
        super().__init__(**kwargs)
        self.intraorth_warmup_steps = int(intraorth_warmup_steps)
        assert self.intraorth_warmup_steps >= 0
        self.intraorth_step = 0
        assert self.dosl_intraorth_finepair_subsuper_mean
        assert self.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
        assert self.dosl_lambda_con == self.dosl_lambda_individual == self.dosl_lambda_common_cls == 0
        assert not self.dosl_intraorth_use_class_prototypes
        self.preserve_missing_domains = True
        if class_axis_path is None:
            raise ValueError('class_axis_path must provide three full-dataset visual axes')
        payload = torch.load(class_axis_path, map_location='cpu', weights_only=False)
        axes = torch.as_tensor(payload['axes'], dtype=torch.float32)
        pos = torch.as_tensor(payload['pos_proto'], dtype=torch.float32)
        neg = torch.as_tensor(payload['neg_proto'], dtype=torch.float32)
        assert axes.shape == (3, 512) and torch.isfinite(axes).all()
        assert pos.shape == neg.shape == axes.shape
        scales = torch.as_tensor(payload['scales'], dtype=torch.float32)
        assert scales.shape == (3,) and torch.isfinite(scales).all() and (scales > 0).all()
        self.register_buffer('frozen_visual_class_scales', scales)
        self.register_buffer('frozen_visual_class_axes', axes)
        self.register_buffer('frozen_visual_class_pos_protos', pos)
        self.register_buffer('frozen_visual_class_neg_protos', neg)

    def loss_dosl(self, embeddings, scores, labels, assigned_gt, domains, anchors,
                  *args, **kwargs):
        routed = route_auxiliary_groups(labels, scores, assigned_gt, domains)
        # Validate IDs against the unmodified true coarse labels before parent mapping.
        for lab, score, inds, ids in zip(labels, scores, assigned_gt, routed):
            major = lab[lab != score.shape[-1] - 1]
            selected = ids[inds]
            for c, (lo, hi) in enumerate(BOUNDS):
                assert bool(((selected[major == c] == -1) |
                             ((selected[major == c] >= lo) & (selected[major == c] < hi))).all())
        result = super().loss_dosl(embeddings, scores, labels, assigned_gt,
                                  routed, anchors, *args, **kwargs)
        # Historical intraorth_label_hit_rate would treat unknown placeholders as
        # text targets. Remove that diagnostic instead of claiming label accuracy.
        for key in ('intraorth_label_hit_rate', 'intraorth_frozen_visual_axis_norm',
                    'intraorth_frozen_visual_pos_neg_cos', 'intraorth_support_margin_scale',
                    'intraorth_support_margin_scale_updates', 'intraorth_support_margin_scale_ready',
                    'intraorth_support_margin_delta', 'intraorth_support_margin_rms',
                    'intraorth_conflict_pair_grad_cos', 'intraorth_abs_mean'):
            result.pop(key, None)
        for c in range(3):
            result[f'intraorth_class{c}_scale'] = self.frozen_visual_class_scales[c].detach()
            result[f'intraorth_class{c}_axis_norm'] = self.frozen_visual_class_axes[c].norm().detach()
        zero = sum(x.float().sum() * 0 for x in embeddings).detach()
        result['intraorth_unknown_positive_rois'] = zero + sum(
            int((d[i] < 0).sum()) for d, i in zip(routed, assigned_gt))
        factor = min((self.intraorth_step + 1) / self.intraorth_warmup_steps, 1.0) if self.intraorth_warmup_steps else 1.0
        if 'loss_dosl_intraorth' in result:
            result['loss_dosl_intraorth'] = result['loss_dosl_intraorth'] * factor
        result['intraorth_warmup_factor'] = zero + factor
        result['intraorth_effective_weight'] = zero + self.dosl_lambda_intraorth * factor
        return result

"""Protect within-object RoI residuals from the original cross-group IntraOrth.

The observation and sparse pair graph are unchanged. Only IntraOrth's local
Jacobian is replaced by the orthogonal projection onto features shared by
RoIs assigned to the SAME GT in the SAME image. CON/detection remain full.
"""
import torch
from mmdet.models.builder import HEADS
from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead


def object_prototype_view(embedding, assigned_gt_indices):
    """Return an equal-valued auxiliary view and its positive-row membership.

    Positives occupy the initial rows under MMDetection's sampling order.
    Membership is image-local. Unknown/empty assignments bypass this module.
    For membership M and D=diag(M.T @ 1), P=M D^-1 M.T is symmetric,
    idempotent and preserves each object's summed gradient. IntraOrth sees Pz
    as trainable common information and (I-P)z as a detached residual.
    """
    if assigned_gt_indices is None:
        return embedding, None, None
    ids = torch.as_tensor(assigned_gt_indices, device=embedding.device,
                          dtype=torch.long).view(-1)
    count = ids.numel()
    if not count:
        return embedding, None, None
    if count > embedding.shape[0] or bool((ids < 0).any()):
        raise ValueError('Positive RoI / assigned GT index mapping is invalid')
    dtype = torch.float64 if embedding.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=embedding.device.type, enabled=False):
        values = embedding[:count].to(dtype)
        groups = ids.unique(sorted=True)
        membership = (ids[:, None] == groups[None, :]).to(dtype)
        counts = membership.sum(0)
        means = (membership.t() @ values) / counts[:, None]
        common = membership @ means
        # Subtract in FP32 before casting to keep the original values exact.
        observed = embedding[:count].detach() + (
            common-common.detach()).to(embedding.dtype)
    return torch.cat((observed, embedding[count:]), dim=0), membership, common


@HEADS.register_module()
class PrototypeObjectBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self, *args, **kwargs):
        if kwargs.get('dosl_prototype_gradient_split', False):
            raise ValueError('Object and coordinate gradient splits cannot be mixed')
        super().__init__(*args, **kwargs)
        if self.dosl_intraorth_mode != 'instance_topquality_frozenvisualaxis_margin':
            raise ValueError('This experiment retains the matched reference IntraOrth')

    def loss_dosl(self, dosl_vis_embedding_list, cls_score_list, labels,
                  pos_assigned_gt_inds_list, gt_domains, dosl_text_anchors,
                  ood_prob_list=None, individual_embedding_list=None,
                  pos_iou_list=None, intraorth_embedding_list=None, **kwargs):
        # This reference mode reads f_common, not f_intraorth_common. Merely
        # supplying intraorth_embedding_list would silently have no effect.
        # Obtain the original IntraOrth VJP at its actual FP32 observation, then
        # route only that VJP through the object-prototype view. This avoids
        # changing CON, executing the stateful IntraOrth twice, or editing its graph.
        source = [e.float() for e in dosl_vis_embedding_list]
        losses = super().loss_dosl(
            source, cls_score_list, labels, pos_assigned_gt_inds_list,
            gt_domains, dosl_text_anchors, ood_prob_list=ood_prob_list,
            individual_embedding_list=individual_embedding_list,
            pos_iou_list=pos_iou_list, intraorth_embedding_list=intraorth_embedding_list,
            **kwargs)
        original_intraorth = losses.get('loss_dosl_intraorth')
        if original_intraorth is None or not original_intraorth.requires_grad:
            return losses
        differentiable = [e for e in source if e.requires_grad]
        grads = torch.autograd.grad(original_intraorth, differentiable,
                                    retain_graph=True, allow_unused=True)
        by_id = {id(e): g for e, g in zip(differentiable, grads)}
        observed = []
        objects = rois = 0
        common_energy = residual_energy = total_energy = None
        surrogate = original_intraorth.new_zeros(())
        raw_grad_sq = routed_grad_sq = sum_error_sq = group_sum_sq = 0.
        forward_error = original_intraorth.detach().new_zeros(())
        for image_id, embedding in enumerate(source):
            if embedding is None:
                observed.append(None)
                continue
            assigned = (pos_assigned_gt_inds_list[image_id]
                        if pos_assigned_gt_inds_list is not None and
                        image_id < len(pos_assigned_gt_inds_list) else None)
            view, membership, common = object_prototype_view(embedding, assigned)
            observed.append(view)
            gradient = by_id.get(id(embedding))
            if gradient is not None:
                surrogate = surrogate + (view * gradient.detach()).sum()
            if view.numel():
                forward_error = torch.maximum(forward_error,
                    (view.detach()-embedding.detach()).abs().max())
            if membership is None:
                continue
            count, groups = membership.shape
            image_labels = torch.as_tensor(labels[image_id], device=embedding.device)
            if image_labels.numel() < count or bool((image_labels[:count] != 0).any()):
                raise ValueError('Expected positive vehicle RoIs before negative RoIs')
            objects += groups
            rois += count
            with torch.no_grad():
                values = embedding[:count].float()
                terms = (common.float().square().sum(),
                         (values-common.float()).square().sum(),
                         values.square().sum())
                if common_energy is None:
                    common_energy, residual_energy, total_energy = terms
                else:
                    common_energy += terms[0]
                    residual_energy += terms[1]
                    total_energy += terms[2]
            if gradient is not None:
                with torch.no_grad(), torch.autocast(
                        device_type=embedding.device.type, enabled=False):
                    g = gradient[:count].float()
                    m = membership.float()
                    sums = m.t() @ g
                    routed = m @ (sums / m.sum(0)[:, None])
                    raw_grad_sq += g.square().sum()
                    routed_grad_sq += routed.square().sum()
                    sum_error_sq += ((m.t() @ routed)-sums).square().sum()
                    group_sum_sq += sums.square().sum()
        # Exactly the original loss value, but a first-order VJP through P.
        # IntraOrth has no other trainable arguments in this fixed reference mode.
        losses['loss_dosl_intraorth'] = original_intraorth.detach() + (surrogate-surrogate.detach())
        reference = next((e for e in source if e is not None), self.fc_cls.weight)
        def scalar(value):
            return reference.new_tensor(float(value), dtype=torch.float32)
        losses.update(proto_gt_object_count=scalar(objects),
                      proto_gt_roi_count=scalar(rois),
                      proto_gt_rois_per_object=scalar(rois/max(objects, 1)),
                      proto_gt_forward_error=forward_error.detach(),
                      proto_gt_active=scalar(objects > 0))
        if total_energy is not None:
            losses['proto_gt_common_energy'] = (common_energy/total_energy.clamp_min(1e-12)).detach()
            losses['proto_gt_residual_energy'] = (residual_energy/total_energy.clamp_min(1e-12)).detach()
        if torch.is_tensor(raw_grad_sq):
            losses['proto_gt_intraorth_grad_norm'] = raw_grad_sq.sqrt().detach()
            losses['proto_gt_routed_grad_norm'] = routed_grad_sq.sqrt().detach()
            losses['proto_gt_grad_retained'] = (routed_grad_sq/raw_grad_sq.clamp_min(1e-24)).sqrt().detach()
            losses['proto_gt_grad_sum_error'] = (sum_error_sq/group_sum_sq.clamp_min(1e-24)).sqrt().detach()
        return losses

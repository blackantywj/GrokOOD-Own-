# Copyright (c) OpenMMLab. All rights reserved.
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair
import numpy as np

from mmcv.runner import BaseModule, force_fp32
from mmdet.core import build_bbox_coder, multi_apply, multiclass_nms, bbox_overlaps
from mmdet.models.builder import HEADS, build_loss
from mmdet.utils.soar_checkpoint import migrate_objective_keys
from mmdet.models.utils import build_linear_layer
from .prototype_gradient_split import PrototypeGradientSplit


def _loso_support_mask(group_ids, query_group):
    """Return the endpoint mask that excludes a grouped LOSO query."""
    query_group = torch.as_tensor(
        query_group, device=group_ids.device, dtype=group_ids.dtype)
    return group_ids != query_group


class _FeaturePCGradSplit(torch.autograd.Function):
    """Merge classification/CON/IntraOrth gradients at each ROI embedding.

    The forward values are identical.  In backward, only the IntraOrth component
    opposing the classification component at the *same ROI feature* is
    projected away; CON is passed unchanged.  This avoids parameter-space
    Jacobian mixing present in conventional PCGrad.
    """
    @staticmethod
    def forward(ctx, value):
        return value, value, value

    @staticmethod
    def backward(ctx, grad_cls, grad_con, grad_intraorth):
        if grad_cls is None:
            grad_cls = torch.zeros_like(grad_con if grad_con is not None else grad_intraorth)
        if grad_con is None:
            grad_con = torch.zeros_like(grad_cls)
        if grad_intraorth is None:
            grad_intraorth = torch.zeros_like(grad_cls)
        dot = (grad_cls * grad_intraorth).sum(dim=-1, keepdim=True)
        norm_sq = grad_cls.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
        grad_intraorth = torch.where(dot < 0, grad_intraorth - dot / norm_sq * grad_cls,
                               grad_intraorth)
        return grad_cls + grad_con + grad_intraorth


class _HeadOnlyPCGradSplit(torch.autograd.Function):
    """PCGrad at the actual semantic classifier, without a second backward.

    ``visual_dosl_head_only`` deliberately evaluates auxiliary losses through
    ``F.linear(x.detach(), fc_cls.weight)`` so they cannot change RoI/FPN/
    ConvNeXt features.  A normal feature-level PCGrad split therefore cannot
    see the shared ``fc_cls`` parameter gradient.  This operator is the
    exact seam: its three forward outputs have the same values, detector
    gradients alone reach the input feature, while all three may update the
    classifier matrix.  Only the IntraOrth output gradient is projected when it is
    locally opposed to the detector classification gradient.
    """
    @staticmethod
    def forward(ctx, feature, weight, bias):
        output = F.linear(feature, weight, bias)
        ctx.save_for_backward(feature, weight)
        ctx.has_bias = bias is not None
        return output, output, output

    @staticmethod
    def backward(ctx, grad_detector, grad_con, grad_intraorth):
        feature, weight = ctx.saved_tensors
        reference = next((grad for grad in
                          (grad_detector, grad_con, grad_intraorth)
                          if grad is not None), None)
        if reference is None:
            return None, None, None
        if grad_detector is None:
            grad_detector = torch.zeros_like(reference)
        if grad_con is None:
            grad_con = torch.zeros_like(reference)
        if grad_intraorth is None:
            grad_intraorth = torch.zeros_like(reference)

        dot = (grad_detector * grad_intraorth).sum(dim=-1, keepdim=True)
        detector_norm = grad_detector.square().sum(
            dim=-1, keepdim=True).clamp_min(1e-12)
        projected_intraorth = torch.where(
            dot < 0,
            grad_intraorth - dot / detector_norm * grad_detector,
            grad_intraorth)
        merged = grad_detector + grad_con + projected_intraorth

        # The head-only contract is intentional: only the detector branch
        # may alter the shared RoI representation.  All auxiliary updates
        # remain on the semantic matrix/bias that actually produces vehicle
        # scores at inference.
        # AMP may supply fp16 embedding gradients while the classifier
        # matrix is fp32.  Match Linear's backward convention explicitly.
        grad_feature = grad_detector.to(weight.dtype).matmul(weight).to(
            feature.dtype)
        grad_weight = merged.to(weight.dtype).t().matmul(
            feature.to(weight.dtype))
        grad_bias = (merged.to(weight.dtype).sum(dim=0)
                     if ctx.has_bias else None)
        return grad_feature, grad_weight, grad_bias


class _TaskTangentIntraOrth(torch.autograd.Function):
    """Apply an IntraOrth value while routing its gradient in the task tangent.

    ``detector_grad`` is the local gradient direction of the ordinary
    positive classification objective with respect to the same normalized
    RoI embedding.  The forward scalar is the usual squared matched
    residual projection; only its backward component parallel to the task
    gradient is removed.  Unlike a batch-level gradient merge, this keeps the
    operation local to each object and leaves the detector loss value and all
    other gradients unchanged.
    """
    @staticmethod
    def forward(ctx, embedding, residual, detector_grad):
        projection = (embedding * residual).sum(dim=-1)
        ctx.save_for_backward(embedding, residual, detector_grad, projection)
        ctx.num_rows = max(int(embedding.size(0)), 1)
        return projection.pow(2).mean()

    @staticmethod
    def backward(ctx, grad_output):
        embedding, residual, detector_grad, projection = ctx.saved_tensors
        grad = (2.0 / ctx.num_rows) * projection.unsqueeze(-1) * residual
        task_norm = detector_grad.pow(2).sum(dim=-1, keepdim=True)
        coefficient = (grad * detector_grad).sum(
            dim=-1, keepdim=True) / task_norm.clamp_min(1e-12)
        # A saturated detector has effectively no task direction; in that
        # case retain the IntraOrth gradient rather than amplifying roundoff.
        tangent = torch.where(task_norm > 1e-12,
                              grad - coefficient * detector_grad, grad)
        return grad_output * tangent, None, None


class _ConflictOnlyIntraOrth(torch.autograd.Function):
    """Remove only the locally conflicting component of matched IntraOrth.

    The forward objective is unchanged.  Its gradient is projected away from
    the detector direction only when the two loss gradients have a negative
    dot product; aligned IntraOrth updates are retained.  This differs from an
    unconditional tangent projection, which can discard useful common-task
    updates as well as conflicting subtype updates.
    """
    @staticmethod
    def forward(ctx, embedding, residual, detector_grad):
        projection = (embedding * residual).sum(dim=-1)
        ctx.save_for_backward(residual, detector_grad, projection)
        ctx.num_rows = max(int(embedding.size(0)), 1)
        return projection.pow(2).mean()

    @staticmethod
    def backward(ctx, grad_output):
        residual, detector_grad, projection = ctx.saved_tensors
        grad = (2.0 / ctx.num_rows) * projection.unsqueeze(-1) * residual
        task_norm = detector_grad.pow(2).sum(dim=-1, keepdim=True)
        dot = (grad * detector_grad).sum(dim=-1, keepdim=True)
        coefficient = dot / task_norm.clamp_min(1e-12)
        conflicting = (dot < 0) & (task_norm > 1e-12)
        tangent = torch.where(conflicting,
                              grad - coefficient * detector_grad, grad)
        return grad_output * tangent, None, None


class _EndpointConflictOnlyMarginIntraOrth(torch.autograd.Function):
    """Conflict-only projection for the two endpoints of a margin pair.

    The pair loss has opposite feature gradients at its two endpoints.  A
    single projection against ``g_left - g_right`` can therefore hide a real
    conflict through cancellation.  This function projects each endpoint's
    IntraOrth gradient against that endpoint's detector-task gradient separately,
    while leaving the forward scalar exactly equal to the ordinary squared
    margin objective.
    """
    @staticmethod
    def forward(ctx, left, right, axis, detector_left, detector_right):
        projection = ((left - right) * axis).sum(dim=-1)
        ctx.save_for_backward(axis, detector_left, detector_right, projection)
        ctx.num_rows = max(int(left.size(0)), 1)
        return projection.square().mean()

    @staticmethod
    def backward(ctx, grad_output):
        axis, detector_left, detector_right, projection = ctx.saved_tensors
        pair_grad = (2.0 / ctx.num_rows) * projection.unsqueeze(-1) * axis

        def project_endpoint(grad, detector):
            norm_sq = detector.pow(2).sum(dim=-1, keepdim=True)
            dot = (grad * detector).sum(dim=-1, keepdim=True)
            conflicting = (dot < 0) & (norm_sq > 1e-12)
            projected = grad - dot / norm_sq.clamp_min(1e-12) * detector
            return torch.where(conflicting, projected, grad)

        grad_left = project_endpoint(pair_grad, detector_left)
        grad_right = project_endpoint(-pair_grad, detector_right)
        return grad_output * grad_left, grad_output * grad_right, None, None, None


class _OneSidedConflictOnlyMarginIntraOrth(torch.autograd.Function):
    """Raise only the lower task-axis endpoint of a matched object pair."""

    @staticmethod
    def forward(ctx, low, high, axis, detector_low):
        delta = ((high.detach() - low) * axis).sum(dim=-1)
        ctx.save_for_backward(axis, detector_low, delta)
        ctx.num_rows = max(int(low.size(0)), 1)
        return delta.square().mean()

    @staticmethod
    def backward(ctx, grad_output):
        axis, detector_low, delta = ctx.saved_tensors
        grad = -(2.0 / ctx.num_rows) * delta.unsqueeze(-1) * axis
        norm_sq = detector_low.square().sum(dim=-1, keepdim=True)
        dot = (grad * detector_low).sum(dim=-1, keepdim=True)
        conflicting = (dot < 0) & (norm_sq > 1e-12)
        projected = grad - dot / norm_sq.clamp_min(1e-12) * detector_low
        grad = torch.where(conflicting, projected, grad)
        return grad_output * grad, None, None, None


def _detached_uniform_transport(cost, iterations=12):
    """Uniform-marginal entropic OT with a batch-derived cost scale."""
    if cost.numel() == 0:
        return cost
    with torch.no_grad():
        cost = cost.float()
        rows, cols = cost.shape
        temperature = cost.median().clamp_min(1e-3)
        log_kernel = -cost / temperature
        log_u = cost.new_zeros(rows)
        log_v = cost.new_zeros(cols)
        log_row_mass = cost.new_tensor(float(rows)).log()
        log_col_mass = cost.new_tensor(float(cols)).log()
        for _ in range(int(iterations)):
            log_u = (-torch.logsumexp(
                log_kernel + log_v.unsqueeze(0), dim=1) - log_row_mass)
            log_v = (-torch.logsumexp(
                log_kernel + log_u.unsqueeze(1), dim=0) - log_col_mass)
        transport = (log_kernel + log_u.unsqueeze(1) +
                     log_v.unsqueeze(0)).exp()
        return transport / transport.sum().clamp_min(1e-12)


class _EndpointSmoothConflictMarginIntraOrth(torch.autograd.Function):
    """Smooth endpoint conflict handling with no extra loss coefficient.

    A hard projection can remove useful IntraOrth information whenever the measured
    task conflict is only moderate.  The negative cosine itself supplies a
    bounded, scale-free damping factor: zero for aligned gradients and one
    for an exactly opposite gradient.  Each endpoint is still treated
    independently, avoiding the cancellation problem of pair-gradient
    differencing.
    """
    @staticmethod
    def forward(ctx, left, right, axis, detector_left, detector_right):
        projection = ((left - right) * axis).sum(dim=-1)
        ctx.save_for_backward(axis, detector_left, detector_right, projection)
        ctx.num_rows = max(int(left.size(0)), 1)
        return projection.square().mean()

    @staticmethod
    def backward(ctx, grad_output):
        axis, detector_left, detector_right, projection = ctx.saved_tensors
        pair_grad = (2.0 / ctx.num_rows) * projection.unsqueeze(-1) * axis

        def damp_endpoint(grad, detector):
            norm_sq = detector.pow(2).sum(dim=-1, keepdim=True)
            norm_grad = grad.pow(2).sum(dim=-1, keepdim=True).sqrt()
            norm_det = norm_sq.sqrt()
            cosine = (grad * detector).sum(dim=-1, keepdim=True) / (
                norm_grad * norm_det).clamp_min(1e-12)
            conflict_strength = (-cosine).clamp(0.0, 1.0)
            component = (grad * detector).sum(dim=-1, keepdim=True) / \
                norm_sq.clamp_min(1e-12) * detector
            return grad - conflict_strength * component

        grad_left = damp_endpoint(pair_grad, detector_left)
        grad_right = damp_endpoint(-pair_grad, detector_right)
        return grad_output * grad_left, grad_output * grad_right, None, None, None


class _OneSidedSmoothMarginIntraOrth(torch.autograd.Function):
    """Match a weak endpoint to a strong endpoint without lowering it.

    The stronger endpoint is detached and acts only as a target.  This keeps
    the IntraOrth update from reducing already-good bus/van/car margins while still
    lifting the weaker endpoint (typically an unseen-looking instance).
    """
    @staticmethod
    def forward(ctx, low, high, axis, detector_low):
        projection = ((high.detach() - low) * axis).sum(dim=-1)
        ctx.save_for_backward(axis, detector_low, projection)
        ctx.num_rows = max(int(low.size(0)), 1)
        return projection.square().mean()

    @staticmethod
    def backward(ctx, grad_output):
        axis, detector_low, projection = ctx.saved_tensors
        grad = -(2.0 / ctx.num_rows) * projection.unsqueeze(-1) * axis
        norm_sq = detector_low.square().sum(dim=-1, keepdim=True)
        norm_grad = grad.square().sum(dim=-1, keepdim=True).sqrt()
        norm_det = norm_sq.sqrt()
        cosine = (grad * detector_low).sum(dim=-1, keepdim=True) / (
            norm_grad * norm_det).clamp_min(1e-12)
        strength = (-cosine).clamp(0.0, 1.0)
        component = (grad * detector_low).sum(dim=-1, keepdim=True) / \
            norm_sq.clamp_min(1e-12) * detector_low
        return grad_output * (grad - strength * component), None, None, None


class _OneSidedSmoothMarginIntraOrth(torch.autograd.Function):
    """Raise the lower task-margin endpoint without lowering the higher one.

    The high-margin endpoint is a detached target.  This preserves already
    strong known-class responses while giving the weaker endpoint a gradient
    toward the same visual detection margin.  Only the lower endpoint's
    gradient is conflict-damped against its detector-task gradient.
    """
    @staticmethod
    def forward(ctx, low, high, axis, detector_low):
        delta = ((high.detach() - low) * axis).sum(dim=-1)
        ctx.save_for_backward(axis, detector_low, delta)
        ctx.num_rows = max(int(low.size(0)), 1)
        return delta.square().mean()

    @staticmethod
    def backward(ctx, grad_output):
        axis, detector_low, delta = ctx.saved_tensors
        grad = -(2.0 / ctx.num_rows) * delta.unsqueeze(-1) * axis
        norm_sq = detector_low.square().sum(dim=-1, keepdim=True)
        norm_grad = grad.square().sum(dim=-1, keepdim=True).sqrt()
        norm_det = norm_sq.sqrt()
        cosine = (grad * detector_low).sum(dim=-1, keepdim=True) / (
            norm_grad * norm_det).clamp_min(1e-12)
        conflict_strength = (-cosine).clamp(0.0, 1.0)
        component = (grad * detector_low).sum(dim=-1, keepdim=True) / \
            norm_sq.clamp_min(1e-12) * detector_low
        grad = grad - conflict_strength * component
        return grad_output * grad, None, None, None


class _OneSidedHingeMarginIntraOrth(torch.autograd.Function):
    """Lift only a weak endpoint when its margin gap exceeds a dead zone.

    ``high`` is detached and supplies a reference margin.  Unlike the
    previous one-sided square, small stochastic differences are ignored by
    the explicit existing ``dosl_intraorth_margin`` dead zone.  This is important
    when the visual axis is estimated from a moving detector: the auxiliary
    term must not chase every batch-level fluctuation.
    """
    @staticmethod
    def forward(ctx, low, high, axis, detector_low, margin):
        delta = ((high.detach() - low) * axis).sum(dim=-1)
        violation = (delta - margin).clamp_min(0.0)
        ctx.save_for_backward(axis, detector_low, violation)
        ctx.num_rows = max(int(low.size(0)), 1)
        return violation.square().mean()

    @staticmethod
    def backward(ctx, grad_output):
        axis, detector_low, violation = ctx.saved_tensors
        active = (violation > 0).to(violation.dtype).unsqueeze(-1)
        grad = -(2.0 / ctx.num_rows) * violation.unsqueeze(-1) * active * axis
        norm_sq = detector_low.square().sum(dim=-1, keepdim=True)
        norm_grad = grad.square().sum(dim=-1, keepdim=True).sqrt()
        norm_det = norm_sq.sqrt()
        cosine = (grad * detector_low).sum(dim=-1, keepdim=True) / (
            norm_grad * norm_det).clamp_min(1e-12)
        conflict_strength = (-cosine).clamp(0.0, 1.0)
        component = (grad * detector_low).sum(dim=-1, keepdim=True) / \
            norm_sq.clamp_min(1e-12) * detector_low
        grad = grad - conflict_strength * component
        return grad_output * grad, None, None, None, None


class _ProtectedOneSidedHingeMarginIntraOrth(torch.autograd.Function):
    """One-sided IntraOrth with a teacher floor for protected low endpoints."""
    @staticmethod
    def forward(ctx, low, high, axis, detector_low, margin,
                protected, floor_violated, teacher_direction):
        delta = ((high.detach() - low) * axis).sum(dim=-1)
        violation = (delta - margin).clamp_min(0.0)
        ctx.save_for_backward(axis, detector_low, violation, protected,
                              floor_violated, teacher_direction)
        ctx.num_rows = max(int(low.size(0)), 1)
        return violation.square().mean()

    @staticmethod
    def backward(ctx, grad_output):
        (axis, detector_low, violation, protected, floor_violated,
         teacher_direction) = ctx.saved_tensors
        active = (violation > 0).to(violation.dtype).unsqueeze(-1)
        grad = -(2.0 / ctx.num_rows) * violation.unsqueeze(-1) * active * axis
        norm_sq = detector_low.square().sum(dim=-1, keepdim=True)
        norm_grad = grad.square().sum(dim=-1, keepdim=True).sqrt()
        norm_det = norm_sq.sqrt()
        cosine = (grad * detector_low).sum(dim=-1, keepdim=True) / (
            norm_grad * norm_det).clamp_min(1e-12)
        strength = (-cosine).clamp(0.0, 1.0)
        component = (grad * detector_low).sum(dim=-1, keepdim=True) / \
            norm_sq.clamp_min(1e-12) * detector_low
        grad = grad - strength * component

        protect = protected.to(grad.dtype).unsqueeze(-1)
        teacher_norm_sq = teacher_direction.square().sum(
            dim=-1, keepdim=True).clamp_min(1e-12)
        teacher_component = (grad * teacher_direction).sum(
            dim=-1, keepdim=True) / teacher_norm_sq * teacher_direction
        grad = grad - protect * teacher_component
        grad = grad * (~(protected & floor_violated)).to(
            grad.dtype).unsqueeze(-1)
        return (grad_output * grad, None, None, None, None, None, None,
                None)


class _DetectorJacobianTangentIntraOrth(torch.autograd.Function):
    """Matched IntraOrth whose shared-feature gradient avoids the detector Jacobian.
    The forward scalar is the ordinary squared cosine with the GT-matched
    text residual.  In backward, the gradient is computed through the frozen
    semantic classifier map and projected away from a detached basis spanning
    both vehicle/background classification and bounding-box regression head
    sensitivities.  This protects the detector's first-order task directions
    without changing its forward representation or adding a loss weight.
    """
    @staticmethod
    def forward(ctx, shared_feature, classifier_weight, classifier_bias,
                residual, detector_basis):
        shared_feature = shared_feature.float()
        classifier_weight = classifier_weight.float()
        if classifier_bias is not None:
            classifier_bias = classifier_bias.float()
        embedding = F.linear(shared_feature, classifier_weight,
                              classifier_bias)
        norm = embedding.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        normalized = embedding / norm
        projection = (normalized * residual).sum(dim=-1)
        ctx.save_for_backward(shared_feature, classifier_weight, normalized,
                              norm, residual, detector_basis, projection)
        ctx.num_rows = max(int(shared_feature.size(0)), 1)
        return projection.pow(2).mean()

    @staticmethod
    def backward(ctx, grad_output):
        (shared_feature, classifier_weight, normalized, norm, residual,
         detector_basis, projection) = ctx.saved_tensors
        d_projection = (residual - projection.unsqueeze(-1) * normalized) / norm
        grad_embedding = (2.0 / ctx.num_rows) * projection.unsqueeze(-1) * d_projection
        grad_shared = grad_embedding.matmul(classifier_weight)
        if detector_basis.numel() > 0:
            grad_shared = grad_shared - (grad_shared @ detector_basis) @ detector_basis.t()
        return grad_output * grad_shared, None, None, None, None


class _AxisOnlyVehicleCon(torch.autograd.Function):
    """CON value with a vehicle-axis-only backward route.

    Ordinary cosine CON backpropagates through L2 normalization.  That rotates
    the full RoI semantic embedding toward the vehicle text vector and can
    implicitly suppress orthogonal components that still carry localization,
    shape and subtype evidence.  This variant keeps the same scalar forward
    objective for logging/selection, but its feature gradient only increases
    the vehicle-axis component.  It therefore tests whether stronger vehicle
    evidence helps OOD detection without using CON as a residual eraser.
    """

    @staticmethod
    def forward(ctx, embedding, vehicle_axis, margin, linear_mode):
        embedding_f = embedding.float()
        axis = F.normalize(vehicle_axis.float(), dim=0, eps=1e-6)
        normalized = F.normalize(embedding_f, dim=-1, eps=1e-6)
        sim = (normalized * axis.unsqueeze(0)).sum(dim=-1)
        if bool(linear_mode):
            loss = (1.0 - sim).mean()
            grad_sim = -torch.ones_like(sim) / max(int(sim.numel()), 1)
        else:
            target_sim = 1.0 - float(margin)
            gap = F.relu(target_sim - sim)
            loss = gap.pow(2).mean()
            grad_sim = -2.0 * gap / max(int(sim.numel()), 1)
        ctx.save_for_backward(axis, grad_sim)
        ctx.input_dtype = embedding.dtype
        return loss.to(dtype=embedding.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        axis, grad_sim = ctx.saved_tensors
        grad_embedding = grad_sim.unsqueeze(-1) * axis.unsqueeze(0)
        return grad_output * grad_embedding.to(ctx.input_dtype), None, None, None


@HEADS.register_module()
class SLIP_RS_FCBBoxHead(BaseModule):

    _LOSO_QUERYPCGRAD_MODE = (
        'instance_topquality_frozenvisualaxis_'
        'endpoint_conflictonly_margin_loso_querypcgrad')
    _LOSO_QUERY_ACCEPT_MODE = (
        'instance_topquality_frozenvisualaxis_margin_loso_accept')
    _GROUPWISE_CONE_MODE = (
        'instance_topquality_frozenvisualaxis_margin_groupwisecone')
    _LEGACY_FIRSTVALID_MODE = (
        'instance_topquality_frozenvisualaxis_'
        'endpoint_conflictonly_margin_legacyfirstvalid')

    # One registry controls parameterization AND loss dispatch. Keep these in
    # sync: a missed mode previously silently ran feature IntraOrth instead of DMG.
    _DMG_BALANCED_MODES = (
        'dmg_balanced', 'dmg_balanced_task', 'dmg_balanced_consistency',
        'dmg_balanced_topquality', 'dmg_groupbalanced_con',
        'dmg_balanced_vehicle')
    _DMG_MASK_MODES = ('dmg_mask',) + _DMG_BALANCED_MODES

    def __init__(self, 
                 roi_feat_size=7,
                 in_channels=256,
                 num_shared_fcs=2,
                 fc_out_channels=1024,
                 norm_cfg=None,
                 init_cfg=None,
                 embed_dim=512,
                 bbox_coder=dict(
                     type='DeltaXYWHBBoxCoder',
                     clip_border=True,
                     target_means=[0., 0., 0., 0.],
                     target_stds=[0.1, 0.1, 0.2, 0.2]),
                 reg_predictor_cfg=dict(type='Linear'),
                 cls_predictor_cfg=dict(type='Linear'),
                 use_dosl=False,
                 dosl_generic_prompt='vehicle',
                 dosl_domain_prompts=None,
                 dosl_group_prompts=None,
                 dosl_domain_group_map=None,
                 dosl_lambda_con=1.0,
                 dosl_lambda_group_risk_con=0.0,
                 dosl_group_risk_con_mode='image_group_mean',
                 dosl_lambda_vehicle_floor=0.0,
                 dosl_vehicle_floor_mode='pos_neg',
                 dosl_lambda_teacher_rank=0.0,
                 dosl_teacher_rank_mode='pos_hardneg_margin',
                 dosl_lambda_intraorth=1.0,
                 dosl_intraorth_proto_weight=0.25,
                 dosl_intraorth_proto_start_iter=5000,
                 dosl_intraorth_proto_ramp_iters=2500,
                 dosl_con_margin=0.2,
                 dosl_intraorth_margin=0.1,
                 dosl_margin_scale_calibration_batches=1,
                 dosl_margin_scale_offline=False,
                 dosl_margin_scale_offline_batches=100,
                 dosl_protected_domain_ids=None,
                 dosl_intraorth_mode='matched_square',
                 dosl_intraorth_local_gradient_protection=True,
                 dosl_intraorth_use_class_prototypes=False,
                 dosl_intraorth_finepair_subsuper_mean=False,
                 dosl_intraorth_balance_queue_size=64,
                 dosl_intraorth_balance_current_per_domain=4,
                 dosl_intraorth_balance_min_support=8,
                 dosl_intraorth_balance_support_domains=2,
                 dosl_intraorth_balance_equal_quota=False,
                 dosl_bias_subspace_rank=0,
                 dosl_visual_axis_path=None,
                 dosl_inference_residual_max=False,
                 dosl_inference_residual_mode='max',
                 dosl_warmup_epochs=0.0,
                 dosl_ramp_epochs=0.0,
                 dosl_on_cls_embedding=True,
                 dosl_detach_input=False,
                 dosl_gradient_scale=1.0,
                 dosl_detach_cls_for_dosl=False,
                 dosl_feature_pcgrad=False,
                 dosl_intraorth_head_only=False,
                 dosl_intraorth_shared_only=False,
                 dosl_intraorth_adapter_only=False,
                 dosl_coordinate_adapter_rank=0,
                 dosl_lambda_intraorth_variance=0.05,
                 dosl_lambda_intraorth_effective_rank=0.05,
                 dosl_intraorth_variance_floor_ratio=0.50,
                 dosl_intraorth_effective_rank_floor_ratio=0.50,
                 dosl_prototype_gradient_split=False,
                 dosl_use_dmg_masks=False,
                 dosl_dmg_inference_mode='shared',
                 dosl_fusion_mode='none',
                 dosl_lambda_common_cls=0.1,
                 dosl_con_mode='hinge',
                 dosl_legacy_cls_loss=False,
                 use_adaptive_vehicle=False,
                 adaptive_common_min=0.15,
                 adaptive_common_max=0.85,
                 adaptive_gate_sharpness=10.0,
                 adaptive_proto_sim_thr=0.55,
                 adaptive_vehicle_sim_thr=0.20,
                 adaptive_detach_common=False,
                 dosl_con_on_individual=False,
                 dosl_lambda_individual=0.05,
                 use_selective_ood_debias=False,
                 ood_temperature=0.07,
                 ood_entropy_thr=0.80,
                 ood_subtype_max_thr=0.20,
                 ood_vehicle_min_thr=0.15,
                 ood_gate_sharpness=8.0,
                 ood_debias_strength=0.15,
                 use_object_style_norm=False,
                 use_object_style_aux=False,
                 dosl_style_view_only=False,
                 dosl_style_intraorth_only=False,
                 use_object_style_loss=False,
                 use_object_style_token_residual=False,
                 use_gt_object_style_loss=False,
                 object_style_foreground_weighted=False,
                 use_object_style_batch_stats=False,
                 object_style_lowfreq=False,
                 object_style_perturb=False,
                 object_style_strength=0.10,
                 dosl_use_gt_rois=False,
                 use_visual_three_branch=False,
                 visual_three_branch_num_domains=5,
                 visual_three_branch_domain_group_map=None,
                 visual_common_mode='aux_vehicle',
                 visual_group_loss_weights=None,
                 visual_three_branch_aux_weight=1.0,
                 visual_conditioned_common=False,
                 visual_condition_aspect_bins=(0.75, 1.5),
                 visual_dosl_head_only=False,
                 visual_dosl_pcgrad=False,
                 visual_intraorth_center_only=False,
                 visual_intraorth_on_fine_branch=False,
                 visual_intraorth_fine_crosscorr=False,
                 visual_intraorth_text_nullspace=False,
                 visual_intraorth_delta_crosscorr=False,
                 visual_delta_hard_intraorth=False,
                 visual_adversarial_intraorth=False,
                 visual_pairwise_margin_intraorth=False,
                 visual_group_risk_intraorth=False,
                 visual_pairwise_onesided_intraorth=False,
                 visual_meta_gradient_intraorth=False,
                 visual_angle_crosscov_intraorth=False,
                 visual_angle_score_intraorth=False,
                 visual_nuisance_domain_values=None,
                 use_data_common_projection=False,
                 data_common_projection_adaptive=False,
                 visual_detached_vehicle_branch=False,
                 visual_common_mixup=False,
                 visual_common_topquality=False,
                 visual_common_proto_con=False,
                 visual_projected_common_consistency=False,
                 visual_roi_style_exchange=False,
                 dosl_lambda_style_exchange=0.0,
                 visual_roi_style_floor_exchange=False,
                 dosl_lambda_style_floor_exchange=0.0,
                 dosl_style_floor_margin=0.0,
                 loss_cls=dict(
                     type='CrossEntropyLoss',
                     use_sigmoid=False,
                     loss_weight=1.0),
                 loss_bbox=dict(
                     type='SmoothL1Loss', beta=1.0, loss_weight=1.0),
                 use_iou_aware_vehicle_cls=False,
                 use_vehicle_quality=False,
                 vehicle_quality_loss_weight=1.0,
                 vehicle_focal_cls=False,
                 vehicle_hard_negative_cls=False,
                 vehicle_objectness_sidecar=False,
                 vehicle_objectness_positive_only=False,
                 *args, 
                 **kwargs):
        super(SLIP_RS_FCBBoxHead, self).__init__(
            *args, init_cfg=init_cfg, **kwargs)
        self.roi_feat_size = _pair(roi_feat_size)
        self.roi_feat_area = self.roi_feat_size[0] * self.roi_feat_size[1]
        self.in_channels = in_channels  # 256
        self.reg_predictor_cfg = reg_predictor_cfg
        self.cls_predictor_cfg = cls_predictor_cfg
        self.fp16_enabled = False

        self.bbox_coder = build_bbox_coder(bbox_coder)
        self.loss_cls = build_loss(loss_cls)
        self.loss_bbox = build_loss(loss_bbox)
        self.use_iou_aware_vehicle_cls = bool(use_iou_aware_vehicle_cls)
        self.use_vehicle_quality = bool(use_vehicle_quality)
        self.vehicle_quality_loss_weight = float(vehicle_quality_loss_weight)
        # A one-class vehicle detector otherwise averages three times as
        # many easy background RoIs as positive RoIs.  The optional focal
        # path keeps the same two-logit interface and inference, but uses a
        # fixed, standard gamma=2 focal objective with separate foreground
        # and background means.  It is intentionally opt-in so historical
        # checkpoints/configurations remain bitwise-compatible.
        self.vehicle_focal_cls = bool(vehicle_focal_cls)
        # Deterministic OHEM for the one-class vehicle classifier.  This
        # retains the original softmax/CE score geometry while preventing
        # easy sampled background RoIs from dominating the positive signal.
        # The retained-negative count is derived from the current positive
        # count, so this introduces no class-weight hyperparameter.
        self.vehicle_hard_negative_cls = bool(vehicle_hard_negative_cls)
        # A detached visual foreground sidecar complements the CLIP semantic
        # score without changing the backbone/shared RoI representation.
        # Its zero initialization makes the initial detector exactly equal to
        # the canonical baseline; training learns only a one-dimensional
        # vehicle-vs-background visual logit.
        self.vehicle_objectness_sidecar = bool(vehicle_objectness_sidecar)
        self.vehicle_objectness_positive_only = bool(
            vehicle_objectness_positive_only)
        self.dosl_intraorth_finepair_subsuper_mean = bool(dosl_intraorth_finepair_subsuper_mean)
        if self.dosl_intraorth_finepair_subsuper_mean:
            assert use_dosl and dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
            assert not dosl_intraorth_use_class_prototypes
            assert len(dosl_domain_prompts) == 92
        self.use_dosl = bool(use_dosl)
        self.dosl_generic_prompt = dosl_generic_prompt
        self.dosl_domain_prompts = list(dosl_domain_prompts or [])
        self.dosl_group_prompts = list(dosl_group_prompts or [])
        self.dosl_domain_group_map = list(dosl_domain_group_map or [])
        self.dosl_lambda_con = float(dosl_lambda_con)
        self.dosl_lambda_group_risk_con = float(dosl_lambda_group_risk_con)
        self.dosl_group_risk_con_mode = str(dosl_group_risk_con_mode)
        self.dosl_lambda_vehicle_floor = float(dosl_lambda_vehicle_floor)
        self.dosl_vehicle_floor_mode = str(dosl_vehicle_floor_mode)
        self.dosl_lambda_teacher_rank = float(dosl_lambda_teacher_rank)
        self.dosl_teacher_rank_mode = str(dosl_teacher_rank_mode)
        self.dosl_protected_domain_ids = list(dosl_protected_domain_ids or [])
        self.dosl_lambda_intraorth = float(dosl_lambda_intraorth)
        self.dosl_intraorth_proto_weight = float(dosl_intraorth_proto_weight)
        self.dosl_intraorth_proto_start_iter = max(
            int(dosl_intraorth_proto_start_iter), 0)
        self.dosl_intraorth_proto_ramp_iters = max(
            int(dosl_intraorth_proto_ramp_iters), 0)
        # Set by IntraOrthPrototypeScheduleHook before each training iteration.
        # It is deliberately not a parameter or checkpointed training state.
        self.dosl_intraorth_proto_iter = 0
        self.dosl_con_margin = float(dosl_con_margin)
        self.dosl_intraorth_margin = float(dosl_intraorth_margin)
        # Isolate the pre-EMA (2026-09-11) first-valid-batch updater without
        # changing the reference graph, objective, or endpoint backward.
        self.dosl_legacy_firstvalid = (
            str(dosl_intraorth_mode) == self._LEGACY_FIRSTVALID_MODE)
        if self.dosl_legacy_firstvalid:
            dosl_intraorth_mode = (
                'instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin')
        self.dosl_margin_scale_calibration_batches = max(
            int(dosl_margin_scale_calibration_batches), 1)
        # When enabled, a runner hook performs a no-gradient calibration pass
        # before the first optimizer step.  The resulting robust scale is
        # frozen for the complete training run, so the IntraOrth denominator cannot
        # shrink as the representation learns.
        self.dosl_margin_scale_offline = bool(dosl_margin_scale_offline)
        self.dosl_margin_scale_offline_batches = max(
            int(dosl_margin_scale_offline_batches), 1)
        self._offline_margin_scale_calibrating = False
        self._offline_margin_scale_values = []
        self.dosl_intraorth_mode = str(dosl_intraorth_mode)
        self.dosl_intraorth_local_gradient_protection = bool(
            dosl_intraorth_local_gradient_protection)
        if (not self.dosl_intraorth_local_gradient_protection and
                self.dosl_intraorth_mode != 'instance_topquality_frozenvisualaxis_margin'):
            raise ValueError(
                'Disabling local gradient protection is supported only for '
                'instance_topquality_frozenvisualaxis_margin')
        # Optional baseline extension: detached, cumulative fine-class means
        # may participate in near-pair mining.  The default is false so all
        # historical IntraOrth modes retain their original graph.
        self.dosl_intraorth_use_class_prototypes = bool(
            dosl_intraorth_use_class_prototypes)
        # The new experiment is an adapter/geometry variant of the validated
        # balanced FIFO IntraOrth graph.  Keep the dispatch name used by the graph
        # unchanged so all existing pair mining and quota code remains
        # identical; retain the public variant for the new auxiliary terms.
        self.dosl_intraorth_variant = self.dosl_intraorth_mode
        if self.dosl_intraorth_variant == 'balancedqueue_var_adapter':
            self.dosl_intraorth_mode = (
                'instance_topquality_frozenvisualaxis_balancedqueue_margin')
        self.dosl_lambda_intraorth_variance = float(dosl_lambda_intraorth_variance)
        self.dosl_lambda_intraorth_effective_rank = float(
            dosl_lambda_intraorth_effective_rank)
        self.dosl_intraorth_variance_floor_ratio = float(
            dosl_intraorth_variance_floor_ratio)
        self.dosl_intraorth_effective_rank_floor_ratio = float(
            dosl_intraorth_effective_rank_floor_ratio)
        if not 0.0 <= self.dosl_intraorth_variance_floor_ratio <= 1.0:
            raise ValueError('dosl_intraorth_variance_floor_ratio must be in [0, 1]')
        if not 0.0 <= self.dosl_intraorth_effective_rank_floor_ratio <= 1.0:
            raise ValueError(
                'dosl_intraorth_effective_rank_floor_ratio must be in [0, 1]')
        self.dosl_intraorth_balance_queue_size = max(
            int(dosl_intraorth_balance_queue_size), 1)
        self.dosl_intraorth_balance_current_per_domain = max(
            int(dosl_intraorth_balance_current_per_domain), 1)
        self.dosl_intraorth_balance_min_support = max(
            int(dosl_intraorth_balance_min_support), 1)
        self.dosl_intraorth_balance_support_domains = max(
            int(dosl_intraorth_balance_support_domains), 1)
        self.dosl_intraorth_balance_equal_quota = bool(
            dosl_intraorth_balance_equal_quota)
        # ``bias_subspace_safe`` builds a detached, low-rank visual bias
        # subspace from one high-quality RoI per labelled GT/group.  A rank
        # of zero means the intrinsic rank (number of observed groups minus
        # one), so no extra rank sweep is hidden in the objective.
        self.dosl_bias_subspace_rank = int(dosl_bias_subspace_rank)
        if self.dosl_bias_subspace_rank < 0:
            raise ValueError('dosl_bias_subspace_rank must be >= 0')
        self.dosl_visual_axis_path = dosl_visual_axis_path
        # Optional parameter-free inference view.  This is deliberately
        # independent from the train-time IntraOrth dispatch: a stable training
        # objective can be retained while the detector uses the conservative
        # max(original, residual-debiased) vehicle score at test time.
        self.dosl_inference_residual_max = bool(dosl_inference_residual_max)
        self.dosl_inference_residual_mode = str(dosl_inference_residual_mode)
        self.dosl_warmup_epochs = float(dosl_warmup_epochs)
        self.dosl_ramp_epochs = float(dosl_ramp_epochs)
        self.dosl_on_cls_embedding = bool(dosl_on_cls_embedding)
        self.dosl_detach_input = bool(dosl_detach_input)
        self.dosl_gradient_scale = float(dosl_gradient_scale)
        self.dosl_detach_cls_for_dosl = bool(dosl_detach_cls_for_dosl)
        self.dosl_feature_pcgrad = bool(dosl_feature_pcgrad)
        self.dosl_intraorth_head_only = bool(dosl_intraorth_head_only)
        self.dosl_intraorth_shared_only = bool(dosl_intraorth_shared_only)
        self.dosl_intraorth_adapter_only = bool(dosl_intraorth_adapter_only)
        self.dosl_coordinate_adapter_rank = int(dosl_coordinate_adapter_rank)
        self.dosl_prototype_gradient_split = bool(dosl_prototype_gradient_split)
        self.dosl_use_dmg_masks = bool(dosl_use_dmg_masks)
        self.dosl_dmg_inference_mode = str(dosl_dmg_inference_mode)
        self.dosl_fusion_mode = str(dosl_fusion_mode)
        self.dosl_lambda_common_cls = float(dosl_lambda_common_cls)
        self.dosl_con_mode = str(dosl_con_mode)
        self.dosl_legacy_cls_loss = bool(dosl_legacy_cls_loss)
        self.use_adaptive_vehicle = bool(use_adaptive_vehicle)
        self.adaptive_common_min = float(adaptive_common_min)
        self.adaptive_common_max = float(adaptive_common_max)
        self.adaptive_gate_sharpness = float(adaptive_gate_sharpness)
        self.adaptive_proto_sim_thr = float(adaptive_proto_sim_thr)
        self.adaptive_vehicle_sim_thr = float(adaptive_vehicle_sim_thr)
        self.adaptive_detach_common = bool(adaptive_detach_common)
        self.dosl_con_on_individual = bool(dosl_con_on_individual)
        self.dosl_lambda_individual = float(dosl_lambda_individual)
        self.use_selective_ood_debias = bool(use_selective_ood_debias)
        self.ood_temperature = float(ood_temperature)
        self.ood_entropy_thr = float(ood_entropy_thr)
        self.ood_subtype_max_thr = float(ood_subtype_max_thr)
        self.ood_vehicle_min_thr = float(ood_vehicle_min_thr)
        self.ood_gate_sharpness = float(ood_gate_sharpness)
        self.ood_debias_strength = float(ood_debias_strength)
        # Object-level style normalisation is deliberately independent of a
        # fine-grained label at inference.  Labels are consumed only by its
        # training loss below, never by this forward transform.
        self.use_object_style_norm = bool(use_object_style_norm)
        # An auxiliary object-style view is deliberately different from the
        # historical ``use_object_style_norm`` path: it never replaces the
        # RoI feature consumed by the detector.  It is used only to supply
        # the existing CON/IntraOrth supervision with an appearance-normalized,
        # object-aligned view during training.
        self.use_object_style_aux = bool(use_object_style_aux)
        # Use the normalized object view only for the DoSL supervision path.
        # The detector's ordinary classifier/regressor still consumes the
        # unnormalized RoI feature, avoiding a scene/style transform in the
        # prediction path while giving CON/IntraOrth an object-aligned view.
        self.dosl_style_view_only = bool(dosl_style_view_only)
        # Keep the established raw RoI embedding for CON, while allowing an
        # object-normalized view to supply only the IntraOrth source.  This isolates
        # the style experiment from the already calibrated vehicle alignment.
        self.dosl_style_intraorth_only = bool(dosl_style_intraorth_only)
        # Compute an object-level mean/std descriptor and apply the existing
        # leave-one-group-out style-commonality loss, without replacing the
        # detector RoI feature.  This isolates the normalization statistics
        # from the prediction path and reuses the fixed IntraOrth coefficient.
        self.use_object_style_loss = bool(use_object_style_loss)
        self.use_gt_object_style_loss = bool(use_gt_object_style_loss)
        self.use_object_style_token_residual = bool(
            use_object_style_token_residual)
        self.object_style_foreground_weighted = bool(
            object_style_foreground_weighted)
        # When enabled, object-style statistics are accumulated only from
        # positive, GT-matched RoIs.  This is the target-level counterpart of
        # image StyleNorm: no scene background or negative proposals enter the
        # reference distribution.  The cumulative statistics are deterministic
        # (no momentum hyperparameter) and are used only by the auxiliary DoSL
        # view, never by the detector's main RoI path.
        self.use_object_style_batch_stats = bool(use_object_style_batch_stats)
        self.object_style_lowfreq = bool(object_style_lowfreq)
        self.object_style_perturb = bool(object_style_perturb)
        self.object_style_strength = float(object_style_strength)
        # Apply DoSL to exact GT-aligned RoIs instead of a mixture of
        # partially-overlapping sampled proposals.  This is training-only;
        # detector inference remains proposal based.
        self.dosl_use_gt_rois = bool(dosl_use_gt_rois)
        self.use_visual_three_branch = bool(use_visual_three_branch)
        self.visual_three_branch_num_domains = int(visual_three_branch_num_domains)
        self.visual_three_branch_domain_group_map = list(
            visual_three_branch_domain_group_map or [])
        self.visual_common_mode = str(visual_common_mode)
        if self.visual_common_mode not in ('aux_vehicle', 'main_group_loo'):
            raise ValueError('visual_common_mode must be aux_vehicle or '
                             'main_group_loo')
        self.visual_group_loss_weights = list(visual_group_loss_weights or [])
        if (self.visual_group_loss_weights and
                len(self.visual_group_loss_weights) !=
                self.visual_three_branch_num_domains):
            raise ValueError('visual_group_loss_weights must provide one '
                             'fixed weight per auxiliary group')
        if (self.visual_group_loss_weights and
                any(float(value) <= 0 for value in
                    self.visual_group_loss_weights)):
            raise ValueError('visual_group_loss_weights must be positive')
        if (self.visual_three_branch_domain_group_map and
                max(self.visual_three_branch_domain_group_map) >=
                self.visual_three_branch_num_domains):
            raise ValueError('visual_three_branch_domain_group_map has an '
                             'out-of-range group id')
        self.visual_three_branch_aux_weight = float(visual_three_branch_aux_weight)
        self.visual_conditioned_common = bool(visual_conditioned_common)
        self.visual_condition_aspect_bins = tuple(
            float(value) for value in visual_condition_aspect_bins)
        if tuple(sorted(self.visual_condition_aspect_bins)) != \
                self.visual_condition_aspect_bins:
            raise ValueError('visual_condition_aspect_bins must be sorted')
        self.visual_condition_count = 4 * (len(self.visual_condition_aspect_bins) + 1)
        # Restrict DoSL updates to the semantic classification matrix.  The
        # ordinary detection embedding, shared RoI MLP, FPN and backbone keep
        # receiving their gradients exclusively from detector losses.
        self.visual_dosl_head_only = bool(visual_dosl_head_only)
        # Conflict removal is defined at the only parameter shared by the
        # head-only detector and its auxiliary losses (``fc_cls``).  It is
        # opt-in so historical checkpoints/configs retain their behavior.
        self.visual_dosl_pcgrad = bool(visual_dosl_pcgrad)
        # A centre-only IntraOrth removes the group-dependent residual mean while
        # retaining ROI-level variance for shape, pose and localization.
        self.visual_intraorth_center_only = bool(visual_intraorth_center_only)
        self.visual_intraorth_on_fine_branch = bool(visual_intraorth_on_fine_branch)
        self.visual_intraorth_fine_crosscorr = bool(visual_intraorth_fine_crosscorr)
        # Preserve the frozen vehicle/background score plane while IntraOrth
        # removes group-specific correlation in its orthogonal complement.
        self.visual_intraorth_text_nullspace = bool(visual_intraorth_text_nullspace)
        # Cross-covariance may be imposed on the fine-tuning delta rather
        # than the pretrained semantic feature itself.  This preserves the
        # detector's original vehicle evidence and removes only newly learned
        # group-specific drift.
        self.visual_intraorth_delta_crosscorr = bool(visual_intraorth_delta_crosscorr)
        # A structural alternative to the previous soft IntraOrth penalties.  The
        # detector may adapt only in the complement of the fine-discriminant
        # subspace, while the fine auxiliary task may adapt only inside that
        # subspace.  The split is applied to the update from a frozen initial
        # semantic head, not to the complete pretrained representation.
        self.visual_delta_hard_intraorth = bool(visual_delta_hard_intraorth)
        # A discriminator estimates fine-group information from the unchanged
        # detector embedding.  Its adversarial feature gradient is routed
        # through feature-level PCGrad; inference never sees this branch.
        self.visual_adversarial_intraorth = bool(visual_adversarial_intraorth)
        # Functional CON/IntraOrth: preserve every visual direction but require
        # cross-group mixtures to retain vehicle evidence and fine residuals
        # to be neutral with respect to the vehicle/background margin.
        self.visual_pairwise_margin_intraorth = bool(visual_pairwise_margin_intraorth)
        # Functional CON/IntraOrth evaluated on the detector's *actual* positive
        # BCE risk.  This avoids treating an embedding/text cosine proxy as
        # the vehicle decision and, unlike a variance penalty, never lowers
        # a strong group's vehicle score merely to equalise groups.
        self.visual_group_risk_intraorth = bool(visual_group_risk_intraorth)
        # Pairwise functional IntraOrth in the exact vehicle decision direction.
        # It raises only the weaker group's unit semantic margin to the
        # stronger group's detached value; it never lowers an easy group.
        self.visual_pairwise_onesided_intraorth = bool(
            visual_pairwise_onesided_intraorth)
        # Leave-one-group-out functional IntraOrth: source-group detector updates
        # must agree with the held-out group's vehicle-loss update.  It acts
        # on update geometry, not on visual centre equality.
        self.visual_meta_gradient_intraorth = bool(visual_meta_gradient_intraorth)
        # Fine vehicle categories are semantics, not nuisance domains.  This
        # mode keeps their residual directions fixed and removes only their
        # coupling to an observed acquisition domain (e.g. UAV angle).
        self.visual_angle_crosscov_intraorth = bool(visual_angle_crosscov_intraorth)
        # A conditionally estimated acquisition residual should not move the
        # vehicle/background decision.  This is distinct from cross-cov IntraOrth:
        # it needs persistent (fine group, angle) prototypes because a batch
        # has only one source image per fine group.
        self.visual_angle_score_intraorth = bool(visual_angle_score_intraorth)
        self.visual_nuisance_domain_values = tuple(
            int(value) for value in (visual_nuisance_domain_values or []))
        if (len(set(self.visual_nuisance_domain_values)) !=
                len(self.visual_nuisance_domain_values)):
            raise ValueError('visual_nuisance_domain_values must be unique')
        self._visual_nuisance_domain_to_index = {
            value: index for index, value in enumerate(
                self.visual_nuisance_domain_values)}
        # Data-derived commonality projection.  This is deliberately
        # parameter-free: training only accumulates one visual centroid per
        # observed fine-class group, while inference projects out the
        # between-group directions and keeps the original detector score as a
        # conservative fallback.  It therefore cannot create a second
        # classifier or introduce another loss-weight tuning loop.
        self.use_data_common_projection = bool(
            use_data_common_projection)
        self.data_common_projection_adaptive = bool(
            data_common_projection_adaptive)
        self.visual_detached_vehicle_branch = bool(
            visual_detached_vehicle_branch)
        # Train the detached common branch with cross-group virtual
        # midpoints while calibrating it to the main detector margin.  This
        # is a structural sidecar objective: it never changes the backbone,
        # shared RoI features, bbox regressor, or main classifier.
        self.visual_common_mixup = bool(visual_common_mixup)
        # Object-level common-support supervision.  When enabled, each GT
        # contributes exactly one (highest-IoU) positive RoI to the detached
        # common branch; overlapping proposals no longer receive multiple
        # votes for the same object.
        self.visual_common_topquality = bool(visual_common_topquality)
        # Leave-one-group-out CON on the detached common branch.  The source
        # group is pulled toward the mean of the other observed groups, while
        # the target prototype is detached.  This is an auxiliary branch
        # objective and cannot rewrite the detector's main representation.
        self.visual_common_proto_con = bool(visual_common_proto_con)
        # Training-only visual invariance: estimate the between-subtype
        # subspace from labelled positive RoI embeddings, project that
        # subspace out of an auxiliary view, and require the projected view
        # to solve the same vehicle/background task.  The main embedding and
        # inference path are unchanged; the projection basis is detached.
        self.visual_projected_common_consistency = bool(
            visual_projected_common_consistency)
        # Object-level MixStyle intervention.  Positive GT-aligned RoI
        # feature maps exchange channel statistics across observed vehicle
        # groups; the unchanged spatial/content tensor is trained to retain
        # the vehicle decision and box geometry.  Inference remains the main
        # detector path, so this cannot create sidecar false positives.
        self.visual_roi_style_exchange = bool(visual_roi_style_exchange)
        self.dosl_lambda_style_exchange = float(dosl_lambda_style_exchange)
        # Conservative object-style intervention.  Unlike the historical
        # exchange loss, this uses only one highest-IoU RoI per GT object and
        # imposes a one-sided floor: replacing style must not lower the
        # original vehicle score.  It is a training-only auxiliary view.
        self.visual_roi_style_floor_exchange = bool(
            visual_roi_style_floor_exchange)
        self.dosl_lambda_style_floor_exchange = float(
            dosl_lambda_style_floor_exchange)
        self.dosl_style_floor_margin = float(dosl_style_floor_margin)
        self.data_common_num_groups = max(
            self.dosl_domain_group_map, default=-1) + 1
        if self.data_common_num_groups <= 0:
            self.data_common_num_groups = max(
                len(self.dosl_group_prompts),
                len(self.dosl_domain_prompts), 1)
        self.epoch = 0

        self.num_shared_fcs = num_shared_fcs
        self.fc_out_channels = fc_out_channels
        self.norm_cfg = norm_cfg

        # add shared convs and fcs
        shared_fcs_in_channels = self.in_channels * self.roi_feat_area
        shared_fcs_out_channels = self.fc_out_channels
        self.shared_fcs = \
            self._add_fc_branch(
                num_branch_fcs=self.num_shared_fcs, in_channels=shared_fcs_in_channels, out_channels=shared_fcs_out_channels)

        self.relu = nn.ReLU(inplace=True)

        # reconstruct fc_cls and fc_reg
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        cls_channels = embed_dim

        self.fc_cls = build_linear_layer(
            self.cls_predictor_cfg,
            in_features=self.fc_out_channels,
            out_features=cls_channels)
        self.prototype_gradient_split = (
            PrototypeGradientSplit(self.fc_out_channels)
            if self.dosl_prototype_gradient_split else None)
        if self.dosl_prototype_gradient_split:
            if (not self.dosl_on_cls_embedding or self.dosl_gradient_scale != 1.0
                    or self.dosl_detach_input or self.dosl_coordinate_adapter_rank
                    or self.use_visual_three_branch or self.dosl_use_dmg_masks
                    or self.dosl_feature_pcgrad or self.dosl_intraorth_head_only
                    or self.dosl_intraorth_shared_only or self.dosl_intraorth_adapter_only
                    or self.dosl_detach_cls_for_dosl):
                raise ValueError('Prototype split requires the unmodified main embedding path')
            if not self.dosl_visual_axis_path:
                raise ValueError('Prototype split requires frozen visual prototypes')
        self.fc_objectness = None
        if self.vehicle_objectness_sidecar:
            _rng_state_objectness = torch.random.get_rng_state()
            self.fc_objectness = nn.Linear(self.fc_out_channels, 1)
            torch.random.set_rng_state(_rng_state_objectness)
            nn.init.zeros_(self.fc_objectness.weight)
            nn.init.zeros_(self.fc_objectness.bias)
        # DMG-style specificity masks live on the trainable ROI task-FC
        # activation.  The unmasked path remains the shared invariant path;
        # masks only allocate auxiliary subtype-specific capacity.
        self.dosl_mask_logits = None
        self.dosl_shared_mask_logits = None
        self.dosl_residual_strength = None
        if self.dosl_intraorth_mode == 'learned_residual_projector':
            n_residual_groups = max(1, len(self.dosl_group_prompts) or
                                    len(self.dosl_domain_prompts))
            # Tanh parameterisation starts at the identity (zero projection)
            # and lets IntraOrth learn only how much of each fine-class residual to
            # remove.  The detector feature itself never receives this
            # objective's gradient.
            self.dosl_residual_strength = nn.Parameter(
                torch.zeros(n_residual_groups))
        if self.dosl_use_dmg_masks:
            n_mask_groups = max(1, max(self.dosl_domain_group_map, default=0) + 1)
            # Deterministic, zero-RNG symmetry breaking.  DMG learns
            # different subnetworks from the beginning; identical logits
            # would make the soft-IoU overlap stationary at p=0.5 for every
            # group and leave the specificity masks indistinguishable.
            channels = torch.arange(self.fc_out_channels, dtype=torch.float32)
            groups = torch.arange(n_mask_groups, dtype=torch.float32).unsqueeze(1)
            # A moderate deterministic spread gives each subnetwork a real
            # capacity difference at iteration zero (p roughly 0.38--0.62)
            # while retaining the same expected 50% capacity as DMG.
            if self.dosl_intraorth_mode in self._DMG_BALANCED_MODES:
                # Balanced DMG parameterisation: a clearly shared capacity
                # is reserved for invariance, while the remaining capacity
                # is competitively allocated to one fine-group per channel.
                # This avoids the stationary p=0.5 solution of independent
                # sigmoid masks and makes the IntraOrth gradient act only on the
                # specificity allocation.
                init_logits = -0.35 + 0.55 * torch.sin(
                    (channels.unsqueeze(0) + 1.0) * (groups + 1.0) * 0.37)
                shared_init = 1.10 + 0.10 * torch.cos(
                    (channels + 1.0) * 0.23)
                self.dosl_shared_mask_logits = nn.Parameter(shared_init)
            else:
                init_logits = 0.50 * torch.sin((channels.unsqueeze(0) + 1.0) *
                                                (groups + 1.0) * 0.37)
            self.dosl_mask_logits = nn.Parameter(init_logits)
        # A zero-initialized residual LoRA in the 512-D CLIP embedding space.
        # It starts as the exact pretrained detector representation, then can
        # make one shared low-rank correction used by *both* detection logits
        # and DoSL.  This supplies the coordinate-compatibility assumption of
        # CON/IntraOrth without asking either loss to rotate the full classifier
        # space on its own.  Preserve the RNG stream so enabling this optional
        # module does not alter the seeded detector-layer initialization.
        self.dosl_coordinate_down = None
        self.dosl_coordinate_up = None
        if self.dosl_coordinate_adapter_rank > 0:
            if self.dosl_coordinate_adapter_rank > cls_channels:
                raise ValueError('dosl_coordinate_adapter_rank must not exceed embed_dim')
            _rng_state_coordinate = torch.random.get_rng_state()
            self.dosl_coordinate_down = nn.Linear(
                cls_channels, self.dosl_coordinate_adapter_rank, bias=False)
            self.dosl_coordinate_up = nn.Linear(
                self.dosl_coordinate_adapter_rank, cls_channels, bias=False)
            torch.random.set_rng_state(_rng_state_coordinate)
            nn.init.zeros_(self.dosl_coordinate_up.weight)
        # Individual branch keeps subtype-discriminative information.  The
        # common branch is initialized identically so enabling the new design
        # does not introduce a random classifier jump under a fixed seed.
        # Preserve the historical fixed-seed initialization of all following
        # layers: constructing an auxiliary Linear would otherwise consume
        # RNG state and silently change fc_reg/backbone behavior.
        _rng_state = torch.random.get_rng_state()
        self.fc_vehicle = build_linear_layer(
            self.cls_predictor_cfg,
            in_features=self.fc_out_channels,
            out_features=cls_channels)
        torch.random.set_rng_state(_rng_state)
        with torch.no_grad():
            self.fc_vehicle.weight.copy_(self.fc_cls.weight)
            if self.fc_cls.bias is not None:
                self.fc_vehicle.bias.copy_(self.fc_cls.bias)
        self.fc_fine = None
        self.fc_fine_cls = None
        self.fc_visual_adv_cls = None
        if self.use_visual_three_branch:
            # Fine branch lives in the same 512-D visual coordinate system as
            # the main and vehicle branches.  Its classifier is purely
            # visual (no text prompts), so IntraOrth can use empirical visual
            # prototypes and remains meaningful for unseen vehicle types.
            _rng_state_fine = torch.random.get_rng_state()
            self.fc_fine = build_linear_layer(
                self.cls_predictor_cfg,
                in_features=self.fc_out_channels,
                out_features=cls_channels)
            self.fc_fine_cls = nn.Linear(
                cls_channels, self.visual_three_branch_num_domains)
            torch.random.set_rng_state(_rng_state_fine)
            with torch.no_grad():
                self.fc_fine.weight.copy_(self.fc_cls.weight)
                if self.fc_cls.bias is not None and self.fc_fine.bias is not None:
                    self.fc_fine.bias.copy_(self.fc_cls.bias)
        if self.visual_adversarial_intraorth:
            # Preserve the fixed-seed initialization of every detector layer.
            # This probe is training-only and receives detached features when
            # learning its classifier, so it cannot alter the detector except
            # through the explicit IntraOrth gradient below.
            _rng_state_adv = torch.random.get_rng_state()
            self.fc_visual_adv_cls = nn.Linear(
                cls_channels, self.visual_three_branch_num_domains)
            torch.random.set_rng_state(_rng_state_adv)
        # The historical vehicle configuration regularized ``fc_cls``
        # directly.  Do not instantiate an unused projection in that mode:
        # besides wasting parameters it shifts the seeded initialization of
        # ``fc_reg`` and makes the original experiment irreproducible.
        self.fc_dosl = None
        self.fc_style = None
        # Parameters are deterministic initialisers, so enabling this module
        # does not advance the fixed-seed RNG stream of detector layers.
        self.object_style_scale = None
        self.object_style_bias = None
        self.object_style_theta = None
        self.object_style_omega = None
        if self.use_object_style_norm or self.use_object_style_aux:
            self.object_style_scale = nn.Parameter(
                torch.ones(1, self.in_channels, 1, 1))
            self.object_style_bias = nn.Parameter(
                torch.zeros(1, self.in_channels, 1, 1))
            # Exact DoSL affine parameters: zero initialization makes either
            # per-RoI or positive-object-reference StyleNorm identity at step
            # zero.  This is distinct from the legacy residual InstanceNorm
            # ablation above.
            self.object_style_theta = nn.Parameter(
                torch.zeros(1, self.in_channels, 1, 1))
            self.object_style_omega = nn.Parameter(
                torch.zeros(1, self.in_channels, 1, 1))
        self.object_style_token_down = None
        self.object_style_token_up = None
        if self.use_object_style_token_residual:
            # Reuse the established LoRA rank (8) rather than introducing a
            # separately tuned capacity.  Zero-initialized up projection makes
            # this branch exactly identical to the preceding object-style
            # view at iteration zero.
            token_rank = min(8, self.in_channels)
            _rng_state_token = torch.random.get_rng_state()
            self.object_style_token_down = nn.Linear(
                self.in_channels, token_rank, bias=False)
            self.object_style_token_up = nn.Linear(
                token_rank, self.in_channels, bias=False)
            torch.random.set_rng_state(_rng_state_token)
            nn.init.kaiming_uniform_(self.object_style_token_down.weight,
                                     a=5 ** 0.5)
            nn.init.zeros_(self.object_style_token_up.weight)
        if self.use_object_style_batch_stats:
            self.register_buffer('object_style_stat_sum',
                                 torch.zeros(self.in_channels))
            self.register_buffer('object_style_stat_sq_sum',
                                 torch.zeros(self.in_channels))
            self.register_buffer('object_style_stat_count',
                                 torch.zeros(1))
        self._dosl_synced = False
        self._vehicle_synced = False
        # Lazily captured checkpoint reference for the new delta-IntraOrth route.
        # Capturing on first forward is necessary because MMDetection loads
        # ``load_from`` after module construction.  Only the semantic RoI
        # head is duplicated; the ConvNeXt backbone is not.
        self._delta_intraorth_reference_ready = False
        self._delta_intraorth_reference_shared = None
        self._delta_intraorth_reference_cls_weight = None
        self._delta_intraorth_reference_cls_bias = None
        if self.dosl_intraorth_mode == 'style_statistics':
            # A style-only image embedding built from channel statistics of
            # the RoI feature map.  Mean/std retain appearance information but
            # discard most instance geometry and subtype shape cues, so IntraOrth
            # cannot directly erase the detector's semantic embedding.
            _rng_state_style = torch.random.get_rng_state()
            self.fc_style = build_linear_layer(
                self.cls_predictor_cfg,
                in_features=self.in_channels * 2,
                out_features=cls_channels)
            torch.random.set_rng_state(_rng_state_style)
        if not self.dosl_on_cls_embedding:
            # Keep the seeded initialization of fc_reg unchanged when the
            # optional independent DoSL branch is enabled.
            _rng_state_dosl = torch.random.get_rng_state()
            self.fc_dosl = build_linear_layer(
                self.cls_predictor_cfg,
                in_features=self.fc_out_channels,
                out_features=cls_channels)
            torch.random.set_rng_state(_rng_state_dosl)
            # ``load_state_dict`` invokes module loaders before child
            # parameters have necessarily been populated.  A post-load hook
            # is therefore needed to copy the legacy fc_cls checkpoint into
            # this newly introduced branch after both layers are complete.
            self.register_load_state_dict_post_hook(
                self._sync_dosl_after_checkpoint)
        
        out_dim_reg = 4
        self.fc_reg = build_linear_layer(
            self.reg_predictor_cfg,
            in_features=self.fc_out_channels,
            out_features=out_dim_reg)
        self.fc_vehicle_quality = None
        if self.use_vehicle_quality:
            # The quality branch is a detection-native common-vehicle scorer:
            # it predicts whether an RoI is a well-localized vehicle, trained
            # by sampler IoU targets.  Preserve the RNG stream so enabling it
            # does not silently change fc_reg or other historical layers.
            _rng_state_quality = torch.random.get_rng_state()
            self.fc_vehicle_quality = nn.Linear(self.fc_out_channels, 1)
            torch.random.set_rng_state(_rng_state_quality)
        
        if init_cfg is None:
            self.init_cfg = [
                dict(type='Normal', std=0.01, override=dict(name='fc_cls')),
                dict(type='Normal', std=0.001, override=dict(name='fc_reg')),
                dict(type='Xavier', distribution='uniform', override=[dict(name='shared_fcs')])]
            if self.fc_dosl is not None:
                # Initialize the auxiliary layer after every detection layer
                # so fixed-seed fc_reg/shared-FC initialization is preserved.
                self.init_cfg.append(
                    dict(type='Normal', std=0.01,
                         override=dict(name='fc_dosl')))
            if self.fc_fine is not None:
                self.init_cfg.append(dict(type='Normal', std=0.01,
                                          override=dict(name='fc_fine')))
                self.init_cfg.append(dict(type='Normal', std=0.01,
                                          override=dict(name='fc_fine_cls')))
            if self.fc_visual_adv_cls is not None:
                self.init_cfg.append(dict(type='Normal', std=0.01,
                                          override=dict(name='fc_visual_adv_cls')))
            if self.fc_style is not None:
                self.init_cfg.append(
                    dict(type='Normal', std=0.01,
                         override=dict(name='fc_style')))
            if self.fc_vehicle_quality is not None:
                self.init_cfg.append(
                    dict(type='Normal', std=0.01,
                         override=dict(name='fc_vehicle_quality')))

        # Cumulative ID prototypes are updated from labelled training RoIs and
        # used only for inference-time uncertainty.  No class is hidden and no
        # OOD labels are assumed.
        n_domains = max(len(self.dosl_domain_prompts), 1)
        self.register_buffer('id_proto_sum', torch.zeros(n_domains, cls_channels))
        self.register_buffer('id_proto_count', torch.zeros(n_domains))
        # Used only by the cumulative visual-common IntraOrth conditioner.  A
        # plain running mean has no momentum/temperature hyperparameter.
        self.register_buffer('intraorth_visual_proto_sum', torch.zeros(cls_channels))
        self.register_buffer('intraorth_visual_proto_count', torch.zeros(()))
        self.register_buffer('intraorth_group_proto_sum', torch.zeros(n_domains, cls_channels))
        self.register_buffer('intraorth_group_proto_count', torch.zeros(n_domains))
        # Historical fine-class means used only by the opt-in baseline
        # near-pair extension.  One detached vote is added per class per
        # batch, so dense classes cannot dominate the running prototype.
        self.register_buffer('intraorth_nearpair_proto_sum', torch.zeros(
            n_domains, cls_channels),
            persistent=self.dosl_intraorth_use_class_prototypes)
        self.register_buffer('intraorth_nearpair_proto_count', torch.zeros(
            n_domains), persistent=self.dosl_intraorth_use_class_prototypes)
        # Cross-batch support for the balanced frozen-axis IntraOrth experiment.
        # These detached FIFO features are intentionally non-persistent: they
        # are not model weights, must not be averaged by Polyak, and need not
        # survive a training checkpoint.
        balance_capacity = (self.dosl_intraorth_balance_queue_size
                            if self.dosl_intraorth_mode ==
                            'instance_topquality_frozenvisualaxis_balancedqueue_margin'
                            else 0)
        self.register_buffer(
            'intraorth_balance_queue',
            torch.zeros(n_domains, balance_capacity, cls_channels),
            persistent=False)
        self.register_buffer(
            'intraorth_balance_queue_count', torch.zeros(n_domains, dtype=torch.long),
            persistent=False)
        self.register_buffer(
            'intraorth_balance_queue_cursor', torch.zeros(n_domains, dtype=torch.long),
            persistent=False)
        self.register_buffer(
            'intraorth_balance_support_cursor', torch.zeros(n_domains, dtype=torch.long),
            persistent=False)
        self.register_buffer(
            'intraorth_balance_global_support_cursor', torch.zeros((), dtype=torch.long),
            persistent=False)
        # One-vote visual group centres used by ``bias_subspace_safe``.  The
        # centres are detached running statistics: they define the empirical
        # between-group bias subspace, but are never trainable parameters and
        # never replace the detector feature at inference.
        self.register_buffer('bias_group_proto_sum', torch.zeros(
            n_domains, cls_channels))
        self.register_buffer('bias_group_proto_count', torch.zeros(n_domains))
        # Fixed bias basis for the endpoint-conflict IntraOrth variant.  The basis
        # is accumulated with one vote per observed group until every
        # configured group has support, projected out of the frozen
        # vehicle/background task plane, and then frozen for the rest of the
        # run.  The buffers make the freeze state checkpoint-persistent.
        self.register_buffer('fixed_bias_basis', torch.zeros(
            cls_channels, max(1, n_domains - 1)))
        self.register_buffer('fixed_bias_basis_rank', torch.zeros(
            (), dtype=torch.long))
        self.register_buffer('fixed_bias_basis_ready', torch.zeros(
            (), dtype=torch.bool))
        # Purely visual, cumulative fine-class prototypes used by the
        # three-branch DoSL variant.  They are detached running statistics,
        # so the residual direction cannot be satisfied by collapsing the
        # fine branch itself.
        self.register_buffer('visual_fine_proto_sum', torch.zeros(
            self.visual_three_branch_num_domains, cls_channels))
        self.register_buffer('visual_fine_proto_count', torch.zeros(
            self.visual_three_branch_num_domains))
        # A class-balanced history of the *main detector* group centres.
        # In ``main_group_loo`` mode this is the only vehicle-common
        # reference: no second vehicle projection is trained or used.
        self.register_buffer('visual_main_proto_sum', torch.zeros(
            self.visual_three_branch_num_domains, cls_channels))
        self.register_buffer('visual_main_proto_count', torch.zeros(
            self.visual_three_branch_num_domains))
        # Conditional class centres indexed by FPN-scale bin and aspect bin.
        # They are detached cumulative one-vote statistics, so dense images
        # cannot dominate the target used by CON/IntraOrth.
        self.register_buffer('visual_cond_proto_sum', torch.zeros(
            self.visual_three_branch_num_domains,
            self.visual_condition_count, cls_channels))
        self.register_buffer('visual_cond_proto_count', torch.zeros(
            self.visual_three_branch_num_domains,
            self.visual_condition_count))
        # Matching conditional prototypes for the auxiliary fine branch.
        # They are deliberately stored separately from ``visual_cond_proto``:
        # main and fine projections need not share a coordinate system, while
        # their *sample-wise/group-wise dependence* is still well defined.
        # A current centre always replaces its historical counterpart when a
        # conditional loss is formed, so every group gets exactly one vote.
        self.register_buffer('visual_cond_fine_proto_sum', torch.zeros(
            self.visual_three_branch_num_domains,
            self.visual_condition_count, cls_channels))
        self.register_buffer('visual_cond_fine_proto_count', torch.zeros(
            self.visual_three_branch_num_domains,
            self.visual_condition_count))
        # One-vote empirical means.  They contain no trainable parameters and
        # are used only while training to make a group-conditioned angle
        # residual estimable despite one image per group per batch.
        nuisance_count = max(1, len(self.visual_nuisance_domain_values))
        self.register_buffer('visual_angle_group_proto_sum', torch.zeros(
            self.visual_three_branch_num_domains, cls_channels))
        self.register_buffer('visual_angle_group_proto_count', torch.zeros(
            self.visual_three_branch_num_domains))
        self.register_buffer('visual_angle_cell_proto_sum', torch.zeros(
            self.visual_three_branch_num_domains, nuisance_count, cls_channels))
        self.register_buffer('visual_angle_cell_proto_count', torch.zeros(
            self.visual_three_branch_num_domains, nuisance_count))
        self.register_buffer('visual_intraorth_delta_ref_weight', torch.zeros_like(
            self.fc_cls.weight))
        if self.fc_cls.bias is not None:
            self.register_buffer('visual_intraorth_delta_ref_bias', torch.zeros_like(
                self.fc_cls.bias))
        else:
            self.visual_intraorth_delta_ref_bias = None
        self._visual_intraorth_delta_ref_ready = False
        # Unlike the legacy delta-IntraOrth snapshot, this flag is a buffer.  It is
        # therefore retained in a checkpoint and inference uses the actual
        # pre-finetuning semantic-head anchor rather than silently recapturing
        # the trained classifier on its first test forward.
        self.register_buffer('visual_delta_hard_intraorth_ref_ready',
                             torch.zeros((), dtype=torch.bool))
        # Cumulative matched-residual projection statistics used by the
        # residual-consensus IntraOrth variant.  Unlike absolute IntraOrth, this state
        # lets a class retain a residual component that is common to the
        # observed vehicle groups; only the between-group offset is trained
        # away.  The buffers are detached running statistics, not trainable
        # parameters and introduce no additional loss coefficient.
        self.register_buffer('intraorth_residual_proj_sum', torch.zeros(n_domains))
        self.register_buffer('intraorth_residual_proj_count', torch.zeros(n_domains))
        # Frozen, data-derived scale for the group-support IntraOrth.  Using the
        # current batch RMS would make the denominator collapse as margins
        # equalise, silently increasing the effective IntraOrth weight over time.
        self.register_buffer('intraorth_support_margin_scale', torch.ones(()))
        self.register_buffer('intraorth_support_margin_scale_ready',
                             torch.zeros((), dtype=torch.bool))
        self.register_buffer('intraorth_support_margin_scale_updates',
                             torch.zeros((), dtype=torch.long))
        # EMA prototype of sampled negative RoIs for the data-derived
        # foreground/background direction used by the visual-negative IntraOrth
        # ablation.  This state is detached and is updated only in training.
        self.register_buffer('visual_negative_proto',
                             torch.zeros(cls_channels))
        self.register_buffer('visual_negative_proto_count', torch.zeros(()))
        # Frozen visual vehicle/background axis.  The small interface is a
        # path to a tensor payload; the statistics implementation lives in
        # the offline builder, while the IntraOrth branch below only consumes the
        # resulting direction.
        self.register_buffer('frozen_visual_task_axis',
                             torch.zeros(cls_channels))
        self.register_buffer('frozen_visual_pos_proto',
                             torch.zeros(cls_channels))
        self.register_buffer('frozen_visual_neg_proto',
                             torch.zeros(cls_channels))
        self.register_buffer('frozen_visual_axis_ready',
                             torch.zeros((), dtype=torch.bool))
        # Persistent cursor for deterministic query-group round robin.  The
        # selected group itself is cached per forward below so query-loss
        # construction cannot accidentally advance this cursor a second time.
        self.register_buffer('pareto_query_cursor',
                             torch.zeros((), dtype=torch.long))
        self._pareto_query_group = None
        if self.dosl_visual_axis_path:
            payload = torch.load(self.dosl_visual_axis_path, map_location='cpu')
            axis = payload.get('axis', payload.get('visual_axis', None))
            if axis is None:
                raise KeyError('visual axis payload must contain "axis"')
            axis = axis.float().view(-1)
            if axis.numel() != cls_channels:
                raise ValueError(
                    f'visual axis dim {axis.numel()} != cls_channels '
                    f'{cls_channels}')
            with torch.no_grad():
                self.frozen_visual_task_axis.copy_(
                    F.normalize(axis, dim=0, eps=1e-6))
                pos_proto = payload.get('pos_proto', None)
                if pos_proto is not None:
                    self.frozen_visual_pos_proto.copy_(
                        F.normalize(pos_proto.float().view(-1), dim=0,
                                    eps=1e-6))
                neg_proto = payload.get('neg_proto', None)
                if neg_proto is not None:
                    self.frozen_visual_neg_proto.copy_(
                        F.normalize(neg_proto.float().view(-1), dim=0,
                                    eps=1e-6))
                self.frozen_visual_axis_ready.fill_(True)
        if (self.dosl_intraorth_mode in (
                'instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin',
                'instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin_reliable',
                'instance_topquality_frozenvisualaxis_margin',
                'instance_topquality_frozenvisualaxis_balancedqueue_margin',
                'instance_topquality_frozenvisualaxis_proto_margin',
                'instance_topquality_frozenvisualaxis_proto_global_margin',
                'instance_topquality_frozenvisualaxis_ot_margin',
                'instance_topquality_frozenvisualaxis_ot_invvar_margin',
                'instance_topquality_frozenvisualaxis_onesided_margin',
                'instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin_plus_counterfactual',
                self._LOSO_QUERYPCGRAD_MODE,
                self._LOSO_QUERY_ACCEPT_MODE,
                self._GROUPWISE_CONE_MODE)
                and not bool(self.frozen_visual_axis_ready.item())):
            raise ValueError('dosl_visual_axis_path is required for '
                             'frozen visual axis IntraOrth')
        # Cumulative, class-balanced object-style prototypes provide a valid
        # leave-one-class-out target even when a small detector batch contains
        # only one fine vehicle group.  They are detached state, never an
        # inference input and introduce no momentum/temperature setting.
        self.register_buffer(
            'object_style_proto_sum', torch.zeros(n_domains, self.in_channels * 2))
        self.register_buffer('object_style_proto_count', torch.zeros(n_domains))
        self.register_buffer(
            'data_common_proto_sum',
            torch.zeros(self.data_common_num_groups, cls_channels))
        self.register_buffer(
            'data_common_proto_count',
            torch.zeros(self.data_common_num_groups))

    def _sync_dosl_after_checkpoint(self, module, incompatible_keys):
        """Initialize fc_dosl from fc_cls when loading an old checkpoint."""
        if self.fc_dosl is None:
            return
        missing = getattr(incompatible_keys, 'missing_keys', incompatible_keys)
        if (any(str(k).endswith('fc_dosl.weight') for k in missing) or
                any(str(k).endswith('fc_dosl.bias') for k in missing)):
            with torch.no_grad():
                self.fc_dosl.weight.copy_(self.fc_cls.weight)
                if self.fc_dosl.bias is not None and self.fc_cls.bias is not None:
                    self.fc_dosl.bias.copy_(self.fc_cls.bias)

    def _id_prototype_uncertainty(self, individual, common, anchors):
        """Estimate deviation from the known subtype manifold.

        This is an ID-density score, not a claimed calibrated OOD probability:
        nearest visual-prototype similarity is combined with subtype entropy
        and generic vehicle evidence.  It does not remove any text prompt.
        """
        n = individual.size(0)
        if (not self.use_adaptive_vehicle or n == 0 or anchors is None):
            return individual.new_zeros(n)
        fi = F.normalize(individual, dim=-1, eps=1e-6)
        fc = F.normalize(common, dim=-1, eps=1e-6)
        domain = F.normalize(anchors['domain'].to(fi.device), dim=-1, eps=1e-6)
        generic = F.normalize(anchors['generic'].to(fi.device), dim=0, eps=1e-6)
        logits = fi @ domain.t()
        probs = F.softmax(logits / max(self.ood_temperature, 1e-6), dim=-1)
        entropy = -(probs * probs.clamp_min(1e-8).log()).sum(-1)
        entropy = entropy / float(np.log(max(domain.size(0), 2)))
        top2 = logits.topk(k=min(2, logits.size(-1)), dim=-1).values
        margin = top2[:, 0] - (top2[:, 1] if top2.size(1) > 1 else top2[:, 0])
        # Prototypes are absent only during the first few iterations; in that
        # case uncertainty is conservatively based on semantic evidence.
        valid = self.id_proto_count > 0
        if bool(valid.any()):
            proto = F.normalize(self.id_proto_sum / self.id_proto_count.clamp_min(1e-6).unsqueeze(-1), dim=-1, eps=1e-6)
            proto_sim = (fi @ proto.t()).max(dim=-1).values
        else:
            proto_sim = logits.max(dim=-1).values
        s_vehicle = fc @ generic
        sharp = self.adaptive_gate_sharpness
        u_proto = torch.sigmoid(sharp * (self.adaptive_proto_sim_thr - proto_sim))
        u_entropy = torch.sigmoid(sharp * (entropy - self.ood_entropy_thr))
        u_margin = torch.sigmoid(sharp * (0.05 - margin))
        vehicle = torch.sigmoid(sharp * (s_vehicle - self.adaptive_vehicle_sim_thr))
        return (u_proto * (0.5 * u_entropy + 0.5 * u_margin) * vehicle).detach()

    def _data_common_group_ids(self, domains):
        """Map source fine labels to the configured visual groups."""
        domains = domains.to(dtype=torch.long)
        if self.dosl_domain_group_map:
            group_map = torch.as_tensor(
                self.dosl_domain_group_map,
                device=domains.device, dtype=torch.long)
            valid = (domains >= 0) & (domains < group_map.numel())
            mapped = domains.new_full(domains.shape, -1)
            mapped[valid] = group_map[domains[valid]]
            return mapped
        return domains.clamp(
            min=0, max=self.data_common_num_groups - 1)

    @torch.no_grad()
    def _update_data_common_prototypes(self, embedding_list, labels,
                                        pos_assigned_gt_inds_list,
                                        gt_domains):
        """Accumulate one detached visual centroid vote per group."""
        if (not self.use_data_common_projection or
                embedding_list is None or gt_domains is None):
            return
        current_sum = {}
        current_count = {}
        for image_id, embeddings in enumerate(embedding_list):
            if (embeddings is None or embeddings.numel() == 0 or
                    image_id >= len(gt_domains) or
                    image_id >= len(pos_assigned_gt_inds_list)):
                continue
            assigned = torch.as_tensor(
                pos_assigned_gt_inds_list[image_id],
                device=embeddings.device, dtype=torch.long).view(-1)
            source_domains = torch.as_tensor(
                gt_domains[image_id],
                device=embeddings.device, dtype=torch.long).view(-1)
            n = min(int(assigned.numel()), int(embeddings.size(0)))
            if source_domains.numel() == 0 or n <= 0:
                continue
            assigned = assigned[:n].clamp(0, source_domains.numel() - 1)
            groups = self._data_common_group_ids(source_domains[assigned])
            features = F.normalize(
                embeddings[:n].detach().float(), dim=-1, eps=1e-6)
            for group_id in groups.unique(sorted=True).tolist():
                group_id = int(group_id)
                if group_id < 0 or group_id >= self.data_common_num_groups:
                    continue
                mask = groups == group_id
                if not mask.any():
                    continue
                centroid = F.normalize(
                    features[mask].mean(dim=0), dim=0, eps=1e-6)
                current_sum[group_id] = (
                    current_sum.get(group_id, torch.zeros_like(centroid)) +
                    centroid)
                current_count[group_id] = current_count.get(group_id, 0) + 1
        for group_id, value in current_sum.items():
            centroid = value / float(max(current_count[group_id], 1))
            self.data_common_proto_sum[group_id] += centroid.to(
                self.data_common_proto_sum.device,
                dtype=self.data_common_proto_sum.dtype)
            self.data_common_proto_count[group_id] += float(
                current_count[group_id])

    @torch.no_grad()
    def _data_common_basis(self, device, dtype):
        """Build the data-derived between-group visual subspace."""
        valid = self.data_common_proto_count > 0
        if int(valid.sum().item()) < 2:
            return None
        prototypes = (
            self.data_common_proto_sum[valid].to(device=device, dtype=dtype) /
            self.data_common_proto_count[valid].to(
                device=device, dtype=dtype).unsqueeze(-1).clamp_min(1.0))
        prototypes = F.normalize(prototypes, dim=-1, eps=1e-6)
        vehicle_axis = F.normalize(prototypes.mean(dim=0), dim=0, eps=1e-6)
        deltas = prototypes - (
            prototypes * vehicle_axis.unsqueeze(0)).sum(
                dim=-1, keepdim=True) * vehicle_axis
        if float(deltas.norm().item()) <= 1e-6:
            return None
        _, singular, right = torch.linalg.svd(
            deltas, full_matrices=False)
        rank = min(int(prototypes.size(0) - 1), int(right.size(0)))
        if rank <= 0 or float(singular[:rank].max().item()) <= 1e-6:
            return None
        return right[:rank].t().contiguous()

    def _data_common_embedding(self, embedding):
        """Remove empirical between-group directions from an embedding."""
        basis = self._data_common_basis(embedding.device, embedding.dtype)
        if basis is None:
            return None
        specific = (embedding @ basis) @ basis.t()
        if self.data_common_projection_adaptive:
            valid = self.data_common_proto_count > 0
            prototypes = (
                self.data_common_proto_sum[valid].to(
                    device=embedding.device, dtype=embedding.dtype) /
                self.data_common_proto_count[valid].to(
                    device=embedding.device, dtype=embedding.dtype
                ).unsqueeze(-1).clamp_min(1.0))
            prototypes = F.normalize(prototypes, dim=-1, eps=1e-6)
            support = (F.normalize(embedding, dim=-1, eps=1e-6) @
                       prototypes.t()).max(dim=-1).values
            # Support is cosine similarity to the closest known visual
            # prototype.  The affine map [−1, 1]→[1, 0] gives a parameter-free
            # shrinkage: known-looking objects retain their subtype detail,
            # while unsupported objects receive the full common projection.
            strength = ((1.0 - support) * 0.5).clamp(0.0, 1.0)
            specific = strength.unsqueeze(-1) * specific
        projected = embedding - specific
        return F.normalize(projected, dim=-1, eps=1e-6)

    def _bias_subspace_from_features(self, features, domains, instances=None,
                                      quality=None):
        """Estimate a detached between-group bias subspace.

        ``features`` are semantic RoI embeddings in the detector's native
        coordinate system.  We first keep one RoI per GT instance (highest
        IoU when ``quality`` is available), then one normalized centroid per
        observed group.  Missing groups fall back to the cumulative centroid
        memory, while an observed group always uses its current centroid.
        The centred centroid matrix has intrinsic rank ``G-1``; its right
        singular vectors are the only directions that IntraOrth is allowed to
        modify.  Every tensor returned here is detached, so the basis cannot
        rotate in response to the auxiliary loss itself.
        """
        if (features is None or domains is None or features.numel() == 0 or
                domains.numel() != features.size(0)):
            return None, None, None
        features = F.normalize(features.float(), dim=-1, eps=1e-6)
        domains = domains.to(device=features.device, dtype=torch.long)

        # Object-level support removes proposal multiplicity.  If IoU is not
        # available (e.g. a synthetic unit test), retain the first proposal
        # for each instance as a deterministic fallback.
        if instances is not None and instances.numel() == features.size(0):
            instances = instances.to(device=features.device, dtype=torch.long)
            selected = []
            for instance_id in instances.unique(sorted=True).tolist():
                idx = torch.nonzero(instances == int(instance_id),
                                    as_tuple=False).squeeze(-1)
                if idx.numel() == 0:
                    continue
                if quality is not None and quality.numel() == features.size(0):
                    selected.append(idx[quality[idx].argmax()])
                else:
                    selected.append(idx[0])
            selected = (torch.stack(selected) if selected else
                        torch.empty(0, dtype=torch.long,
                                    device=features.device))
        else:
            selected = torch.arange(features.size(0), device=features.device)
        if selected.numel() == 0:
            return None, None, None

        selected_domains = domains[selected]
        current = {}
        for group_id in selected_domains.unique(sorted=True).tolist():
            mask = selected_domains == int(group_id)
            if mask.any():
                current[int(group_id)] = F.normalize(
                    features[selected][mask].mean(dim=0), dim=0,
                    eps=1e-6).detach()

        # Current observations have precedence over history.  This is
        # important when a batch contains a dense group: it must contribute
        # exactly one vote rather than being mixed with a stale centroid.
        centres = dict(current)
        max_groups = int(self.bias_group_proto_count.numel())
        for group_id in range(max_groups):
            if group_id in centres:
                continue
            if self.bias_group_proto_count[group_id] > 0:
                centres[group_id] = F.normalize(
                    (self.bias_group_proto_sum[group_id] /
                     self.bias_group_proto_count[group_id].clamp_min(1.0)).to(
                         device=features.device, dtype=features.dtype),
                    dim=0, eps=1e-6).detach()
        if len(centres) < 2:
            return selected, selected_domains, None

        centre_ids = sorted(centres)
        matrix = torch.stack([centres[group_id] for group_id in centre_ids])
        centred = matrix - matrix.mean(dim=0, keepdim=True)
        if float(centred.norm().item()) <= 1e-6:
            return selected, selected_domains, None
        _, singular, right = torch.linalg.svd(centred, full_matrices=False)
        intrinsic_rank = min(len(centre_ids) - 1, int(right.size(0)))
        if self.dosl_bias_subspace_rank > 0:
            intrinsic_rank = min(intrinsic_rank,
                                 self.dosl_bias_subspace_rank)
        if (intrinsic_rank <= 0 or
                float(singular[:intrinsic_rank].max().item()) <= 1e-6):
            return selected, selected_domains, None
        basis = right[:intrinsic_rank].t().contiguous().detach()
        return selected, selected_domains, basis

    @torch.no_grad()
    def _update_fixed_bias_basis(self, object_features, object_domains,
                                 task_basis, expected_groups):
        """Accumulate and freeze the visual bias basis exactly once.

        ``object_features`` already contains one highest-IoU RoI per GT.  A
        batch contributes at most one normalized group centroid vote.  The
        basis is not created from an early partial batch: we wait until all
        configured groups have at least one vote, then compute the centred
        between-group SVD after removing the vehicle/background task plane.
        Subsequent batches only read the frozen buffer and cannot change its
        directions.
        """
        if bool(self.fixed_bias_basis_ready.item()):
            return True
        if (object_features is None or object_domains is None or
                object_features.numel() == 0):
            return False
        features = F.normalize(object_features.detach().float(), dim=-1,
                               eps=1e-6)
        domains = object_domains.detach().to(dtype=torch.long,
                                              device=features.device)
        max_groups = min(int(expected_groups),
                         int(self.bias_group_proto_count.numel()))
        for group_id in domains.unique(sorted=True).tolist():
            group_id = int(group_id)
            if group_id < 0 or group_id >= max_groups:
                continue
            mask = domains == group_id
            if mask.any():
                centre = F.normalize(features[mask].mean(dim=0), dim=0,
                                     eps=1e-6)
                self.bias_group_proto_sum[group_id].add_(centre.to(
                    self.bias_group_proto_sum))
                self.bias_group_proto_count[group_id].add_(1.0)

        counts = self.bias_group_proto_count[:max_groups]
        if max_groups < 2 or not bool((counts > 0).all().item()):
            return False
        centres = self.bias_group_proto_sum[:max_groups] / counts.clamp_min(
            1.0).unsqueeze(-1)
        centres = F.normalize(centres.float(), dim=-1, eps=1e-6)
        centred = centres - centres.mean(dim=0, keepdim=True)
        if float(centred.norm().item()) <= 1e-6:
            return False
        task_basis = task_basis.detach().float()
        if task_basis.numel() > 0:
            centred = centred - (centred @ task_basis) @ task_basis.t()
        if float(centred.norm().item()) <= 1e-6:
            return False
        _, singular, right = torch.linalg.svd(centred, full_matrices=False)
        rank = min(max_groups - 1, int(right.size(0)),
                   int(self.fixed_bias_basis.size(1)))
        if rank <= 0 or float(singular[:rank].max().item()) <= 1e-6:
            return False
        basis = right[:rank].t().contiguous()
        # Numerical QR re-orthogonalisation keeps the stored basis stable in
        # fp32 and makes the endpoint losses a true multi-axis projection.
        basis = torch.linalg.qr(basis, mode='reduced').Q[:, :rank]
        self.fixed_bias_basis.zero_()
        self.fixed_bias_basis[:, :rank].copy_(basis.to(
            self.fixed_bias_basis))
        self.fixed_bias_basis_rank.fill_(rank)
        self.fixed_bias_basis_ready.fill_(True)
        return True

    def _add_fc_branch(self, num_branch_fcs, in_channels, out_channels):
        branch_fcs = nn.ModuleList()
        if num_branch_fcs > 0:
            for i in range(num_branch_fcs):
                in_channels = (
                    in_channels if i == 0 else out_channels)
                branch_fcs.append(
                    nn.Linear(in_channels, out_channels))
        return branch_fcs

    def init_weights(self):
        super().init_weights()
        # Copy after BaseModule initialization, otherwise fc_cls would be
        # reinitialized after the constructor-time copy.
        if hasattr(self, 'fc_vehicle'):
            with torch.no_grad():
                self.fc_vehicle.weight.copy_(self.fc_cls.weight)
                if self.fc_cls.bias is not None:
                    self.fc_vehicle.bias.copy_(self.fc_cls.bias)
        # Start the DoSL/common branch from the detector representation.  The
        # auxiliary losses can then remove fine-class detail gradually instead
        # of beginning from an unrelated random 512-D direction.
        if self.fc_dosl is not None:
            with torch.no_grad():
                self.fc_dosl.weight.copy_(self.fc_cls.weight)
                if self.fc_cls.bias is not None:
                    self.fc_dosl.bias.copy_(self.fc_cls.bias)
        if self.fc_fine is not None:
            with torch.no_grad():
                self.fc_fine.weight.copy_(self.fc_cls.weight)
                if self.fc_cls.bias is not None:
                    self.fc_fine.bias.copy_(self.fc_cls.bias)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata,
                              strict, missing_keys, unexpected_keys,
                              error_msgs):
        """Load legacy SLIP-RS checkpoints and seed the new DoSL branch.

        The original checkpoint has ``fc_cls`` but no ``fc_dosl``.  The
        constructor-time copy happens before checkpoint loading, so without
        this hook the independent branch would remain randomly initialized.
        When the new branch is absent from the checkpoint, copy the loaded
        detector classifier weights into it after the normal load.
        """
        migrate_objective_keys(state_dict, prefix)
        dosl_weight_key = prefix + 'fc_dosl.weight'
        dosl_bias_key = prefix + 'fc_dosl.bias'
        vehicle_weight_key = prefix + 'fc_vehicle.weight'
        fine_weight_key = prefix + 'fc_fine.weight'
        has_dosl_checkpoint = dosl_weight_key in state_dict
        has_vehicle_checkpoint = vehicle_weight_key in state_dict
        has_fine_checkpoint = fine_weight_key in state_dict
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys,
            unexpected_keys, error_msgs)
        if self.fc_dosl is not None and not has_dosl_checkpoint:
            with torch.no_grad():
                self.fc_dosl.weight.copy_(self.fc_cls.weight)
                if self.fc_cls.bias is not None and self.fc_dosl.bias is not None:
                    self.fc_dosl.bias.copy_(self.fc_cls.bias)
        # The pretrained SLIP-RS checkpoint contains only fc_cls.  The visual
        # branches must begin in exactly that loaded coordinate system, not
        # in their construction-time pre-load copy.
        if not has_vehicle_checkpoint:
            with torch.no_grad():
                self.fc_vehicle.weight.copy_(self.fc_cls.weight)
                if self.fc_vehicle.bias is not None and self.fc_cls.bias is not None:
                    self.fc_vehicle.bias.copy_(self.fc_cls.bias)
        if self.fc_fine is not None and not has_fine_checkpoint:
            with torch.no_grad():
                self.fc_fine.weight.copy_(self.fc_cls.weight)
                if self.fc_fine.bias is not None and self.fc_cls.bias is not None:
                    self.fc_fine.bias.copy_(self.fc_cls.bias)

    def _selective_ood_debias(self, visual_embedding, dosl_text_anchors):
        """Suppress subtype residuals only for likely unseen vehicles.

        A high subtype entropy alone also occurs for small or blurred objects.
        The gate therefore requires: (1) uncertain fine subtype, (2) no strong
        known-subtype match, and (3) positive generic ``vehicle`` evidence.
        The gate is detached so the detector cannot minimize the penalty by
        manipulating its uncertainty estimate instead of learning detection.
        """
        if (not self.use_selective_ood_debias or
                dosl_text_anchors is None or
                visual_embedding.numel() == 0):
            return visual_embedding, visual_embedding.new_zeros(
                (visual_embedding.size(0), ))

        f = F.normalize(visual_embedding, dim=-1, eps=1e-6)
        generic = F.normalize(dosl_text_anchors['generic'].to(f.device),
                              dim=0, eps=1e-6)
        domain = F.normalize(dosl_text_anchors['domain'].to(f.device),
                             dim=-1, eps=1e-6)
        residual = F.normalize(
            dosl_text_anchors['domain_residual'].to(f.device),
            dim=-1, eps=1e-6)

        subtype_sim = f @ domain.t()
        subtype_prob = F.softmax(subtype_sim / max(self.ood_temperature, 1e-6),
                                 dim=-1)
        entropy = -(subtype_prob * subtype_prob.clamp_min(1e-8).log()).sum(-1)
        entropy = entropy / float(np.log(max(domain.size(0), 2)))
        max_subtype_sim = subtype_sim.max(dim=-1).values
        generic_sim = f @ generic
        sharpness = self.ood_gate_sharpness
        p_uncertain = torch.sigmoid(sharpness *
                                    (entropy - self.ood_entropy_thr))
        p_unseen = torch.sigmoid(sharpness *
                                 (self.ood_subtype_max_thr - max_subtype_sim))
        p_vehicle = torch.sigmoid(sharpness *
                                  (generic_sim - self.ood_vehicle_min_thr))
        ood_prob = p_uncertain * p_unseen * p_vehicle

        # QR makes the projection invariant to correlations among the five
        # text residuals, unlike summing five individual penalties.
        basis = torch.linalg.qr(residual.t(), mode='reduced').Q.t()
        subtype_component = (f @ basis.t()) @ basis
        debiased = F.normalize(
            f - self.ood_debias_strength * ood_prob.detach().unsqueeze(-1)
            * subtype_component,
            dim=-1, eps=1e-6)
        return debiased, ood_prob

    @torch.no_grad()
    def update_object_style_batch_stats(self, roi_feats, roi_domain_labels):
        """Accumulate channel statistics from positive object RoIs only.

        ``roi_domain_labels`` is -1 for sampled background RoIs and contains
        the fine-grained GT id for matched positives.  We aggregate each
        positive RoI's channel mean and second moment, so the resulting
        reference describes vehicle objects rather than the image or proposal
        mixture.  A cumulative average avoids introducing a tunable EMA
        momentum and is stable across batch composition.
        """
        if (not self.use_object_style_batch_stats or roi_feats is None or
                roi_domain_labels is None or roi_feats.numel() == 0):
            return
        labels = torch.as_tensor(roi_domain_labels, device=roi_feats.device,
                                 dtype=torch.long).view(-1)
        valid = labels >= 0
        if not valid.any():
            return
        positive = roi_feats[valid].float()
        roi_mean = positive.mean(dim=(2, 3))
        roi_second = positive.square().mean(dim=(2, 3))
        n = float(roi_mean.size(0))
        self.object_style_stat_sum.add_(roi_mean.sum(dim=0).to(
            self.object_style_stat_sum.dtype))
        self.object_style_stat_sq_sum.add_(roi_second.sum(dim=0).to(
            self.object_style_stat_sq_sum.dtype))
        self.object_style_stat_count.add_(n)

    def _object_style_batch_reference(self, roi_feats):
        """Return the accumulated positive-object mean/std, if available."""
        if (not self.use_object_style_batch_stats or
                self.object_style_stat_count.item() <= 0):
            return None, None
        count = self.object_style_stat_count.clamp_min(1.0)
        mean = self.object_style_stat_sum / count
        second = self.object_style_stat_sq_sum / count
        var = (second - mean.square()).clamp_min(1e-6)
        shape = (1, self.in_channels, 1, 1)
        return (mean.view(*shape).to(dtype=roi_feats.dtype,
                                     device=roi_feats.device),
                var.sqrt().view(*shape).to(dtype=roi_feats.dtype,
                                            device=roi_feats.device))

    def _object_style_normalize(self, roi_feats, apply=None):
        """Apply a label-free, object-level residual style normalizer.

        ``roi_feats`` contains one aligned candidate object per row.  Its
        statistics are therefore object statistics rather than scene
        statistics.  The transform is used for every proposal in both train
        and test; the returned style vector is used *only* by the training
        objective to form cross-fine-class commonality targets.
        """
        if roi_feats.dim() != 4:
            raise ValueError('object style normalisation expects R x C x H x W RoI features')
        # Batch-reference mode uses only accumulated positive-object
        # statistics.  Before the first positive batch, preserve an exact
        # identity so initialization cannot perturb the pretrained detector.
        batch_reference = self._object_style_batch_reference(roi_feats)
        batch_reference_missing = (self.use_object_style_batch_stats and
                                   batch_reference[0] is None)
        if batch_reference[0] is not None:
            mean, std = batch_reference
        elif self.object_style_foreground_weighted:
            # Proposal features are not guaranteed to be pure foreground.
            # Use detached feature energy as a label-free soft foreground
            # weight; softmax has no temperature or tuned threshold.
            energy = roi_feats.detach().pow(2).mean(dim=1, keepdim=True).sqrt()
            weights = torch.softmax(energy.flatten(2), dim=-1).view_as(energy)
            mean = (roi_feats * weights).sum(dim=(2, 3), keepdim=True)
            std = ((roi_feats - mean).pow(2) * weights).sum(
                dim=(2, 3), keepdim=True).add(1e-6).sqrt()
        else:
            mean = roi_feats.mean(dim=(2, 3), keepdim=True)
            std = roi_feats.var(dim=(2, 3), unbiased=False,
                                keepdim=True).add(1e-6).sqrt()
        roi_feats_for_style = roi_feats
        if (self.training and self.object_style_perturb and
                batch_reference[0] is None and
                torch.rand((), device=roi_feats.device) < 0.5):
            # DoSL's fixed mean-only style diversification, now applied per
            # aligned RoI.  The deterministic affine remains active at test.
            roi_feats_for_style = roi_feats + torch.randn_like(mean) * (
                0.15 * std.detach())
            mean = roi_feats_for_style.mean(dim=(2, 3), keepdim=True)
            std = roi_feats_for_style.var(dim=(2, 3), unbiased=False,
                                          keepdim=True).add(1e-6).sqrt()
        # log(std) balances location and scale in one style descriptor.
        style_vector = torch.cat((mean.flatten(1), std.flatten(1).log()), dim=-1)
        if apply is None:
            apply = self.use_object_style_norm
        if not apply or batch_reference_missing:
            return roi_feats, style_vector

        if (batch_reference[0] is not None or
                (self.use_object_style_norm and
                 not self.use_object_style_batch_stats and
                 not self.object_style_lowfreq)):
            # Equation (3) of DoSL, applied to object-level statistics.  The
            # local per-RoI mean/std are used in normal target-level mode;
            # the optional reference mode instead uses positive vehicle RoIs.
            # theta and omega start at zero, hence this is exactly identity at
            # initialization and remains a learned style affine thereafter.
            biased_std = (std + self.object_style_theta).clamp_min(1e-6)
            output = biased_std * (roi_feats_for_style - mean) / std + mean + self.object_style_omega
        elif self.object_style_lowfreq:
            # Restrict the learned style affine to low-frequency appearance
            # variation.  High-frequency silhouette/edge tokens remain
            # unchanged, and the local statistics make the zero-init path an
            # exact identity.
            low = F.avg_pool2d(roi_feats, kernel_size=3, stride=1, padding=1)
            low_mean = low.mean(dim=(2, 3), keepdim=True)
            low_std = low.var(dim=(2, 3), unbiased=False,
                              keepdim=True).add(1e-6).sqrt()
            low_styled = ((low_std + self.object_style_theta).clamp_min(1e-6)
                          * (low - low_mean) / low_std + low_mean +
                          self.object_style_omega)
            output = roi_feats + (low_styled - low)
        else:
            normalized = (roi_feats - mean) / std
            normalized = normalized * self.object_style_scale + self.object_style_bias
            # Historical object-style ablations retain the residual delivery.
            output = roi_feats + self.object_style_strength * (normalized - roi_feats)
        return output, style_vector

    def _object_style_token_delta(self, roi_feats):
        """Apply a zero-start low-rank residual independently per ROI token."""
        if self.object_style_token_down is None:
            return roi_feats
        tokens = roi_feats.flatten(2).transpose(1, 2)
        delta = self.object_style_token_up(
            F.gelu(self.object_style_token_down(tokens)))
        # LoRA-style scaling uses the same alpha/r=8/8 convention as the
        # ConvNeXt adapters, so this adds no new scale hyperparameter.
        return (tokens + delta).transpose(1, 2).reshape_as(roi_feats)

    def _object_style_group_ids(self, domain_ids):
        """Map original fine IDs to the same coarse groups used by DoSL."""
        if domain_ids is None:
            return None
        groups = domain_ids.long()
        if self.dosl_domain_group_map:
            group_map = torch.as_tensor(self.dosl_domain_group_map,
                                        device=groups.device, dtype=torch.long)
        elif len(self.dosl_domain_prompts) == 5:
            group_map = torch.tensor([0, 0, 1, 2, 3], device=groups.device,
                                     dtype=torch.long)
        else:
            return groups
        valid = groups >= 0
        mapped = groups.new_full(groups.shape, -1)
        if valid.any():
            clamped = groups[valid].clamp(max=group_map.numel() - 1)
            mapped[valid] = group_map[clamped]
        return mapped

    @force_fp32(apply_to=('style_vectors',))
    def loss_object_style_common(self, style_vectors, roi_domain_labels,
                                 enabled=None):
        """Align only object-style statistics across *other* vehicle groups.

        The target for group g is the detached mean of all available groups
        except g.  This prevents a group from self-reinforcing its subtype
        style, while class-balanced current means and cumulative prototypes
        keep dense car proposals from dominating the vehicle common style.
        The term deliberately reuses the established IntraOrth coefficient: it is a
        second object-level route for removing fine-group-specific evidence,
        not a separately tuned objective.
        """
        if enabled is None:
            # Normalization and the optional statistics commonality loss are
            # separate ablations.  Enabling the former must not implicitly
            # activate a label-dependent loss over sampled background RoIs.
            enabled = self.use_object_style_loss
        if (not enabled or
                style_vectors is None or
                roi_domain_labels is None or style_vectors.numel() == 0):
            ref = (style_vectors.sum() if style_vectors is not None else
                   self.logit_scale.sum())
            return dict(loss_dosl_style_common=ref * 0.0)

        labels = torch.as_tensor(roi_domain_labels, device=style_vectors.device,
                                 dtype=torch.long).view(-1)
        if labels.numel() != style_vectors.size(0):
            raise ValueError('object style labels must align with RoI features')
        groups = self._object_style_group_ids(labels)
        valid = groups >= 0
        if not valid.any():
            return dict(loss_dosl_style_common=style_vectors.sum() * 0.0)

        # The raw descriptor is supervised.  Thus the auxiliary loss teaches
        # the upstream object feature, while the normalizer stays label-free
        # and has identical train/test behaviour.
        styles = F.normalize(style_vectors[valid], dim=-1, eps=1e-6)
        groups = groups[valid]
        current = {}
        for group_id in groups.unique(sorted=True).tolist():
            current[int(group_id)] = F.normalize(
                styles[groups == int(group_id)].mean(dim=0), dim=0, eps=1e-6)

        group_losses = []
        for group_id, source in current.items():
            targets = [value.detach() for other_id, value in current.items()
                       if other_id != group_id]
            for other_id in range(self.object_style_proto_count.numel()):
                if other_id == group_id or self.object_style_proto_count[other_id] <= 0:
                    continue
                targets.append(F.normalize(
                    self.object_style_proto_sum[other_id] /
                    self.object_style_proto_count[other_id].clamp_min(1.0),
                    dim=0, eps=1e-6).detach())
            if targets:
                target = F.normalize(torch.stack(targets).mean(dim=0), dim=0,
                                     eps=1e-6)
                group_losses.append(1.0 - (source * target).sum())

        # Update after targets are formed: the current group never contributes
        # to its own leave-one-group-out reference.
        with torch.no_grad():
            for group_id, source in current.items():
                self.object_style_proto_sum[group_id] += source.detach()
                self.object_style_proto_count[group_id] += 1.0

        if group_losses:
            raw_loss = torch.stack(group_losses).mean()
        else:
            raw_loss = styles.sum() * 0.0
        return dict(
            loss_dosl_style_common=raw_loss * self.dosl_lambda_intraorth * self._dosl_scale(),
            dosl_style_common_raw=raw_loss.detach(),
            style_group_count=torch.tensor(float(len(current)),
                                           device=styles.device),
            style_norm_strength=torch.tensor(self.object_style_strength,
                                             device=styles.device))

    def _dmg_mask_probabilities(self, device, dtype):
        """The same continuous masks for task training and inference.

        A second threshold at 0.5 used to turn every balanced mask into one:
        the shared capacity starts above 0.73. Using the actual probabilities
        also removes the hard-forward/soft-backward surrogate mismatch. This
        is a continuous DMG adaptation, not Bernoulli mask sampling.
        """
        if self.dosl_mask_logits is None:
            return None
        if (self.dosl_intraorth_mode in self._DMG_BALANCED_MODES and
                self.dosl_shared_mask_logits is not None):
            shared = torch.sigmoid(self.dosl_shared_mask_logits).to(
                device=device, dtype=dtype)
            q = torch.softmax(self.dosl_mask_logits.to(device=device,
                                                        dtype=dtype), dim=0)
            return shared.unsqueeze(0) + (1.0 - shared).unsqueeze(0) * q
        return torch.sigmoid(self.dosl_mask_logits).to(device=device, dtype=dtype)

    def _dmg_group_mask(self, roi_domain_labels, device, dtype):
        """Return per-RoI masks; background uses the unknown-group mean."""
        probs = self._dmg_mask_probabilities(device, dtype)
        if probs is None:
            return None
        if self.training and self.dosl_intraorth_mode not in self._DMG_BALANCED_MODES:
            # Preserve the explicit legacy sigmoid-mask training mode only.
            hard = (probs >= 0.5).to(probs.dtype)
            probs = (hard - probs).detach() + probs
        mean_mask = probs.mean(dim=0, keepdim=True)
        if roi_domain_labels is None:
            return mean_mask.expand(1, -1)
        labels = torch.as_tensor(roi_domain_labels, device=device, dtype=torch.long).view(-1)
        if labels.numel() == 0:
            return labels.new_zeros((0, self.fc_out_channels), dtype=dtype)
        groups = labels.new_full(labels.shape, -1)
        group_map = torch.as_tensor(self.dosl_domain_group_map, device=device, dtype=torch.long)
        valid = (labels >= 0) & (labels < group_map.numel())
        if valid.any():
            groups[valid] = group_map[labels[valid]]
        valid_group = (groups >= 0) & (groups < probs.size(0))
        result = mean_mask.expand(labels.numel(), -1).clone()
        if valid_group.any():
            result[valid_group] = probs[groups[valid_group]]
        return result

    def loss_dosl_mask_overlap(self):
        """DMG soft-IoU overlap; unlike old IntraOrth it only updates mask logits."""
        if self.dosl_mask_logits is None or self.dosl_mask_logits.size(0) < 2:
            ref = self.fc_cls.weight.sum()
            return ref * 0.0
        if (self.dosl_intraorth_mode in self._DMG_BALANCED_MODES and
                self.dosl_shared_mask_logits is not None):
            # IntraOrth is applied to the residual specificity allocation, not the
            # intentionally shared invariant mask.  Since q is a per-channel
            # softmax, minimizing pairwise overlap gives each group exclusive
            # task capacity while preserving the common path for unseen types.
            p = torch.softmax(self.dosl_mask_logits, dim=0)
        else:
            p = torch.sigmoid(self.dosl_mask_logits)
        terms = []
        eps = 1e-6
        for i in range(p.size(0)):
            for j in range(i + 1, p.size(0)):
                inter = (p[i] * p[j]).sum()
                union = (p[i] + p[j] - p[i] * p[j]).sum()
                terms.append((inter + eps) / (union + eps))
        return torch.stack(terms).mean()

    def _mask_logits_from_embedding(self, embedding, text_embedding):
        embedding = F.normalize(embedding, dim=1, eps=1e-6)
        text_embedding = F.normalize(text_embedding, dim=1, eps=1e-6)
        return self.logit_scale.exp() * embedding @ text_embedding.t()

    def forward(self, x, cls_text_embedding_list, rois,
                dosl_text_anchors=None, roi_domain_labels=None):
        # shared part
        # The main detector path stays exactly as in the 0.424 baseline
        # unless the legacy ablation explicitly requests an in-place RoI
        # normalizer.  This avoids injecting a style operation into the
        # classifier/regressor at inference.
        raw_roi_feature_map = x
        roi_feature_map, style_vectors = self._object_style_normalize(x)
        x = roi_feature_map
        if self.num_shared_fcs > 0:
            x = x.flatten(1)
            for fc in self.shared_fcs:
                x = self.relu(fc(x))
        # separate branches
        x_cls = x
        x_reg = x

        if x_cls.dim() > 2:
            x_cls = x_cls.flatten(1)

        if x_reg.dim() > 2:
            x_reg = x_reg.flatten(1)

        # MMDetection's checkpoint loader may not expose newly added child
        # keys through the parent post-hook.  Synchronize lazily on the first
        # forward, after the legacy fc_cls weights are guaranteed to be
        # loaded; this is before any optimizer update and is a no-op for
        # checkpoints that already contain fc_dosl.
        if self.fc_dosl is not None and not self._dosl_synced:
            with torch.no_grad():
                self.fc_dosl.weight.copy_(self.fc_cls.weight)
                if self.fc_dosl.bias is not None and self.fc_cls.bias is not None:
                    self.fc_dosl.bias.copy_(self.fc_cls.bias)
            self._dosl_synced = True
        if (self.visual_detached_vehicle_branch and
                self.fc_vehicle is not None and not self._vehicle_synced):
            with torch.no_grad():
                self.fc_vehicle.weight.copy_(self.fc_cls.weight)
                if self.fc_vehicle.bias is not None and self.fc_cls.bias is not None:
                    self.fc_vehicle.bias.copy_(self.fc_cls.bias)
            self._vehicle_synced = True

        # A shared-RoI-only IntraOrth view.  It reuses the learned RoI MLP but
        # detaches its input from FPN/ConvNeXt and detaches the classifier
        # matrix.  Consequently IntraOrth can refine the semantic RoI projection
        # (the shared_fcs), while detection/CON retain full control of the
        # visual backbone and the calibrated fc_cls coordinates.
        intraorth_shared_embedding = None
        if (self.dosl_intraorth_shared_only and self.training and
                self.num_shared_fcs > 0):
            intraorth_shared = roi_feature_map.flatten(1).detach()
            for fc in self.shared_fcs:
                intraorth_shared = self.relu(fc(intraorth_shared))
            intraorth_shared_embedding = F.linear(
                intraorth_shared, self.fc_cls.weight.detach(),
                None if self.fc_cls.bias is None else self.fc_cls.bias.detach())

        # ``fc_cls`` is the detector semantic branch.  In the head-only
        # PCGrad route, its detector/CON/IntraOrth uses are represented by three
        # equal-valued outputs with a custom local backward merge.  This is
        # needed because auxiliary inputs are intentionally detached from
        # shared RoI features.
        pcgrad_con_embeddings = None
        pcgrad_intraorth_embeddings = None
        if (self.visual_dosl_head_only and self.visual_dosl_pcgrad and
                self.use_visual_three_branch and self.training):
            (cls_vis_embeddings, pcgrad_con_embeddings,
             pcgrad_intraorth_embeddings) = _HeadOnlyPCGradSplit.apply(
                 x_cls, self.fc_cls.weight, self.fc_cls.bias)
        else:
            cls_vis_embeddings = self.fc_cls(x_cls)
        if self.use_visual_three_branch:
            vehicle_input = (x_cls.detach()
                             if self.visual_detached_vehicle_branch else x_cls)
            vehicle_vis_embeddings = self.fc_vehicle(vehicle_input)
            fine_vis_embeddings = self.fc_fine(
                x_cls.detach()
                if self.visual_detached_vehicle_branch else x_cls)
        else:
            vehicle_vis_embeddings = None
            fine_vis_embeddings = None
        if (self.dosl_use_dmg_masks and
                self.dosl_intraorth_mode == 'dmg_balanced_task' and
                self.dosl_mask_logits is not None):
            # DMG task-network training: use the GT-group subnetwork for
            # positives and the mean mask for unknown/background RoIs.
            task_mask = self._dmg_group_mask(
                roi_domain_labels, x_cls.device, x_cls.dtype)
            if task_mask is not None and task_mask.size(0) == x_cls.size(0):
                cls_vis_embeddings = self.fc_cls(x_cls * task_mask)
        dmg_mask_cls_scores = None
        if self.dosl_use_dmg_masks:
            # The main embedding is untouched.  Only this auxiliary masked
            # copy receives subtype-specific capacity allocation.
            mask = self._dmg_group_mask(roi_domain_labels, x_cls.device, x_cls.dtype)
            if mask is not None and mask.size(0) == x_cls.size(0):
                masked_embedding = self.fc_cls(x_cls * mask)
                dmg_mask_cls_scores = []
                img_id_mask_dmg = rois[:, 0]
                for img_id in rois[:, 0].unique().tolist():
                    emb = masked_embedding[img_id_mask_dmg == img_id]
                    if (self.dosl_intraorth_mode in ('dmg_balanced_consistency',
                                              'dmg_balanced_vehicle') and
                            int(img_id) < len(cls_text_embedding_list)):
                        # DMG task supervision: each masked subnetwork solves
                        # the same vehicle/background task as the detector.
                        mask_text = F.normalize(
                            cls_text_embedding_list[int(img_id)].to(
                                masked_embedding.device), dim=-1, eps=1e-6)
                    elif dosl_text_anchors is not None and 'domain' in dosl_text_anchors:
                        mask_text = F.normalize(dosl_text_anchors['domain'].to(
                            masked_embedding.device), dim=-1, eps=1e-6)
                    else:
                        mask_text = None
                    if mask_text is not None:
                        dmg_mask_cls_scores.append(self.logit_scale.exp() *
                                                   F.normalize(emb, dim=1, eps=1e-6) @ mask_text.t())
                    else:
                        dmg_mask_cls_scores.append(None)
        # The historical coordinate adapter is shared with detection.  The
        # new balancedqueue variant deliberately keeps the detector feature
        # untouched and constructs a detached IntraOrth-only residual view below.
        if (self.dosl_coordinate_down is not None and
                self.dosl_intraorth_variant != 'balancedqueue_var_adapter'):
            # Identity at initialization; the adapter is deliberately shared
            # by detection and DoSL rather than becoming an auxiliary branch
            # that can satisfy CON/IntraOrth without changing detector geometry.
            cls_vis_embeddings = cls_vis_embeddings + self.dosl_coordinate_up(
                self.dosl_coordinate_down(cls_vis_embeddings))
        if (self.dosl_intraorth_variant == 'balancedqueue_var_adapter' and
                self.training and self.dosl_coordinate_down is not None):
            adapter_delta_intraorth = self.dosl_coordinate_up(
                self.dosl_coordinate_down(cls_vis_embeddings.detach()))
            intraorth_vis_embeddings = cls_vis_embeddings.detach() + adapter_delta_intraorth
            con_vis_embeddings = cls_vis_embeddings
        elif (self.dosl_intraorth_adapter_only and self.training and
                self.dosl_coordinate_down is not None):
            # IntraOrth receives the identity-preserving high-level RoI adapter
            # output, while the base classifier embedding is detached.  Thus
            # IntraOrth can train the small adapter but cannot rewrite ConvNeXt or
            # the shared RoI representation.  Detection and CON still use
            # the ordinary adapted embedding below.
            adapter_delta_intraorth = self.dosl_coordinate_up(
                self.dosl_coordinate_down(cls_vis_embeddings.detach()))
            intraorth_vis_embeddings = cls_vis_embeddings.detach() + adapter_delta_intraorth
            con_vis_embeddings = cls_vis_embeddings
        elif (self.dosl_intraorth_mode == 'head_residual_intraorth' and self.training):
            # IntraOrth observes the final semantic head on a detached ROI input.
            # Only ``fc_cls`` can receive this auxiliary gradient; ConvNeXt,
            # FPN, ROIAlign and the detector geometry remain controlled by
            # the ordinary detection losses.  CON still uses the exact
            # detector embedding above.
            intraorth_vis_embeddings = F.linear(
                x_cls.detach(), self.fc_cls.weight,
                None if self.fc_cls.bias is None else self.fc_cls.bias)
            con_vis_embeddings = cls_vis_embeddings
        elif self.dosl_intraorth_head_only and self.training:
            # IntraOrth may update the high-level classifier matrix, but its input
            # RoI representation is detached.  This prevents subtype
            # orthogonality from rewriting FPN/ConvNeXt geometry while
            # retaining a parameterized semantic coordinate transform.
            intraorth_vis_embeddings = F.linear(
                x_cls.detach(), self.fc_cls.weight,
                None if self.fc_cls.bias is None else self.fc_cls.bias)
            con_vis_embeddings = cls_vis_embeddings
        elif self.dosl_intraorth_shared_only and self.training and \
                intraorth_shared_embedding is not None:
            intraorth_vis_embeddings = intraorth_shared_embedding
            con_vis_embeddings = cls_vis_embeddings
        elif self.dosl_feature_pcgrad and self.training:
            (cls_vis_embeddings, con_vis_embeddings,
             intraorth_vis_embeddings) = _FeaturePCGradSplit.apply(cls_vis_embeddings)
        else:
            con_vis_embeddings = cls_vis_embeddings
            intraorth_vis_embeddings = cls_vis_embeddings
        if (self.visual_dosl_head_only and self.training and
                self.use_visual_three_branch):
            # CON and IntraOrth remain on the exact fc_cls coordinate system, but
            # their gradient cannot rewrite the shared RoI representation or
            # the bbox-regression path.  The matrix itself is shared with the
            # actual vehicle classifier, so this is not an auxiliary branch
            # that can satisfy the losses without affecting vehicle scores.
            if pcgrad_con_embeddings is not None:
                con_vis_embeddings = pcgrad_con_embeddings
            else:
                semantic_head_view = F.linear(
                    x_cls.detach(), self.fc_cls.weight,
                    None if self.fc_cls.bias is None else self.fc_cls.bias)
                con_vis_embeddings = semantic_head_view
            # ``dosl_intraorth_shared_only`` is an intentional exception: CON
            # stays a classifier-matrix-only loss, while IntraOrth is allowed to
            # refine the detached shared RoI MLP through its independently
            # constructed observation.  It still cannot modify FPN,
            # ConvNeXt, bbox regression or the semantic classifier matrix.
            if not self.dosl_intraorth_shared_only:
                if pcgrad_intraorth_embeddings is not None:
                    intraorth_vis_embeddings = pcgrad_intraorth_embeddings
                else:
                    intraorth_vis_embeddings = semantic_head_view
        # By default DoSL regularizes the classifier embedding.  The optional
        # separate branch is retained for ablation against the earlier runs.
        # Forward value is exactly x_cls.  Only the DoSL gradient reaching
        # shared RoI features is scaled, so the detector retains its primary
        # optimization path while the auxiliary label-aware objective can
        # still provide a controlled representation signal.
        if self.dosl_detach_input:
            dosl_input = x_cls.detach()
        elif self.dosl_on_cls_embedding:
            # In direct-main mode the output surrogate below scales the
            # entire DoSL path once; do not scale the input here as well.
            dosl_input = x_cls
        else:
            # For an independent projector, scale only the gradient entering
            # the shared RoI representation.
            g_in = float(self.dosl_gradient_scale)
            dosl_input = x_cls.detach() + g_in * (x_cls - x_cls.detach())
        style_dosl_vis_embeddings = None
        if self.use_object_style_aux:
            # Build a second view of the *same aligned object*.  It is not a
            # detector replacement: standard DoSL/IntraOrth below still uses the
            # original RoI embedding, while two-view CON consumes this
            # appearance-normalized view as equal additional evidence.
            aux_roi_feature_map, _ = self._object_style_normalize(
                raw_roi_feature_map, apply=True)
            aux_roi_feature_map = self._object_style_token_delta(
                aux_roi_feature_map)
            aux_x = aux_roi_feature_map.flatten(1)
            for fc in self.shared_fcs:
                aux_x = self.relu(fc(aux_x))
            style_dosl_vis_embeddings = F.linear(
                aux_x, self.fc_cls.weight.detach(),
                None if self.fc_cls.bias is None else self.fc_cls.bias.detach())
        if self.dosl_intraorth_mode in ('style_statistics', 'fixed_style_statistics'):
            # Keep CON on the original semantic fc_cls embedding.  The style
            # statistics projection is an IntraOrth-only observation; replacing
            # dosl_vis_embeddings here would silently change CON as well and
            # invalidate the one-variable comparison with CON-only.
            dosl_vis_embeddings = con_vis_embeddings
            style_mean = roi_feature_map.mean(dim=(2, 3))
            style_std = roi_feature_map.var(dim=(2, 3), unbiased=False).add(
                1e-6).sqrt()
            style_statistics = torch.cat((style_mean, style_std), dim=-1)
            if self.dosl_intraorth_mode == 'fixed_style_statistics':
                # A learned style projector can minimize IntraOrth by collapsing
                # its own output to zero.  Reuse a frozen, already
                # checkpoint-aligned slice of the detector's semantic map so
                # the only path that can satisfy IntraOrth is the RoI style input.
                # The 2C mean/std vector is exactly 512-D in this detector.
                style_weight = self.fc_cls.weight[:, :style_statistics.size(1)]
                intraorth_vis_embeddings = F.linear(
                    style_statistics, style_weight.detach(),
                    None if self.fc_cls.bias is None else
                    self.fc_cls.bias.detach())
            else:
                intraorth_vis_embeddings = self.fc_style(style_statistics)
        elif self.dosl_style_view_only and style_dosl_vis_embeddings is not None:
            # Target-level StyleNorm is deliberately isolated to the
            # auxiliary DoSL embedding.  This is distinct from the previous
            # two-view loss: the raw RoI is not pulled by the same DoSL term,
            # so fine-class detector geometry remains under classification
            # loss control.
            dosl_vis_embeddings = style_dosl_vis_embeddings
        elif (self.dosl_on_cls_embedding and self.dosl_detach_cls_for_dosl):
            # Keep the detector's classifier weights under detection-loss
            # control only.  DoSL still back-propagates through the shared RoI
            # representation, but its geometric gradients cannot rotate
            # ``fc_cls`` itself and damage the calibrated detection logits.
            dosl_vis_embeddings = F.linear(
                dosl_input, self.fc_cls.weight.detach(),
                None if self.fc_cls.bias is None else self.fc_cls.bias.detach())
        else:
            if (self.dosl_use_dmg_masks and self.dosl_intraorth_mode in
                    ('dmg_balanced', 'dmg_balanced_task')
                    and self.dosl_shared_mask_logits is not None):
                # CON consumes the shared/invariant branch only.
                shared_prob = torch.sigmoid(self.dosl_shared_mask_logits).to(
                    device=x_cls.device, dtype=x_cls.dtype)
                dosl_vis_embeddings = self.fc_cls(x_cls * shared_prob.unsqueeze(0))
            else:
                dosl_vis_embeddings = (con_vis_embeddings if self.dosl_on_cls_embedding
                                       else self.fc_dosl(dosl_input))
        if self.dosl_on_cls_embedding and not self.dosl_detach_input:
            # For the historical direct-main mode, scale the complete DoSL
            # gradient (including fc_cls), rather than only the shared RoI
            # input.  This preserves the original forward representation and
            # prevents the auxiliary common/IntraOrth objectives from overpowering
            # the detector's primary classification objective.
            g = float(self.dosl_gradient_scale)
            dosl_vis_embeddings = (dosl_vis_embeddings.detach() +
                                   g * (dosl_vis_embeddings -
                                        dosl_vis_embeddings.detach()))
        if (self.visual_intraorth_delta_crosscorr and self.training and
                self.use_visual_three_branch):
            # Capture the checkpoint-aligned semantic matrix only after the
            # checkpoint has loaded, and before the first optimiser step.
            # The reference observes the current detached RoI activation so
            # IntraOrth measures head-level fine-tuning drift rather than normal
            # detector adaptation in the backbone/FPN.
            if not self._visual_intraorth_delta_ref_ready:
                with torch.no_grad():
                    self.visual_intraorth_delta_ref_weight.copy_(self.fc_cls.weight)
                    if (self.visual_intraorth_delta_ref_bias is not None and
                            self.fc_cls.bias is not None):
                        self.visual_intraorth_delta_ref_bias.copy_(self.fc_cls.bias)
                self._visual_intraorth_delta_ref_ready = True
            ref_bias = self.visual_intraorth_delta_ref_bias
            reference_embedding = F.linear(
                x_cls.detach(), self.visual_intraorth_delta_ref_weight,
                ref_bias)
            # Do not normalise this difference here.  The conditional
            # cross-covariance uses energy normalisation, and retaining its
            # magnitude makes the first step exactly inactive instead of
            # inventing a direction from numerical noise.
            intraorth_vis_embeddings = intraorth_vis_embeddings - reference_embedding
        delta_intraorth_reference = None
        if self.dosl_intraorth_mode in ('delta_reference_residual',
                                  'delta_residual_increase',
                                  'instance_topquality_delta_residual_increase'):
            # Snapshot the checkpoint-aligned semantic head before the first
            # optimizer update.  The reference receives the same current RoI
            # input as the student, but is evaluated with frozen starting
            # weights, so the delta isolates newly introduced semantic bias
            # rather than destroying pretrained detail.
            if not self._delta_intraorth_reference_ready:
                with torch.no_grad():
                    self._delta_intraorth_reference_shared = [
                        (fc.weight.detach().clone(),
                         None if fc.bias is None else fc.bias.detach().clone())
                        for fc in self.shared_fcs]
                    self._delta_intraorth_reference_cls_weight = (
                        self.fc_cls.weight.detach().clone())
                    self._delta_intraorth_reference_cls_bias = (
                        None if self.fc_cls.bias is None else
                        self.fc_cls.bias.detach().clone())
                self._delta_intraorth_reference_ready = True
            ref_x = roi_feature_map.detach().flatten(1)
            for weight, bias in self._delta_intraorth_reference_shared:
                ref_x = self.relu(F.linear(ref_x, weight, bias))
            delta_intraorth_reference = F.linear(
                ref_x, self._delta_intraorth_reference_cls_weight,
                self._delta_intraorth_reference_cls_bias)
            # The student path remains unchanged; only the IntraOrth observation
            # uses the frozen starting semantic head.
            intraorth_vis_embeddings = delta_intraorth_reference
        common_input = x_cls.detach() if self.adaptive_detach_common else x_cls
        # In the new two-branch design, the DoSL projection is the common
        # vehicle representation.  Keep fc_vehicle for backward-compatible
        # checkpoints/ablations, but do not use it for adaptive inference.
        if (self.dosl_use_dmg_masks and self.dosl_intraorth_mode in
                ('dmg_balanced', 'dmg_balanced_task')
                and self.dosl_shared_mask_logits is not None):
            shared_prob = torch.sigmoid(self.dosl_shared_mask_logits).to(
                device=x_cls.device, dtype=x_cls.dtype)
            # CON observes only the explicitly shared/invariant capacity.
            # The ordinary detector continues to use the unmasked fc_cls path.
            common_source = x_cls * shared_prob.unsqueeze(0)
            common_vis_embeddings = self.fc_cls(common_source)
            # In the balanced DMG variant, CON must supervise the explicit
            # shared/invariant path.  The detector still consumes the
            # unmasked ``cls_vis_embeddings`` above, so this redirection
            # cannot overwrite the calibrated detection logits.
            dosl_vis_embeddings = common_vis_embeddings
        else:
            common_vis_embeddings = (cls_vis_embeddings if self.dosl_on_cls_embedding
                                     else self.fc_dosl(common_input))

        if (self.visual_delta_hard_intraorth and self.use_visual_three_branch and
                self.fc_fine_cls is not None):
            # Keep the checkpoint-aligned vehicle embedding as an anchor and
            # split only its train-time update.  QR gives the precise visual
            # fine-class subspace (rank G-1); no rank, margin or gate is a
            # newly tuned hyperparameter.  ``basis`` is detached so a model
            # cannot satisfy IntraOrth by rotating the coordinate system itself.
            reference_embedding = self._delta_hard_intraorth_reference(x_cls)
            update = cls_vis_embeddings - reference_embedding
            basis = self._delta_hard_intraorth_basis(
                update.device, update.dtype, dosl_text_anchors)
            if basis is not None:
                specific_update = (update @ basis) @ basis.t()
                common_update = update - specific_update
                cls_vis_embeddings = reference_embedding + common_update
                # All views consumed by the vehicle classifier and CON are
                # the common representation.  The fine CE receives exactly
                # the complement, and the IntraOrth argument carries the common
                # update for a direct numerical orthogonality diagnostic.
                common_vis_embeddings = cls_vis_embeddings
                dosl_vis_embeddings = cls_vis_embeddings
                con_vis_embeddings = cls_vis_embeddings
                intraorth_vis_embeddings = common_update
                fine_vis_embeddings = specific_update
        if self.prototype_gradient_split is not None and self.training:
            # Split shared RoI features after the 7x7 -> 1024 MLP. Main
            # detection and bbox regression keep the full feature. The
            # equal-valued auxiliary view only updates the prototype-common
            # feature path and corresponding fc_cls weight directions.
            self.prototype_gradient_split.prepare(
                self.fc_cls.weight, self.frozen_visual_pos_proto,
                self.frozen_visual_neg_proto, self.frozen_visual_task_axis)
            auxiliary = self.prototype_gradient_split(
                x_cls, self.fc_cls.weight, self.fc_cls.bias, cls_vis_embeddings)
            dosl_vis_embeddings = auxiliary
            intraorth_vis_embeddings = auxiliary
        bbox_pred = self.fc_reg(x_reg)
        # The sidecar is deliberately trained from detached shared RoI
        # activations: it can learn foreground visual cues, but cannot
        # rewrite the detector feature geometry or CLIP branch.
        vehicle_objectness_logits = (
            self.fc_objectness(x_cls.detach()).squeeze(-1)
            if self.fc_objectness is not None else None)
        vehicle_quality_logits = (
            self.fc_vehicle_quality(x_cls).squeeze(-1)
            if self.fc_vehicle_quality is not None else None)

        img_cls_score_list = []
        img_vehicle_quality_score_list = []
        img_vehicle_objectness_score_list = []
        img_common_cls_score_list = []
        img_id_mask = rois[:, 0]
        img_dosl_vis_embedding_list = []
        img_intraorth_vis_embedding_list = []
        img_style_dosl_embedding_list = []
        img_individual_embedding_list = []
        img_shared_embedding_list = []
        img_vehicle_embedding_list = []
        img_fine_embedding_list = []
        img_ood_prob_list = []
        logit_scale = self.logit_scale.exp()
        for img_id in rois[:, 0].unique().tolist():
            img_mask = img_id_mask == img_id
            img_vis_embedding = cls_vis_embeddings[img_id_mask == img_id]
            if vehicle_quality_logits is not None:
                img_vehicle_quality_score_list.append(
                    vehicle_quality_logits[img_mask])
            else:
                img_vehicle_quality_score_list.append(None)
            if vehicle_objectness_logits is not None:
                img_vehicle_objectness_score_list.append(
                    vehicle_objectness_logits[img_mask])
            else:
                img_vehicle_objectness_score_list.append(None)
            if vehicle_vis_embeddings is None:
                img_vehicle_embedding_list.append(None)
                img_fine_embedding_list.append(None)
            else:
                img_vehicle_embedding_list.append(
                    vehicle_vis_embeddings[img_id_mask == img_id])
                img_fine_embedding_list.append(
                    fine_vis_embeddings[img_id_mask == img_id])
            img_common_embedding = common_vis_embeddings[img_id_mask == img_id]
            # DoSL uses its independent projector when enabled.  The detector
            # classifier remains the fc_cls branch.
            img_dosl_embedding = dosl_vis_embeddings[img_id_mask == img_id]
            img_dosl_vis_embedding_list.append(img_dosl_embedding)
            img_intraorth_vis_embedding_list.append(
                intraorth_vis_embeddings[img_id_mask == img_id])
            if style_dosl_vis_embeddings is None:
                img_style_dosl_embedding_list.append(None)
            else:
                img_style_dosl_embedding_list.append(
                    style_dosl_vis_embeddings[img_id_mask == img_id])
            img_individual_embedding_list.append(img_vis_embedding)
            img_shared_embedding_list.append(x[img_id_mask == img_id])
            img_ood_prob = self._id_prototype_uncertainty(
                img_vis_embedding, img_common_embedding, dosl_text_anchors)
            # During training the detector remains the historical individual
            # classifier; adaptive common/individual allocation is applied at
            # inference only, after ID prototypes have been accumulated.
            if (self.use_adaptive_vehicle and not self.training):
                alpha = self.adaptive_common_min + (
                    self.adaptive_common_max - self.adaptive_common_min) * img_ood_prob
                img_vis_embedding = F.normalize(
                    alpha.unsqueeze(-1) * img_common_embedding +
                    (1.0 - alpha).unsqueeze(-1) * img_vis_embedding,
                    dim=-1, eps=1e-6)
            img_ood_prob_list.append(img_ood_prob)
            img_text_embedding = cls_text_embedding_list[int(img_id)]

            # normalize features and embeddings
            img_vis_embedding = img_vis_embedding / img_vis_embedding.norm(dim=1, keepdim=True).clamp_min(1e-6)
            img_text_embedding = img_text_embedding / img_text_embedding.norm(dim=1, keepdim=True).clamp_min(1e-6)

            # cosine similarity as logits
            img_cls_score = logit_scale * img_vis_embedding @ img_text_embedding.t()
            if (not self.training and
                    (self.dosl_inference_residual_max or
                    self.dosl_intraorth_mode in ('inference_residual_max',
                                                   'delta_residual_increase',
                                                   'instance_topquality_delta_residual_increase',
                                           'delta_residual_increase_proto_guard',
                                           'delta_residual_increase_proto_blend',
                                           'inference_ood_residual_max',
                                           'inference_selective_ood_debias',
                                           'learned_residual_projector',
                                           'inference_mean_residual_max')) and
                    dosl_text_anchors is not None):
                # Parameter-free IntraOrth inference view.  Remove the complete
                # text-defined fine-class residual subspace only for scoring;
                # the detector feature and regression path remain unchanged.
                # Taking max with the original vehicle score is conservative:
                # known-class confidence cannot be reduced, while an unseen
                # vehicle can recover a score from its vehicle-common
                # component.  No fusion coefficient or threshold is added.
                residual = F.normalize(
                    dosl_text_anchors['domain_residual'].to(
                        img_vis_embedding.device), dim=-1, eps=1e-6)
                inference_residual_mode = (
                    self.dosl_inference_residual_mode
                    if self.dosl_inference_residual_max else
                    ('mean' if self.dosl_intraorth_mode ==
                     'inference_mean_residual_max' else 'full'))
                if inference_residual_mode in ('mean', 'mean_max',
                                                'mean_replace'):
                    residual = F.normalize(residual.mean(dim=0, keepdim=True),
                                           dim=-1, eps=1e-6)
                residual_basis = torch.linalg.qr(
                    residual.t(), mode='reduced').Q
                residual_component = (
                    img_vis_embedding @ residual_basis) @ residual_basis.t()
                if (self.dosl_intraorth_mode == 'learned_residual_projector' and
                        self.dosl_residual_strength is not None):
                    projection_strength = torch.tanh(
                        self.dosl_residual_strength).mean().clamp(0.0, 1.0)
                    residual_component = projection_strength * residual_component
                debiased = F.normalize(
                    img_vis_embedding - residual_component, dim=-1, eps=1e-6)
                debiased_score = logit_scale * debiased @ img_text_embedding.t()
                # Prompt 0 is vehicle in the SLIP-RS vehicle setup.  Keep
                # all other prompt scores exactly as produced by fc_cls.
                img_cls_score = img_cls_score.clone()
                if (self.dosl_inference_residual_max and
                        inference_residual_mode in ('replace', 'mean_replace')):
                    img_cls_score[:, 0] = debiased_score[:, 0]
                elif (self.dosl_intraorth_mode ==
                        'inference_selective_ood_debias'):
                    # Use the existing label-free uncertainty estimator to
                    # route only likely unseen/unsupported objects through
                    # the debiased visual view.  The gain is one-sided, so a
                    # known subtype's original score and ranking are never
                    # reduced.  No training loss or detector parameter is
                    # changed by this inference-only operation.
                    debiased, ood_prob = self._selective_ood_debias(
                        img_vis_embedding, dosl_text_anchors)
                    selective_score = logit_scale * debiased @ img_text_embedding.t()
                    gain = (selective_score[:, 0] -
                            img_cls_score[:, 0]).clamp_min(0.0)
                    img_cls_score[:, 0] = img_cls_score[:, 0] + (
                        ood_prob.detach() * gain)
                elif (self.dosl_intraorth_mode ==
                        'inference_ood_residual_max' and
                        hasattr(self, 'id_proto_count') and
                        bool((self.id_proto_count > 0).any())):
                    # Parameter-free OOD routing.  The known-subtype
                    # prototypes are accumulated from labelled training RoIs
                    # and are never used to hide a class at inference.  A
                    # feature below the observed prototype support boundary
                    # receives the conservative max(original,debiased)
                    # vehicle score; known-subtype scores are left exactly
                    # unchanged, protecting seen-class ranking.
                    valid_proto = self.id_proto_count > 0
                    prototypes = F.normalize(
                        (self.id_proto_sum[valid_proto] /
                         self.id_proto_count[valid_proto].unsqueeze(-1)),
                        dim=-1, eps=1e-6)
                    support = (img_vis_embedding @ prototypes.t()).max(dim=-1).values
                    generic = F.normalize(
                        dosl_text_anchors['generic'].to(
                            img_vis_embedding.device), dim=0, eps=1e-6)
                    support_boundary = (prototypes @ generic).mean()
                    use_debiased = support < support_boundary
                    img_cls_score[:, 0] = torch.where(
                        use_debiased,
                        torch.maximum(img_cls_score[:, 0], debiased_score[:, 0]),
                        img_cls_score[:, 0])
                elif (self.dosl_intraorth_mode ==
                        'delta_residual_increase_proto_guard' and
                        hasattr(self, 'id_proto_count') and
                        bool((self.id_proto_count > 0).any())):
                    valid_proto = self.id_proto_count > 0
                    prototypes = F.normalize(
                        (self.id_proto_sum[valid_proto] /
                         self.id_proto_count[valid_proto].unsqueeze(-1)),
                        dim=-1, eps=1e-6)
                    generic = F.normalize(
                        dosl_text_anchors['generic'].to(
                            img_vis_embedding.device), dim=0, eps=1e-6)
                    support = (img_vis_embedding @ prototypes.t()).max(dim=-1).values
                    # A known subtype prototype should be at least as close
                    # as the mean prototype-to-vehicle alignment.  This
                    # self-calibrated boundary has no manually tuned OOD
                    # threshold and is independent of test-set labels.
                    support_boundary = (prototypes @ generic).mean()
                    use_debiased = support < support_boundary
                    img_cls_score[:, 0] = torch.where(
                        use_debiased,
                        torch.maximum(img_cls_score[:, 0], debiased_score[:, 0]),
                        img_cls_score[:, 0])
                elif (self.dosl_intraorth_mode ==
                      'delta_residual_increase_proto_blend' and
                      hasattr(self, 'id_proto_count') and
                      bool((self.id_proto_count > 0).any())):
                    valid_proto = self.id_proto_count > 0
                    prototypes = F.normalize(
                        (self.id_proto_sum[valid_proto] /
                         self.id_proto_count[valid_proto].unsqueeze(-1)),
                        dim=-1, eps=1e-6)
                    generic = F.normalize(
                        dosl_text_anchors['generic'].to(
                            img_vis_embedding.device), dim=0, eps=1e-6)
                    support = (img_vis_embedding @ prototypes.t()).max(dim=-1).values
                    support_boundary = (prototypes @ generic).mean()
                    # Continuous self-calibrated OOD weight.  It is zero at
                    # or above the observed known-prototype boundary and
                    # approaches one as support tends to zero, without an
                    # extra threshold or fusion coefficient.
                    uncertainty = ((support_boundary - support) /
                                   support_boundary.abs().clamp_min(1e-6)).clamp(
                                       min=0.0, max=1.0)
                    gain = (debiased_score[:, 0] -
                            img_cls_score[:, 0]).clamp_min(0.0)
                    img_cls_score[:, 0] = img_cls_score[:, 0] + uncertainty * gain
                else:
                    img_cls_score[:, 0] = torch.maximum(
                        img_cls_score[:, 0], debiased_score[:, 0])
            img_cls_score_list.append(img_cls_score)
            img_common_embedding = img_common_embedding / img_common_embedding.norm(
                dim=1, keepdim=True).clamp_min(1e-6)
            img_common_cls_score_list.append(
                logit_scale * img_common_embedding @ img_text_embedding.t())

        return (img_cls_score_list, bbox_pred, img_dosl_vis_embedding_list,
                img_intraorth_vis_embedding_list,
                img_ood_prob_list, img_individual_embedding_list,
                style_vectors, img_style_dosl_embedding_list,
                img_common_cls_score_list, img_shared_embedding_list,
                dmg_mask_cls_scores, img_vehicle_embedding_list,
                img_fine_embedding_list, img_vehicle_quality_score_list,
                img_vehicle_objectness_score_list)

    def get_targets(self,
                    sampling_results,
                    batch_unique_texts_list,
                    rcnn_train_cfg):
        pos_bboxes_list = [res.pos_bboxes for res in sampling_results]
        neg_bboxes_list = [res.neg_bboxes for res in sampling_results]
        pos_gt_bboxes_list = [res.pos_gt_bboxes for res in sampling_results]
        pos_gt_labels_list = [res.pos_gt_labels for res in sampling_results]
        pos_assigned_gt_inds_list = [res.pos_assigned_gt_inds for res in sampling_results]
        pos_iou_list = []
        for res in sampling_results:
            if res.pos_bboxes.numel() == 0:
                pos_iou_list.append(res.pos_bboxes.new_empty((0,)))
            else:
                pos_iou_list.append(bbox_overlaps(
                    res.pos_bboxes, res.pos_gt_bboxes, is_aligned=True))
        labels, label_weights, bbox_targets, bbox_weights = multi_apply(
            self._get_target_single,
            pos_bboxes_list,
            neg_bboxes_list,
            pos_gt_bboxes_list,
            pos_gt_labels_list,
            batch_unique_texts_list,
            cfg=rcnn_train_cfg)

        return (labels, label_weights, pos_assigned_gt_inds_list,
                bbox_targets, bbox_weights, pos_iou_list)
    
    def _get_target_single(self, pos_bboxes, neg_bboxes, pos_gt_bboxes,
                           pos_gt_labels, batch_unique_texts, cfg):
        num_pos = pos_bboxes.size(0)
        num_neg = neg_bboxes.size(0)
        num_samples = num_pos + num_neg

        labels = pos_bboxes.new_full((num_samples, ),
                                     len(batch_unique_texts) - 1,
                                     dtype=torch.long)
        label_weights = pos_bboxes.new_zeros(num_samples)
        bbox_targets = pos_bboxes.new_zeros(num_samples, 4)
        bbox_weights = pos_bboxes.new_zeros(num_samples, 4)
        if num_pos > 0:
            labels[:num_pos] = pos_gt_labels
            pos_weight = 1.0 if cfg.pos_weight <= 0 else cfg.pos_weight
            label_weights[:num_pos] = pos_weight
            pos_bbox_targets = self.bbox_coder.encode(
                pos_bboxes, pos_gt_bboxes)
            bbox_targets[:num_pos, :] = pos_bbox_targets
            bbox_weights[:num_pos, :] = 1
        if num_neg > 0:
            label_weights[-num_neg:] = 1.0

        return labels, label_weights, bbox_targets, bbox_weights

    @force_fp32(apply_to=('cls_score_list', 'bbox_pred'))
    def loss(self,
             cls_score_list,
             bbox_pred,
             labels,
             label_weights_list,
             pos_assigned_gt_inds_list,
             bbox_targets,
             bbox_weights,
             reduction_override=None,
             pos_iou_list=None,
             common_cls_score_list=None,
             dmg_mask_cls_score_list=None,
             dmg_mask_domain_labels=None,
             vehicle_quality_score_list=None,
             vehicle_objectness_score_list=None,
             _compute_common=True):
        losses = dict()
        if cls_score_list is not None:
            batch = len(cls_score_list)
            cls_loss_list = []
            for img_id in range(batch):
                img_cls_scores = cls_score_list[img_id]
                img_labels = torch.as_tensor(
                    labels[img_id], device=img_cls_scores.device, dtype=torch.long).view(-1)
                img_label_weights = torch.as_tensor(
                    label_weights_list[img_id], device=img_cls_scores.device, dtype=img_cls_scores.dtype).view(-1)

                avg_factor = max(torch.sum(img_label_weights > 0).float().item(), 1.)
                num_classes = int(img_cls_scores.shape[-1])
                if num_classes <= 0:
                    cls_loss_list.append(img_cls_scores.sum() * 0.0)
                    continue

                if self.vehicle_focal_cls and num_classes == 2:
                    # The detector has exactly one foreground text prompt
                    # (vehicle) and one background prompt.  Keep the
                    # one-hot target convention used by CrossEntropyLoss,
                    # but compute per-logit focal BCE explicitly so easy
                    # background proposals cannot dominate the gradient.
                    target_labels = img_labels.clamp(min=0, max=1)
                    target_one_hot = F.one_hot(
                        target_labels, num_classes=2).to(img_cls_scores.dtype)
                    bce = F.binary_cross_entropy_with_logits(
                        img_cls_scores, target_one_hot, reduction='none')
                    prob = img_cls_scores.sigmoid()
                    pt = prob * target_one_hot + (
                        1.0 - prob) * (1.0 - target_one_hot)
                    focal = bce * (1.0 - pt).pow(2.0)
                    sample_loss = focal.sum(dim=-1)
                    pos_mask = target_labels != 1
                    neg_mask = ~pos_mask
                    terms = []
                    if pos_mask.any():
                        terms.append(sample_loss[pos_mask].mean())
                    if neg_mask.any():
                        terms.append(sample_loss[neg_mask].mean())
                    # Equal foreground/background contribution is a
                    # deterministic normalization, not a new tunable loss
                    # weight.  If a pathological batch contains only one
                    # side, retain that side's mean.
                    cls_loss_list.append(torch.stack(terms).mean()
                                         if terms else
                                         img_cls_scores.sum() * 0.0)
                    continue

                if self.vehicle_hard_negative_cls and num_classes == 2:
                    # Keep exactly the detector's canonical two-logit
                    # sigmoid-BCE geometry.  In the legacy objective a
                    # positive RoI supervises only the vehicle logit, while
                    # a background RoI supervises both vehicle/background
                    # logits.  Hard-negative selection must preserve that
                    # asymmetry; using log-softmax here would change the
                    # score calibration and is therefore invalid.
                    target_labels = img_labels.clamp(min=0, max=1)
                    valid = img_label_weights > 0
                    pos_mask = valid & (target_labels != 1)
                    neg_mask = valid & (target_labels == 1)
                    pos_scores = img_cls_scores[pos_mask, :1]
                    pos_loss = F.binary_cross_entropy_with_logits(
                        pos_scores,
                        torch.ones_like(pos_scores),
                        reduction='none').sum(dim=-1)
                    pos_loss = pos_loss * img_label_weights[pos_mask]
                    neg_scores = img_cls_scores[neg_mask]
                    neg_targets = F.one_hot(
                        torch.ones(int(neg_scores.size(0)),
                                   dtype=torch.long,
                                   device=img_cls_scores.device),
                        num_classes=2).to(img_cls_scores.dtype)
                    neg_loss = F.binary_cross_entropy_with_logits(
                        neg_scores, neg_targets, reduction='none').sum(dim=-1)
                    neg_loss = neg_loss * img_label_weights[neg_mask]
                    if neg_loss.numel() > 0:
                        # One hard background per positive, or all available
                        # negatives when fewer are present.  The ratio is
                        # induced by the sampler's current positives and is
                        # not a tunable class weight.
                        keep_neg = min(int(neg_loss.numel()),
                                       max(int(pos_loss.numel()), 1))
                        hard_neg = torch.topk(
                            neg_loss, k=keep_neg, largest=True,
                            sorted=False).values
                    else:
                        hard_neg = neg_loss
                    selected = torch.cat((pos_loss, hard_neg), dim=0)
                    cls_loss_list.append(
                        selected.sum() / max(float(avg_factor), 1.0)
                        if selected.numel() > 0 else
                        img_cls_scores.sum() * 0.0)
                    continue

                if self.dosl_legacy_cls_loss:
                    # Original SLIP-RS objective: background RoIs are trained
                    # against the background text, while positive RoIs use
                    # only their first (instance) text prompt.  For the
                    # vehicle fine-tune all positives map to prompt 0.
                    neg_inds = img_labels != 0
                    neg_scores = img_cls_scores[neg_inds]
                    neg_labels = img_labels[neg_inds]
                    neg_targets = F.one_hot(
                        neg_labels.clamp(0, num_classes - 1),
                        num_classes=num_classes).to(img_cls_scores.dtype)
                    neg_weights = img_label_weights[neg_inds]
                    neg_loss = self.loss_cls(
                        neg_scores, neg_targets, neg_weights[:, None],
                        avg_factor=avg_factor,
                        reduction_override=reduction_override)
                    pos_num = int(pos_assigned_gt_inds_list[img_id].numel()
                                   if torch.is_tensor(pos_assigned_gt_inds_list[img_id])
                                   else len(pos_assigned_gt_inds_list[img_id]))
                    if pos_num > 0:
                        pos_scores = img_cls_scores[:pos_num, :1]
                        if (self.use_iou_aware_vehicle_cls and
                                pos_iou_list is not None and
                                img_id < len(pos_iou_list)):
                            pos_iou = torch.as_tensor(
                                pos_iou_list[img_id],
                                device=img_cls_scores.device,
                                dtype=img_cls_scores.dtype).view(-1)
                            pos_iou = pos_iou[:pos_num].clamp(0.0, 1.0)
                            # Quality-aware classification: the existing
                            # vehicle logit is trained toward the matched
                            # proposal IoU instead of a hard positive=1.
                            # This changes no inference interface and lets
                            # the detector rank precise boxes above loose
                            # positive proposals.
                            pos_targets = pos_iou[:, None]
                        else:
                            pos_targets = F.one_hot(
                                torch.zeros(pos_num, dtype=torch.long,
                                            device=img_cls_scores.device),
                                num_classes=1).to(img_cls_scores.dtype)
                        pos_weights = img_label_weights[:pos_num]
                        pos_loss = self.loss_cls(
                            pos_scores, pos_targets, pos_weights[:, None],
                            avg_factor=avg_factor,
                            reduction_override=reduction_override)
                    else:
                        pos_loss = img_cls_scores.sum() * 0.0
                    cls_loss_list.append(neg_loss + pos_loss)
                    continue

                target_labels = img_labels.clamp(min=0, max=num_classes - 1)
                target_one_hot = F.one_hot(target_labels, num_classes=num_classes).to(img_cls_scores.dtype)
                if (self.use_iou_aware_vehicle_cls and
                        pos_iou_list is not None and
                        img_id < len(pos_iou_list) and num_classes > 0):
                    pos_iou = torch.as_tensor(
                        pos_iou_list[img_id], device=img_cls_scores.device,
                        dtype=img_cls_scores.dtype).view(-1)
                    pos_num = min(int(pos_iou.numel()), int(target_one_hot.size(0)))
                    if pos_num > 0:
                        target_one_hot[:pos_num, 0] = pos_iou[:pos_num].clamp(
                            0.0, 1.0)
                cls_loss_ = self.loss_cls(
                    img_cls_scores,
                    target_one_hot,
                    img_label_weights[:, None],
                    avg_factor=avg_factor,
                    reduction_override=reduction_override)
                cls_loss_list.append(cls_loss_)
            losses['loss_cls'] = sum(cls_loss_list) / batch
        if vehicle_objectness_score_list is not None:
            objectness_losses = []
            for img_id, obj_logits in enumerate(
                    vehicle_objectness_score_list):
                if obj_logits is None or img_id >= len(labels):
                    continue
                img_labels = torch.as_tensor(
                    labels[img_id], device=obj_logits.device,
                    dtype=torch.long).view(-1)
                weights = torch.as_tensor(
                    label_weights_list[img_id], device=obj_logits.device,
                    dtype=obj_logits.dtype).view(-1)
                n = min(int(obj_logits.numel()), int(img_labels.numel()))
                if n <= 0:
                    continue
                target = (img_labels[:n] !=
                          int(cls_score_list[img_id].shape[-1]) - 1
                          ).to(obj_logits.dtype)
                objectness_losses.append(
                    F.binary_cross_entropy_with_logits(
                        obj_logits[:n], target, weight=weights[:n],
                        reduction='sum') /
                    max(float((weights[:n] > 0).sum().item()), 1.0))
            if objectness_losses:
                losses['loss_vehicle_objectness'] = (
                    sum(objectness_losses) / len(objectness_losses))
        if bbox_pred is not None and self.dosl_legacy_cls_loss:
            cat_bbox_targets = torch.cat([
                torch.as_tensor(t, device=bbox_pred.device, dtype=bbox_pred.dtype)
                for t in bbox_targets], dim=0)
            cat_bbox_weights = torch.cat([
                torch.as_tensor(w, device=bbox_pred.device, dtype=bbox_pred.dtype)
                for w in bbox_weights], dim=0)
            cat_labels = torch.cat([
                torch.as_tensor(l, device=bbox_pred.device, dtype=torch.long)
                for l in labels], dim=0)
            pos_inds = cat_labels == 0
            if pos_inds.any():
                losses['loss_bbox'] = self.loss_bbox(
                    bbox_pred.reshape(-1, 4)[pos_inds],
                    cat_bbox_targets[pos_inds], cat_bbox_weights[pos_inds],
                    avg_factor=max(float(cat_bbox_targets.size(0)), 1.0),
                    reduction_override=reduction_override)
            else:
                losses['loss_bbox'] = bbox_pred.sum() * 0.0
        elif bbox_pred is not None:
            num_rois_per_img = [len(l) for l in labels]
            bbox_pred_list = bbox_pred.reshape(-1, 4).split(num_rois_per_img, dim=0)
            bbox_targets_list = [
                torch.as_tensor(t, device=bbox_pred.device, dtype=bbox_pred.dtype)
                for t in bbox_targets
            ]
            bbox_weights_list = [
                torch.as_tensor(w, device=bbox_pred.device, dtype=bbox_pred.dtype)
                for w in bbox_weights
            ]
            bbox_loss_list = []
            for img_id in range(len(bbox_pred_list)):
                img_bbox_pred = bbox_pred_list[img_id]
                img_bbox_targets = bbox_targets_list[img_id]
                img_bbox_weights = bbox_weights_list[img_id]
                img_labels = torch.as_tensor(
                    labels[img_id], device=bbox_pred.device, dtype=torch.long).view(-1)
                bg_label = int(cls_score_list[img_id].shape[-1]) - 1
                pos_inds = img_labels != bg_label
                if pos_inds.any():
                    bbox_loss_list.append(self.loss_bbox(
                        img_bbox_pred[pos_inds],
                        img_bbox_targets[pos_inds],
                        img_bbox_weights[pos_inds],
                        avg_factor=max(float(pos_inds.sum().item()), 1.0),
                        reduction_override=reduction_override))
            if bbox_loss_list:
                losses['loss_bbox'] = sum(bbox_loss_list) / len(bbox_loss_list)
            else:
                losses['loss_bbox'] = bbox_pred.sum() * 0.0
        if (self.fc_vehicle_quality is not None and
                vehicle_quality_score_list is not None):
            quality_loss_list = []
            for img_id, quality_logits in enumerate(vehicle_quality_score_list):
                if quality_logits is None:
                    continue
                quality_logits = quality_logits.view(-1)
                img_labels = torch.as_tensor(
                    labels[img_id], device=quality_logits.device,
                    dtype=torch.long).view(-1)
                img_label_weights = torch.as_tensor(
                    label_weights_list[img_id], device=quality_logits.device,
                    dtype=quality_logits.dtype).view(-1)
                n = min(int(quality_logits.numel()), int(img_labels.numel()),
                        int(img_label_weights.numel()))
                if n <= 0:
                    continue
                quality_logits = quality_logits[:n]
                img_label_weights = img_label_weights[:n]
                target = quality_logits.new_zeros(n)
                if pos_iou_list is not None and img_id < len(pos_iou_list):
                    pos_iou = torch.as_tensor(
                        pos_iou_list[img_id], device=quality_logits.device,
                        dtype=quality_logits.dtype).view(-1)
                    pos_num = min(int(pos_iou.numel()), n)
                    if pos_num > 0:
                        # Positives use their actual sampler IoU as a soft
                        # quality target; negatives/background remain zero.
                        target[:pos_num] = pos_iou[:pos_num].clamp(0.0, 1.0)
                loss = F.binary_cross_entropy_with_logits(
                    quality_logits, target, reduction='none')
                denom = img_label_weights.sum().clamp_min(1.0)
                quality_loss_list.append(
                    (loss * img_label_weights).sum() / denom)
            if quality_loss_list:
                losses['loss_vehicle_quality'] = (
                    torch.stack(quality_loss_list).mean() *
                    self.vehicle_quality_loss_weight)
            elif bbox_pred is not None:
                losses['loss_vehicle_quality'] = bbox_pred.sum() * 0.0
        if (common_cls_score_list is not None and _compute_common and
                not self.dosl_on_cls_embedding):
            # Train the independent DoSL branch with exactly the same
            # detector classification objective.  This puts its foreground
            # and background logits in the same coordinate system before
            # parameter-free inference fusion, without introducing a new
            # coefficient or changing the main detector loss.
            common_losses = self.loss(
                common_cls_score_list, None, labels, label_weights_list,
                pos_assigned_gt_inds_list, bbox_targets, bbox_weights,
                reduction_override=reduction_override,
                pos_iou_list=pos_iou_list,
                common_cls_score_list=None, _compute_common=False)
            ref = next(iter(common_cls_score_list)).sum() * 0.0
            losses['loss_dosl_common_cls'] = common_losses.get(
                'loss_cls', ref)
        if (dmg_mask_cls_score_list is not None and _compute_common and
                dmg_mask_domain_labels is not None):
            if self.dosl_intraorth_mode == 'dmg_balanced_vehicle':
                # A masked subnetwork must solve the SAME vehicle/background
                # task. Reuse the exact detector targets, sample weighting and
                # legacy positive/background BCE, not subtype text CE or an
                # MSE to a nearly identical detached teacher. No new tunable
                # coefficient: record the auxiliary task term separately.
                mask_losses = self.loss(
                    dmg_mask_cls_score_list, None, labels, label_weights_list,
                    pos_assigned_gt_inds_list, bbox_targets, bbox_weights,
                    reduction_override=reduction_override, _compute_common=False)
                losses['loss_dosl_mask_task'] = (
                    mask_losses['loss_cls'] * self.dosl_lambda_con * self._dosl_scale())
                return losses
            # Specificity masks are trained to retain the *fine-group*
            # semantic signal (four DoSL groups), while the ordinary detector
            # remains one-class vehicle.  Background/ambiguous proposals are
            # excluded from this auxiliary loss.
            spec_terms = []
            for img_id, scores in enumerate(dmg_mask_cls_score_list):
                domains_i = torch.as_tensor(dmg_mask_domain_labels[img_id],
                                            device=scores.device,
                                            dtype=torch.long).view(-1)
                n = min(int(scores.size(0)), int(domains_i.numel()))
                if n == 0:
                    continue
                if self.dosl_intraorth_mode == 'dmg_balanced_consistency':
                    # All masks preserve the common vehicle decision, as in
                    # DMG.  Match the masked vehicle/background margin to the
                    # detached shared detector margin instead of applying a
                    # new high-scale CE objective to randomly masked logits.
                    main_scores = cls_score_list[img_id].detach()
                    m = min(n, int(main_scores.size(0)))
                    if m > 0 and scores.size(1) >= 2 and main_scores.size(1) >= 2:
                        mask_margin = scores[:m, 0] - scores[:m, 1]
                        main_margin = main_scores[:m, 0] - main_scores[:m, 1]
                        spec_terms.append((mask_margin - main_margin).pow(2).mean())
                elif self.dosl_intraorth_mode != 'dmg_groupbalanced_con':
                    group_map = torch.as_tensor(
                        self.dosl_domain_group_map,
                        device=scores.device, dtype=torch.long)
                    valid = ((domains_i[:n] >= 0) &
                             (domains_i[:n] < group_map.numel()))
                    if valid.any():
                        target = group_map[domains_i[:n][valid]].clamp(
                            min=0, max=scores.size(1) - 1)
                        spec_terms.append(F.cross_entropy(scores[:n][valid], target))
            ref = next(iter(dmg_mask_cls_score_list)).sum() * 0.0
            # Reuse the established CON coefficient rather than introducing
            # a new, dominant task-loss scale.  The masked supervision is an
            # auxiliary specificity signal, not a second detector objective.
            mask_cls = (torch.stack(spec_terms).mean() if spec_terms else ref)
            if self.dosl_intraorth_mode != 'dmg_groupbalanced_con':
                losses['loss_dosl_mask_cls'] = mask_cls * self.dosl_lambda_con
        return losses

    @force_fp32(apply_to=('cls_score_list', 'bbox_pred'))
    def pareto_query_detection_terms(
            self, cls_score_list, bbox_pred, labels, label_weights_list,
            pos_assigned_gt_inds_list, bbox_targets, bbox_weights,
            gt_domains, dosl_text_anchors, reduction_override=None,
            query_group_override=None):
        """Extract the selected LOSO group's existing detector contribution.

        These graph-connected terms are optimizer constraints only. Their
        names intentionally omit the ``loss_`` prefix so MMDetection does not
        add the same detector supervision to the total loss twice.
        """
        score_refs = [score for score in (cls_score_list or [])
                      if score is not None]
        cls_zero = ((sum(score.sum() for score in score_refs)
                     if score_refs else self.fc_cls.weight.sum()) * 0.0)
        bbox_zero = (bbox_pred.sum() * 0.0
                     if bbox_pred is not None else cls_zero)
        terms = dict(pareto_query_cls=cls_zero,
                     pareto_query_bbox=bbox_zero)

        query_group = (query_group_override if query_group_override is not None
                       else getattr(self, '_pareto_query_group', None))
        if (query_group is None or not score_refs or gt_domains is None or
                dosl_text_anchors is None):
            return terms
        query_group = int(query_group.item() if torch.is_tensor(query_group)
                          else query_group)
        if query_group < 0:
            return terms

        group_map = dosl_text_anchors.get('domain_group_map', None)
        cls_terms, query_masks = [], []
        for image_id, scores in enumerate(cls_score_list):
            image_labels = torch.as_tensor(
                labels[image_id], device=scores.device,
                dtype=torch.long).view(-1)
            image_weights = torch.as_tensor(
                label_weights_list[image_id], device=scores.device,
                dtype=scores.dtype).view(-1)
            query_mask = torch.zeros(
                image_labels.numel(), dtype=torch.bool,
                device=scores.device)
            image_term = scores.sum() * 0.0

            assigned_gt = torch.as_tensor(
                pos_assigned_gt_inds_list[image_id], device=scores.device,
                dtype=torch.long).view(-1)
            image_domains = torch.as_tensor(
                gt_domains[image_id], device=scores.device,
                dtype=torch.long).view(-1)
            pos_count = min(int(scores.size(0)),
                            int(image_labels.numel()),
                            int(assigned_gt.numel()))
            if pos_count > 0 and image_domains.numel() > 0:
                pos_domains = image_domains[
                    assigned_gt[:pos_count].clamp(
                        min=0, max=image_domains.numel() - 1)]
                if group_map is not None:
                    mapping = torch.as_tensor(
                        group_map, device=scores.device, dtype=torch.long)
                    mapped = pos_domains.new_full(pos_domains.shape, -1)
                    valid_domain = ((pos_domains >= 0) &
                                    (pos_domains < mapping.numel()))
                    mapped[valid_domain] = mapping[
                        pos_domains[valid_domain]]
                    pos_domains = mapped

                selected = pos_domains == query_group
                query_mask[:pos_count] = selected
                if selected.any():
                    query_scores = scores[:pos_count, :1][selected]
                    query_weights = image_weights[:pos_count][selected]
                    image_term = self.loss_cls(
                        query_scores, torch.ones_like(query_scores),
                        query_weights[:, None],
                        avg_factor=max(float(
                            (image_weights > 0).sum().item()), 1.0),
                        reduction_override=reduction_override)
            cls_terms.append(image_term)
            query_masks.append(query_mask)

        terms['pareto_query_cls'] = (
            sum(cls_terms) / max(float(len(cls_score_list)), 1.0))
        flat_query_mask = torch.cat(query_masks)
        if bbox_pred is not None and flat_query_mask.any():
            prediction = bbox_pred.reshape(-1, 4)
            targets = torch.cat([
                torch.as_tensor(target, device=prediction.device,
                                dtype=prediction.dtype)
                for target in bbox_targets])
            weights = torch.cat([
                torch.as_tensor(weight, device=prediction.device,
                                dtype=prediction.dtype)
                for weight in bbox_weights])
            if flat_query_mask.numel() != prediction.size(0):
                raise ValueError(
                    'query mask and bbox prediction are misaligned')
            terms['pareto_query_bbox'] = self.loss_bbox(
                prediction[flat_query_mask], targets[flat_query_mask],
                weights[flat_query_mask],
                avg_factor=max(float(targets.size(0)), 1.0),
                reduction_override=reduction_override)
        return terms

    def groupwise_cone_detection_terms(
            self, cls_score_list, bbox_pred, labels, label_weights_list,
            pos_assigned_gt_inds_list, bbox_targets, bbox_weights,
            gt_domains, dosl_text_anchors):
        """Expose each observed GT group's legacy positive detector risk.

        Values are graph-connected optimizer constraints, deliberately named
        without the ``loss_`` prefix so they never alter the detector's
        ordinary scalar objective.
        """
        refs = [score for score in (cls_score_list or []) if score is not None]
        ref = refs[0] if refs else self.fc_cls.weight
        terms = {}
        mapping = (dosl_text_anchors.get('domain_group_map', None)
                   if dosl_text_anchors is not None else None)
        if gt_domains is None or mapping is None:
            return terms
        mapping = torch.as_tensor(mapping, device=ref.device, dtype=torch.long)
        present = set()
        for domains in gt_domains:
            domain = torch.as_tensor(domains, device=ref.device,
                                     dtype=torch.long).view(-1)
            valid = (domain >= 0) & (domain < mapping.numel())
            present.update(int(item) for item in mapping[domain[valid]].tolist())
        for group in sorted(present):
            group_terms = self.pareto_query_detection_terms(
                cls_score_list, bbox_pred, labels, label_weights_list,
                pos_assigned_gt_inds_list, bbox_targets, bbox_weights,
                gt_domains, dosl_text_anchors, query_group_override=group)
            terms[f'groupcone_term_{group}'] = (
                group_terms['pareto_query_cls'] +
                group_terms['pareto_query_bbox'])
        return terms

    def _dosl_scale(self):
        if not self.use_dosl:
            return 0.0
        progress = float(self.epoch + 1)
        warmup = max(self.dosl_warmup_epochs, 0.0)
        ramp = max(self.dosl_ramp_epochs, 0.0)
        if progress <= warmup:
            return 0.0
        if ramp <= 0.0:
            return 1.0
        return min(max((progress - warmup) / ramp, 0.0), 1.0)

    def _intraorth_geometry_preservation(self, detector_embedding,
                                   intraorth_embedding):
        """Keep the IntraOrth view from losing detector feature geometry.

        The detector view is detached and supplies the per-coordinate
        variance and participation-ratio targets.  The IntraOrth view remains
        differentiable, so these penalties update only its residual adapter
        in ``balancedqueue_var_adapter`` mode.
        """
        zero = intraorth_embedding.sum() * 0.0
        if (detector_embedding is None or intraorth_embedding is None or
                detector_embedding.size(0) < 2 or
                detector_embedding.size(0) != intraorth_embedding.size(0)):
            return zero, zero, zero.detach(), zero.detach()
        base = F.normalize(detector_embedding.detach().float(), dim=-1,
                           eps=1e-6)
        view = F.normalize(intraorth_embedding.float(), dim=-1, eps=1e-6)
        base_centered = base - base.mean(dim=0, keepdim=True)
        view_centered = view - view.mean(dim=0, keepdim=True)
        base_var = base_centered.var(dim=0, unbiased=False)
        view_var = view_centered.var(dim=0, unbiased=False)
        target_var = (base_var.detach() *
                      float(self.dosl_intraorth_variance_floor_ratio))
        var_violation = F.relu(target_var - view_var)
        var_scale = base_var.mean().detach().clamp_min(1e-8)
        variance_raw = var_violation.square().mean() / var_scale.square()

        # Participation ratio is a stable effective-rank proxy that avoids a
        # 512x512 eigendecomposition on every training iteration.
        base_sum = base_var.sum()
        view_sum = view_var.sum()
        base_rank = base_sum.square() / base_var.square().sum().clamp_min(1e-8)
        view_rank = view_sum.square() / view_var.square().sum().clamp_min(1e-8)
        target_rank = base_rank.detach() * float(
            self.dosl_intraorth_effective_rank_floor_ratio)
        rank_violation = F.relu(target_rank - view_rank)
        rank_scale = base_rank.detach().square().clamp_min(1.0)
        rank_raw = rank_violation.square() / rank_scale
        return variance_raw, rank_raw, view_var.mean().detach(), view_rank.detach()

    @torch.no_grad()
    def _legacy_firstvalid_margin_scale(self, margin_rms):
        """Original first-valid-pair updater, recovered from patch history.

        Call only after a nonempty cross-group mutual-nearest graph exists.
        The updates buffer is diagnostic only; the original ready flag is
        the sole condition deciding whether the scale changes.
        """
        if not bool(self.intraorth_support_margin_scale_ready.item()):
            self.intraorth_support_margin_scale.copy_(
                margin_rms.detach().clamp_min(1e-3))
            self.intraorth_support_margin_scale_ready.fill_(True)
            self.intraorth_support_margin_scale_updates.fill_(1)
        return self.intraorth_support_margin_scale.detach()

    @torch.no_grad()
    def finalize_offline_margin_scale(self):
        """Freeze a robust margin scale measured before optimizer updates."""
        values = [value.detach().float().cpu().reshape(-1)
                  for value in self._offline_margin_scale_values]
        values = [value[torch.isfinite(value)] for value in values]
        values = [value for value in values if value.numel() > 0]
        if values:
            # Pool only batches that actually produced an IntraOrth pair.  Each
            # entry is that batch's centred margin RMS; an RMS over valid
            # batches avoids empty/one-group batches biasing the denominator.
            batch_rms = torch.cat(values)
            scale = batch_rms.square().mean().sqrt().to(
                device=self.intraorth_support_margin_scale.device,
                dtype=self.intraorth_support_margin_scale.dtype)
            self.intraorth_support_margin_scale.copy_(scale)
        self.intraorth_support_margin_scale_updates.fill_(len(values))
        self.intraorth_support_margin_scale_ready.fill_(True)
        self._offline_margin_scale_values = []
        self._offline_margin_scale_calibrating = False
        return self.intraorth_support_margin_scale.detach()

    @staticmethod
    def _proposal_delta_intraorth_loss(features, residuals, instance_ids,
                                 normalize_global_delta=False):
        """Penalize fine-class leakage in proposal variation only.

        Each positive RoI is paired with the GT instance to which the RCNN
        sampler assigned it.  The detached mean embedding of that instance is
        its semantic center.  Therefore this loss leaves the instance's
        vehicle and fine-detail representation available to the detector, and
        only discourages *proposal-to-proposal* deviations in the matched
        fine-class residual direction.  Singleton instances have zero loss.
        """
        if features.numel() == 0:
            return features.sum() * 0.0, 0, features.new_zeros(())

        _, inverse = torch.unique(instance_ids, sorted=True,
                                  return_inverse=True)
        num_instances = int(inverse.max().item()) + 1
        counts = features.new_zeros(num_instances)
        counts.index_add_(0, inverse, torch.ones_like(inverse,
                                                       dtype=features.dtype))
        centers = features.new_zeros(num_instances, features.size(-1))
        centers.index_add_(0, inverse, features)
        centers = centers / counts.clamp_min(1.0).unsqueeze(-1)

        # The center is a target, not an additional coupled optimisation
        # variable.  This makes the term explicitly regularize proposal noise
        # instead of translating the whole instance representation.
        delta = features - centers.detach()[inverse]
        # Use one detached batch-wide RMS only when requested.  Unlike
        # per-proposal normalization, this does not amplify singleton/noisy
        # deltas relative to well-localized objects; it only gives the entire
        # proposal-variation objective a stable physical scale.
        delta_rms = delta.pow(2).sum(dim=-1).mean().sqrt()
        if normalize_global_delta:
            delta_for_intraorth = delta / delta_rms.detach().clamp_min(1e-6)
        else:
            delta_for_intraorth = delta
        projection = (delta_for_intraorth * residuals).sum(dim=-1)
        group_losses = []
        for group_id in range(num_instances):
            mask = inverse == group_id
            if int(mask.sum().item()) > 1:
                group_losses.append(projection[mask].pow(2).mean())
        if not group_losses:
            return (features.sum() * 0.0, 0,
                    delta.norm(dim=-1).mean().detach(), delta_rms.detach())
        return (torch.stack(group_losses).mean(), len(group_losses),
                delta.norm(dim=-1).mean().detach(), delta_rms.detach())

    @force_fp32(apply_to=('gt_main_embedding_list',
                          'gt_fine_embedding_list',
                          'gt_intraorth_embedding_list'))
    def loss_visual_three_branch_gt(self, gt_main_embedding_list,
                                    gt_fine_embedding_list, gt_domains,
                                    gt_bboxes, gt_intraorth_embedding_list=None,
                                    gt_nuisance_domains=None):
        """Run visual CON/IntraOrth on exactly one RoIAlign feature per GT box.

        The detector's normal RCNN loss remains proposal based.  This helper
        changes only the observation used to estimate common/specific
        statistics, eliminating the otherwise variable number of overlapping
        proposals per object.  It deliberately reuses the same conditioned
        loss implementation as the proposal path so baseline, CON-only and
        CON+IntraOrth differ only by their two established coefficients.
        """
        if (not self.use_visual_three_branch or
                gt_main_embedding_list is None or
                gt_fine_embedding_list is None or gt_domains is None):
            ref = (self.fc_cls.weight if gt_main_embedding_list is None else
                   next((item for item in gt_main_embedding_list
                         if item is not None), self.fc_cls.weight))
            zero = ref.sum() * 0.0
            return dict(loss_visual_vehicle=zero, loss_visual_fine=zero,
                        loss_dosl_con=zero, loss_dosl_intraorth=zero)
        labels, assigned = [], []
        for domains in gt_domains:
            count = int(torch.as_tensor(domains).numel())
            labels.append(torch.zeros(count, dtype=torch.long))
            assigned.append(torch.arange(count, dtype=torch.long))
        return self.loss_visual_three_branch(
            gt_main_embedding_list, None, gt_fine_embedding_list, None,
            labels, assigned, gt_domains, None,
            pos_gt_bboxes_list=gt_bboxes,
            intraorth_embedding_list=gt_intraorth_embedding_list,
            gt_nuisance_domains=gt_nuisance_domains)

    @force_fp32(apply_to=('gt_embedding_list',))
    def loss_dosl_gt(self, gt_embedding_list, gt_domains, dosl_text_anchors):
        """DoSL on one exact RoIAlign observation per labelled object.

        Standard proposal-level DoSL sees many IoU>=0.5 crops of an object.
        Those crops contain variable foreground ratios and FPN levels, so
        their channel statistics are not a valid object-style factor.  This
        path supplies CON/IntraOrth with the annotation-aligned object feature
        itself, retaining the same text geometry and loss coefficients.
        """
        if (not self.use_dosl or gt_embedding_list is None or
                gt_domains is None or dosl_text_anchors is None):
            return dict()
        features, domains = [], []
        for image_id, embedding in enumerate(gt_embedding_list):
            if embedding is None or embedding.numel() == 0:
                continue
            if image_id >= len(gt_domains):
                continue
            domain = torch.as_tensor(gt_domains[image_id],
                                     device=embedding.device,
                                     dtype=torch.long).view(-1)
            count = min(int(embedding.size(0)), int(domain.numel()))
            if count > 0:
                features.append(embedding[:count])
                domains.append(domain[:count])
        if not features:
            reference = (gt_embedding_list[0].sum() if gt_embedding_list
                         else self.logit_scale.sum())
            zero = reference * 0.0
            return dict(loss_dosl_common_cls=zero, loss_dosl_con=zero,
                        loss_dosl_intraorth=zero, loss_dosl_individual=zero)

        raw_common = torch.cat(features, dim=0).float()
        f_common = F.normalize(raw_common, dim=-1, eps=1e-6)
        assigned_domains = torch.cat(domains)
        group_map = dosl_text_anchors.get('domain_group_map', None)
        if group_map is not None:
            group_map = torch.as_tensor(group_map, device=f_common.device,
                                        dtype=torch.long)
            assigned_domains = group_map[assigned_domains.clamp(
                min=0, max=group_map.numel() - 1)]
        f_s = F.normalize(dosl_text_anchors['generic'].to(f_common.device),
                          dim=0, eps=1e-6)
        domain = F.normalize(dosl_text_anchors['domain'].to(f_common.device),
                             dim=-1, eps=1e-6)
        domain_residual = F.normalize(
            dosl_text_anchors['domain_residual'].to(f_common.device),
            dim=-1, eps=1e-6)
        assigned_domains = assigned_domains.clamp(
            min=0, max=domain_residual.size(0) - 1)

        # The GT-aligned helper above is intentionally kept separate from the
        # ordinary proposal path.  It cannot see proposal assignment/quality
        # metadata and therefore must not contain a mode that depends on
        # ``assigned_instances`` or ``con_embedding``.
        sim_generic = (f_common * f_s.unsqueeze(0)).sum(dim=-1)
        if self.dosl_con_mode == 'axis_linear':
            loss_con = _AxisOnlyVehicleCon.apply(
                raw_common, f_s, self.dosl_con_margin, True)
        elif self.dosl_con_mode == 'axis_hinge':
            loss_con = _AxisOnlyVehicleCon.apply(
                raw_common, f_s, self.dosl_con_margin, False)
        elif self.dosl_con_mode == 'linear':
            loss_con = (1.0 - sim_generic).mean()
        else:
            target_sim = 1.0 - float(self.dosl_con_margin)
            loss_con = F.relu(target_sim - sim_generic).pow(2).mean()

        if self.dosl_intraorth_mode == 'mean_residual':
            shared_residual = F.normalize(domain_residual.mean(dim=0), dim=0,
                                          eps=1e-6)
            f_noncommon = f_common - (f_common * f_s.unsqueeze(0)).sum(
                dim=-1, keepdim=True) * f_s.unsqueeze(0)
            f_noncommon = F.normalize(f_noncommon, dim=-1, eps=1e-6)
            projection = (f_noncommon * shared_residual.unsqueeze(0)).sum(dim=-1)
            loss_intraorth = projection.pow(2).mean()
        else:
            # GT-RoI source is introduced only for the validated
            # mean-residual geometry; retain a safe zero for other legacy
            # IntraOrth modes rather than silently changing their definition.
            loss_intraorth = f_common.sum() * 0.0

        scale = self._dosl_scale()
        losses = dict(
            loss_dosl_common_cls=f_common.sum() * 0.0,
            loss_dosl_con=loss_con * self.dosl_lambda_con * scale,
            loss_dosl_intraorth=loss_intraorth * self.dosl_lambda_intraorth * scale,
            loss_dosl_individual=f_common.sum() * 0.0,
            dosl_intraorth_raw=loss_intraorth.detach(),
            dosl_gt_count=torch.tensor(float(f_common.size(0)),
                                       device=f_common.device),
            intraorth_label_hit_rate=(
                (f_common @ domain.t()).argmax(dim=-1) == assigned_domains
            ).float().mean().detach())
        return losses

    @force_fp32(apply_to=('main_embedding_list', 'vehicle_embedding_list',
                          'fine_embedding_list'))
    def _visual_condition_ids(self, boxes):
        """Map GT boxes to FPN-scale × aspect condition cells."""
        if boxes is None or boxes.numel() == 0:
            return torch.empty((0,), dtype=torch.long,
                               device=self.fc_cls.weight.device)
        widths = (boxes[:, 2] - boxes[:, 0]).clamp_min(1.0)
        heights = (boxes[:, 3] - boxes[:, 1]).clamp_min(1.0)
        scale = (widths * heights).sqrt()
        # Mirrors the four RoI/FPN scales: 56, 112, 224 and 448 pixels.
        level = torch.floor(torch.log2(scale / 56.0)).long().clamp(0, 3)
        aspect = widths / heights
        aspect_bin = torch.zeros_like(level)
        for threshold in self.visual_condition_aspect_bins:
            aspect_bin += (aspect > threshold).long()
        return level * (len(self.visual_condition_aspect_bins) + 1) + aspect_bin

    def _delta_hard_intraorth_basis(self, device, dtype, dosl_text_anchors=None):
        """Return the fine-discriminant subspace of the visual classifier.

        With ``G`` observed fine groups, only ``G - 1`` centred logit
        directions can encode their differences.  Taking their QR basis is
        therefore dimension-free: its rank follows from the labels rather
        than a hand-chosen bottleneck size.  The basis is detached because it
        defines the current coordinate split; the fine CE, not a degeneracy
        in QR, learns the fine classifier weights.
        """
        if self.fc_fine_cls is None:
            return None
        weights = self.fc_fine_cls.weight.detach().float()
        groups = min(int(weights.size(0)), self.visual_three_branch_num_domains)
        if groups < 2:
            return None
        centred = weights[:groups] - weights[:groups].mean(0, keepdim=True)
        # A fine-class direction which changes the frozen vehicle/background
        # text score is not a nuisance direction: removing it from the
        # detector would directly weaken its only semantic decision.  Define
        # specificity exclusively in the text-score-neutral complement.  The
        # two-dimensional span is fixed by the existing prompts, not tuned.
        if (dosl_text_anchors is not None and
                'generic' in dosl_text_anchors and
                'background' in dosl_text_anchors):
            text_plane = torch.stack((
                F.normalize(dosl_text_anchors['generic'].to(weights.device,
                                                              dtype=weights.dtype),
                            dim=0, eps=1e-6),
                F.normalize(dosl_text_anchors['background'].to(weights.device,
                                                                 dtype=weights.dtype),
                            dim=0, eps=1e-6)), dim=1)
            text_basis = torch.linalg.qr(text_plane, mode='reduced').Q
            centred = centred - (centred @ text_basis) @ text_basis.t()
        basis = torch.linalg.qr(centred.t(), mode='reduced').Q[:, :groups - 1]
        return basis.to(device=device, dtype=dtype)

    def _delta_hard_intraorth_reference(self, x_cls):
        """Frozen initial semantic-head output on the current RoI activation.

        The anchor contains no gradient path.  It preserves the checkpoint's
        CLIP-aligned vehicle evidence while allowing detector adaptation to
        enter only the explicitly common complement below.
        """
        if not bool(self.visual_delta_hard_intraorth_ref_ready.item()):
            with torch.no_grad():
                self.visual_intraorth_delta_ref_weight.copy_(self.fc_cls.weight)
                if (self.visual_intraorth_delta_ref_bias is not None and
                        self.fc_cls.bias is not None):
                    self.visual_intraorth_delta_ref_bias.copy_(self.fc_cls.bias)
                self.visual_delta_hard_intraorth_ref_ready.fill_(True)
        return F.linear(x_cls.detach(), self.visual_intraorth_delta_ref_weight,
                        self.visual_intraorth_delta_ref_bias)

    @force_fp32(apply_to=('main_embedding_list', 'fine_embedding_list',
                          'delta_common_embedding_list'))
    def _loss_visual_delta_hard_intraorth(
            self, main_embedding_list, fine_embedding_list,
            delta_common_embedding_list, labels, pos_assigned_gt_inds_list,
            gt_domains):
        """CON on group-shared adaptation, with an exact fine/common split.

        ``main`` is the detector embedding ``h0 + delta_common`` and ``fine``
        is ``delta_specific``.  The forward decomposition makes their update
        components orthogonal by construction.  Consequently IntraOrth no longer
        removes vehicle geometry merely because it is predictive of one
        observed group; it can only allocate *new* fine-specific adaptation.
        """
        ref = next((item for item in main_embedding_list if item is not None),
                   self.fc_cls.weight)
        zero = ref.sum() * 0.0
        losses = dict(loss_visual_vehicle=zero, loss_visual_fine=zero,
                      loss_dosl_con=zero, loss_dosl_intraorth=zero,
                      visual_con_raw=zero.detach(), visual_intraorth_raw=zero.detach(),
                      visual_con_group_count=zero.detach(),
                      visual_intraorth_class_count=zero.detach())
        if fine_embedding_list is None or delta_common_embedding_list is None or \
                gt_domains is None or self.fc_fine_cls is None:
            return losses

        common_pos, fine_pos, domains_pos = [], [], []
        for image_id, main in enumerate(main_embedding_list):
            fine = (fine_embedding_list[image_id]
                    if image_id < len(fine_embedding_list) else None)
            common = (delta_common_embedding_list[image_id]
                      if image_id < len(delta_common_embedding_list) else None)
            if (main is None or fine is None or common is None or
                    image_id >= len(pos_assigned_gt_inds_list) or
                    image_id >= len(gt_domains)):
                continue
            assigned = torch.as_tensor(pos_assigned_gt_inds_list[image_id],
                                       device=main.device, dtype=torch.long).view(-1)
            source_domains = torch.as_tensor(gt_domains[image_id],
                                             device=main.device,
                                             dtype=torch.long).view(-1)
            count = min(main.size(0), fine.size(0), common.size(0),
                        assigned.numel())
            if count == 0 or source_domains.numel() == 0:
                continue
            assigned = assigned[:count].clamp(0, source_domains.numel() - 1)
            domains = source_domains[assigned]
            if self.visual_three_branch_domain_group_map:
                group_map = torch.as_tensor(
                    self.visual_three_branch_domain_group_map,
                    device=main.device, dtype=torch.long)
                mapped = domains.new_full(domains.shape, -1)
                valid_source = (domains >= 0) & (domains < group_map.numel())
                mapped[valid_source] = group_map[domains[valid_source]]
                domains = mapped
            valid = ((domains >= 0) &
                     (domains < self.visual_three_branch_num_domains))
            if valid.any():
                common_pos.append(common[:count][valid])
                fine_pos.append(fine[:count][valid])
                domains_pos.append(domains[valid])

        if not common_pos:
            return losses
        common = torch.cat(common_pos)
        fine = torch.cat(fine_pos)
        domains = torch.cat(domains_pos)
        group_weights = torch.ones(self.visual_three_branch_num_domains,
                                   device=common.device, dtype=common.dtype)

        # The specific classifier is trained only on the specific update.
        # Its CE gradient lies in the centred fine-logit span; vehicle CE and
        # CON use its orthogonal complement in the detector path.
        fine_logits = self.fc_fine_cls(fine.float())
        losses['loss_visual_fine'] = F.cross_entropy(
            fine_logits, domains, weight=group_weights.float()) * \
            self.visual_three_branch_aux_weight

        current = {
            int(group): common[domains == int(group)].mean(0)
            for group in domains.unique(sorted=True).tolist()
        }
        con_terms = []
        for group, source in current.items():
            targets = [value.detach() for other, value in current.items()
                       if other != group]
            if not targets:
                continue
            target = torch.stack(targets).mean(0)
            source = F.normalize(source, dim=0, eps=1e-6)
            target = F.normalize(target, dim=0, eps=1e-6)
            con_terms.append(1.0 - (source * target).sum())
        con_raw = torch.stack(con_terms).mean() if con_terms else zero

        # This diagnostic is a real residual, not an unweighted placeholder:
        # numerical error is the only source because the QR projector makes
        # common and specific updates exactly orthogonal analytically.
        intraorth_raw = (common * fine).sum(dim=-1).square().mean()
        losses['loss_dosl_con'] = con_raw * self.dosl_lambda_con * self._dosl_scale()
        losses['loss_dosl_intraorth'] = intraorth_raw * self.dosl_lambda_intraorth * self._dosl_scale()
        losses['visual_con_raw'] = con_raw.detach()
        losses['visual_intraorth_raw'] = intraorth_raw.detach()
        losses['visual_con_group_count'] = common.new_tensor(float(len(con_terms)))
        losses['visual_intraorth_class_count'] = common.new_tensor(float(domains.unique().numel()))
        return losses

    def _loss_visual_three_branch_conditioned(
            self, main_embedding_list, fine_embedding_list, cls_score_list,
            labels, pos_assigned_gt_inds_list, gt_domains,
            pos_gt_bboxes_list, intraorth_embedding_list=None,
            dosl_text_anchors=None, gt_nuisance_domains=None):
        """Conditioned main-space CON/IntraOrth for the visual three-branch mode.

        A global car/truck centre conflates vehicle identity with scale and
        shape.  Here each target is formed only from another fine group under
        the same RoI condition.  Both the residual and the constrained
        feature are main ``fc_cls`` embeddings, so their dot product has a
        defined coordinate-system meaning.
        """
        ref = next((item for item in main_embedding_list if item is not None),
                   self.fc_cls.weight)
        zero = ref.sum() * 0.0
        losses = dict(loss_visual_vehicle=zero, loss_visual_fine=zero,
                      loss_dosl_con=zero, loss_dosl_intraorth=zero)
        if fine_embedding_list is None or gt_domains is None:
            return losses
        group_weights = (torch.as_tensor(
            self.visual_group_loss_weights, device=ref.device,
            dtype=torch.float32) if self.visual_group_loss_weights else
            torch.ones(self.visual_three_branch_num_domains, device=ref.device))
        main_pos, intraorth_pos, fine_pos, domain_pos, condition_pos = [], [], [], [], []
        nuisance_pos = []
        for image_id, main in enumerate(main_embedding_list):
            fine = fine_embedding_list[image_id]
            intraorth = (intraorth_embedding_list[image_id]
                   if intraorth_embedding_list is not None and
                   image_id < len(intraorth_embedding_list) else main)
            if (main is None or intraorth is None or fine is None or main.numel() == 0 or
                    image_id >= len(labels) or image_id >= len(gt_domains) or
                    image_id >= len(pos_assigned_gt_inds_list) or
                    image_id >= len(pos_gt_bboxes_list)):
                continue
            image_labels = torch.as_tensor(labels[image_id], device=main.device,
                                           dtype=torch.long).view(-1)
            count = min(main.size(0), intraorth.size(0), fine.size(0),
                        image_labels.numel())
            assigned = torch.as_tensor(pos_assigned_gt_inds_list[image_id],
                                       device=main.device,
                                       dtype=torch.long).view(-1)
            pos_count = min(count, assigned.numel())
            if pos_count == 0:
                continue
            domains = torch.as_tensor(gt_domains[image_id], device=main.device,
                                      dtype=torch.long).view(-1)
            boxes = torch.as_tensor(pos_gt_bboxes_list[image_id],
                                    device=main.device, dtype=main.dtype).view(-1, 4)
            pos_count = min(pos_count, boxes.size(0))
            if domains.numel() == 0 or pos_count == 0:
                continue
            fine_domains = domains[assigned[:pos_count].clamp(
                min=0, max=domains.numel() - 1)]
            if self.visual_three_branch_domain_group_map:
                group_map = torch.as_tensor(
                    self.visual_three_branch_domain_group_map,
                    device=main.device, dtype=torch.long)
                mapped = fine_domains.new_full(fine_domains.shape, -1)
                valid_domain = ((fine_domains >= 0) &
                                (fine_domains < group_map.numel()))
                if valid_domain.any():
                    mapped[valid_domain] = group_map[fine_domains[valid_domain]]
                fine_domains = mapped
            valid = ((fine_domains >= 0) &
                     (fine_domains < self.visual_three_branch_num_domains))
            if not valid.any():
                continue
            main_pos.append(main[:pos_count][valid])
            intraorth_pos.append(intraorth[:pos_count][valid])
            fine_pos.append(fine[:pos_count][valid])
            domain_pos.append(fine_domains[valid])
            condition_pos.append(self._visual_condition_ids(
                boxes[:pos_count])[valid])
            if (gt_nuisance_domains is not None and
                    image_id < len(gt_nuisance_domains)):
                nuisance = torch.as_tensor(
                    gt_nuisance_domains[image_id], device=main.device,
                    dtype=torch.long).view(-1)
                if nuisance.numel() > 0:
                    nuisance = nuisance[assigned[:pos_count].clamp(
                        min=0, max=nuisance.numel() - 1)]
                    nuisance_pos.append(nuisance[valid])
                else:
                    nuisance_pos.append(fine_domains[valid].new_full(
                        (int(valid.sum().item()),), -1))
            else:
                nuisance_pos.append(fine_domains[valid].new_full(
                    (int(valid.sum().item()),), -1))

        if not main_pos:
            return losses
        fm = F.normalize(torch.cat(main_pos), dim=-1, eps=1e-6)
        fo = torch.cat(intraorth_pos)
        if not self.visual_intraorth_delta_crosscorr:
            fo = F.normalize(fo, dim=-1, eps=1e-6)
        if (self.visual_intraorth_text_nullspace and
                dosl_text_anchors is not None and
                'generic' in dosl_text_anchors and
                'background' in dosl_text_anchors):
            # ``fo`` is already L2-normalised.  Removing the frozen text
            # span therefore makes every IntraOrth infinitesimal update orthogonal
            # to both vehicle and background prompt directions.  It cannot
            # directly lower their cosine-logit difference; only the
            # score-neutral semantic complement is decorrelated.
            text_plane = torch.stack((
                F.normalize(dosl_text_anchors['generic'].to(fo.device),
                            dim=0, eps=1e-6),
                F.normalize(dosl_text_anchors['background'].to(fo.device),
                            dim=0, eps=1e-6)), dim=1)
            text_basis = torch.linalg.qr(text_plane, mode='reduced').Q.detach().to(
                dtype=fo.dtype)
            fo = fo - (fo @ text_basis) @ text_basis.t()
        fq = F.normalize(torch.cat(fine_pos), dim=-1, eps=1e-6)
        domains = torch.cat(domain_pos)
        conditions = torch.cat(condition_pos)
        nuisance_domains = (torch.cat(nuisance_pos)
                            if nuisance_pos else
                            domains.new_full(domains.shape, -1))
        # ``loss_dosl`` is force-fp32 only for its legacy first argument;
        # the explicitly supplied fine branch can therefore still arrive as
        # fp16 under the global AMP hook.  Keep the auxiliary classifier and
        # its cross entropy in fp32, matching the detector loss convention.
        fine_logits = self.fc_fine_cls(fq.float())
        losses['loss_visual_fine'] = (
            F.cross_entropy(fine_logits, domains, weight=group_weights) *
            self.visual_three_branch_aux_weight)

        # One prototype per (fine group, object condition).  ``fm`` is the
        # detector semantic embedding and ``fq`` is the explicitly
        # supervised fine branch.  The reduction happens before either CON
        # or IntraOrth: object pose/edge/localisation variation must not be treated
        # as a fine-class nuisance merely because it is present in one RoI.
        current = {}
        current_intraorth = {}
        current_fine = {}
        for group in domains.unique(sorted=True).tolist():
            for condition in conditions[domains == int(group)].unique(
                    sorted=True).tolist():
                mask = ((domains == int(group)) &
                        (conditions == int(condition)))
                current[(int(group), int(condition))] = F.normalize(
                    fm[mask].mean(0), dim=0, eps=1e-6)
                current_intraorth[(int(group), int(condition))] = F.normalize(
                    fo[mask].mean(0), dim=0, eps=1e-6)
                current_fine[(int(group), int(condition))] = F.normalize(
                    fq[mask].mean(0), dim=0, eps=1e-6)

        # The batch sampler contributes one image per fine group.  It is
        # therefore invalid to estimate a group-conditioned angle effect
        # from only the current four images.  Retain one live centre for each
        # observed (group, angle) cell and use detached cumulative centres
        # for the missing cells below.
        current_angle_groups = {}
        current_angle_cells = {}
        if self.visual_angle_score_intraorth and self.visual_nuisance_domain_values:
            current_angle_groups = {
                int(group): F.normalize(fm[domains == int(group)].mean(0),
                                        dim=0, eps=1e-6)
                for group in domains.unique(sorted=True).tolist()
            }
            valid_angle_values = nuisance_domains >= 0
            for group in domains[valid_angle_values].unique(sorted=True).tolist():
                group_mask = ((domains == int(group)) & valid_angle_values)
                for raw_angle in nuisance_domains[group_mask].unique(
                        sorted=True).tolist():
                    angle_index = self._visual_nuisance_domain_to_index.get(
                        int(raw_angle), None)
                    if angle_index is None:
                        continue
                    cell_mask = group_mask & (nuisance_domains == int(raw_angle))
                    current_angle_cells[(int(group), angle_index)] = F.normalize(
                        fm[cell_mask].mean(0), dim=0, eps=1e-6)

        def history(group, condition):
            if self.visual_cond_proto_count[group, condition] <= 0:
                return None
            return F.normalize(
                self.visual_cond_proto_sum[group, condition] /
                self.visual_cond_proto_count[group, condition].clamp_min(1.0),
                dim=0, eps=1e-6).detach()

        def fine_history(group, condition):
            if self.visual_cond_fine_proto_count[group, condition] <= 0:
                return None
            return F.normalize(
                self.visual_cond_fine_proto_sum[group, condition] /
                self.visual_cond_fine_proto_count[group, condition].clamp_min(1.0),
                dim=0, eps=1e-6).detach()

        con_terms, intraorth_terms = [], []
        for (group, condition), source in current.items():
            other_centres = []
            for other in range(self.visual_three_branch_num_domains):
                if other == group:
                    continue
                if (other, condition) in current:
                    other_centres.append(current[(other, condition)].detach())
                else:
                    previous = history(other, condition)
                    if previous is not None:
                        other_centres.append(previous)
            if not other_centres:
                continue
            common = F.normalize(torch.stack(other_centres).mean(0), dim=0,
                                 eps=1e-6).detach()
            con_terms.append((group, 1.0 - (source * common).sum()))

        if self.visual_angle_score_intraorth:
            # Conditional score-orthogonality.  For a vehicle group g, the
            # angle cell deviation c[g,a]-mean_g is an acquisition residual,
            # not a subtype residual.  Averaging it across g first removes
            # the fine-class mixture.  IntraOrth then makes that *shared* residual
            # orthogonal to the frozen vehicle-vs-background score axis.  It
            # does not penalise a group centre, a group residual, or an angle
            # residual's norm.
            if (dosl_text_anchors is not None and
                    'generic' in dosl_text_anchors and
                    'background' in dosl_text_anchors and
                    current_angle_cells):
                vehicle_axis = F.normalize(
                    F.normalize(dosl_text_anchors['generic'].to(fm.device),
                                dim=0, eps=1e-6) -
                    F.normalize(dosl_text_anchors['background'].to(fm.device),
                                dim=0, eps=1e-6), dim=0, eps=1e-6).detach()
                active_angle_indices = sorted({
                    angle for _, angle in current_angle_cells.keys()})
                for angle_index in active_angle_indices:
                    conditioned_residuals = []
                    for group in range(self.visual_three_branch_num_domains):
                        current_cell = current_angle_cells.get(
                            (group, angle_index))
                        if current_cell is not None:
                            cell = current_cell
                        elif self.visual_angle_cell_proto_count[group,
                                                                angle_index] > 0:
                            cell = F.normalize(
                                self.visual_angle_cell_proto_sum[group,
                                                                 angle_index] /
                                self.visual_angle_cell_proto_count[group,
                                                                   angle_index].clamp_min(1.0),
                                dim=0, eps=1e-6).detach()
                        else:
                            continue
                        if self.visual_angle_group_proto_count[group] <= 0:
                            # A current-only group mean would make its first
                            # cell residual zero and create a biased estimate.
                            continue
                        group_mean = F.normalize(
                            self.visual_angle_group_proto_sum[group] /
                            self.visual_angle_group_proto_count[group].clamp_min(1.0),
                            dim=0, eps=1e-6).detach()
                        conditioned_residuals.append(cell - group_mean)
                    if len(conditioned_residuals) >= 2:
                        shared_angle_residual = torch.stack(
                            conditioned_residuals).mean(0)
                        intraorth_terms.append((-1, (
                            shared_angle_residual * vehicle_axis).sum().square()))
        elif self.visual_angle_crosscov_intraorth:
            # Conditional correlation between true vehicle semantics and a
            # *real* acquisition nuisance.  ``r_group`` is detached: IntraOrth
            # may remove angle-dependent leakage but cannot erase the group
            # structure (size, outline, local parts) needed by detection.
            # A zero angle residual is a valid invariant solution; a zero
            # fine residual is not an IntraOrth update path.
            valid_angle = nuisance_domains >= 0
            active_groups = domains[valid_angle].unique(sorted=True)
            active_angles = nuisance_domains[valid_angle].unique(sorted=True)
            if active_groups.numel() >= 2 and active_angles.numel() >= 2:
                sem = fm[valid_angle]
                fine_ids = domains[valid_angle]
                angle_ids = nuisance_domains[valid_angle]
                global_mean = sem.mean(dim=0, keepdim=True)
                group_residuals = []
                for group in active_groups.tolist():
                    group_mean = sem[fine_ids == int(group)].mean(dim=0,
                                                                    keepdim=True)
                    group_residuals.append(F.normalize(
                        group_mean - global_mean, dim=-1, eps=1e-6)[0].detach())
                angle_residuals = []
                for angle in active_angles.tolist():
                    angle_mean = sem[angle_ids == int(angle)].mean(dim=0,
                                                                     keepdim=True)
                    angle_residuals.append(F.normalize(
                        angle_mean - global_mean, dim=-1, eps=1e-6)[0])
                group_matrix = torch.stack(group_residuals)
                angle_matrix = torch.stack(angle_residuals)
                # RV coefficient: a normalised squared cross-covariance.
                # Unlike ``D * mean(dot^2)``, it remains in [0, 1] for a
                # four-by-four batch of group/angle centres; the latter can
                # spuriously reach O(D) when the same few RoIs form both
                # means.  This normalisation is fully data-defined, adds no
                # coefficient, and keeps the established IntraOrth weight on the
                # same scale as the detector objective.
                cross = group_matrix.matmul(angle_matrix.t())
                group_gram = group_matrix.matmul(group_matrix.t())
                angle_gram = angle_matrix.matmul(angle_matrix.t())
                denominator = (group_gram.square().sum() *
                               angle_gram.square().sum()).sqrt().clamp_min(1e-6)
                intraorth_terms.append((-1, cross.square().sum() / denominator))
        elif self.visual_intraorth_fine_crosscorr:
            # Conditional *group-prototype* cross correlation.  The previous
            # version measured covariance among individual RoIs within one
            # (group, condition) cell.  Such a cell often has one/two RoIs;
            # consequently the loss was either identically zero or was
            # dominated by pose, crop and localisation noise.  Here rows are
            # fine groups, so the only remaining variation is precisely the
            # labelled group-dependent one that IntraOrth is intended to separate.
            #
            # Fine prototypes are detached.  Fine CE therefore has to retain
            # class information in ``fq``; IntraOrth cannot win by merely rotating
            # or collapsing the auxiliary branch.  Its non-zero gradient acts
            # on the detector semantic matrix through ``fm``.
            for condition in range(self.visual_condition_count):
                main_centres, fine_centres = [], []
                for group in range(self.visual_three_branch_num_domains):
                    main = current_intraorth.get((group, condition),
                                           history(group, condition))
                    fine = current_fine.get((group, condition),
                                            fine_history(group, condition))
                    if main is None or fine is None:
                        continue
                    main_centres.append(main)
                    fine_centres.append(fine.detach())
                if len(main_centres) < 2:
                    continue
                main_matrix = torch.stack(main_centres)
                fine_matrix = torch.stack(fine_centres)
                main_centered = main_matrix - main_matrix.mean(0, keepdim=True)
                fine_centered = fine_matrix - fine_matrix.mean(0, keepdim=True)
                n = float(len(main_centres) - 1)
                # Delta features are exactly zero at initialisation.  Compute
                # the energy-normalised statistic in fp32: fp16's smallest
                # normal denominator would otherwise underflow before the
                # clamp and turn the intended zero loss into NaN.
                main_centered_fp32 = main_centered.float()
                fine_centered_fp32 = fine_centered.float()
                cross_cov = main_centered_fp32.t().matmul(
                    fine_centered_fp32) / n
                main_energy = main_centered_fp32.square().sum() / n
                fine_energy = fine_centered_fp32.square().sum() / n
                # Normalised squared Frobenius cross covariance is invariant
                # to independent rotations of the main and fine coordinate
                # systems and has a data-defined, bounded scale.  It adds no
                # tunable temperature, margin or gate.
                intraorth_terms.append((
                    -1,
                    cross_cov.square().sum() /
                    (main_energy * fine_energy).detach().clamp_min(1e-8)))
        else:
            # Retain legacy variants for old, explicit ablations only.  New
            # configs use the group-prototype branch above.
            for (group, condition), source in current.items():
                mask = ((domains == group) & (conditions == condition))
                if self.visual_intraorth_on_fine_branch:
                    fine_centre = F.normalize(fq[mask].mean(0), dim=0,
                                              eps=1e-6)
                    other = []
                    for other_group in range(self.visual_three_branch_num_domains):
                        if other_group == group:
                            continue
                        candidate = current.get((other_group, condition),
                                                history(other_group, condition))
                        if candidate is not None:
                            other.append(candidate.detach())
                    if other:
                        common = F.normalize(torch.stack(other).mean(0), dim=0,
                                             eps=1e-6)
                        intraorth_terms.append((group,
                                          (fine_centre * common).sum().square()))
                else:
                    previous = history(group, condition)
                    other = []
                    for other_group in range(self.visual_three_branch_num_domains):
                        if other_group == group:
                            continue
                        candidate = current.get((other_group, condition),
                                                history(other_group, condition))
                        if candidate is not None:
                            other.append(candidate.detach())
                    if not other:
                        continue
                    common = F.normalize(torch.stack(other).mean(0), dim=0,
                                         eps=1e-6).detach()
                    prototype = source.detach() if previous is None else F.normalize(
                        0.5 * (source.detach() + previous), dim=0, eps=1e-6)
                    residual = prototype - (prototype * common).sum() * common
                    if residual.norm() > 1e-6:
                        residual = F.normalize(residual, dim=0, eps=1e-6).detach()
                        projection = (fm[mask] * residual.unsqueeze(0)).sum(dim=-1)
                        intraorth_value = (projection.mean().square()
                                     if self.visual_intraorth_center_only else
                                     projection.square().mean())
                        intraorth_terms.append((group, intraorth_value))

        def balanced_mean(entries):
            if not entries:
                return zero
            # Prototype cross-covariance has one term per condition rather
            # than per class.  It is already class-balanced by construction;
            # a synthetic group id would otherwise index group_weights[-1].
            if all(item[0] < 0 for item in entries):
                return torch.stack([item[1] for item in entries]).mean()
            entry_groups = torch.as_tensor([item[0] for item in entries],
                                           device=fm.device, dtype=torch.long)
            entry_values = torch.stack([item[1] for item in entries])
            weights = group_weights[entry_groups].to(entry_values.dtype)
            return (entry_values * weights).sum() / weights.sum().clamp_min(1e-6)

        con_raw = balanced_mean(con_terms)
        intraorth_raw = balanced_mean(intraorth_terms)
        scale = self._dosl_scale()
        losses['loss_dosl_con'] = con_raw * self.dosl_lambda_con * scale
        losses['loss_dosl_intraorth'] = intraorth_raw * self.dosl_lambda_intraorth * scale
        losses['visual_con_raw'] = con_raw.detach()
        losses['visual_intraorth_raw'] = intraorth_raw.detach()
        losses['visual_con_group_count'] = fm.new_tensor(float(len(con_terms)))
        losses['visual_intraorth_class_count'] = fm.new_tensor(float(len(intraorth_terms)))
        losses['visual_group_weight_mean'] = group_weights.mean().detach()
        losses['visual_condition_count'] = fm.new_tensor(
            float(len({condition for _, condition in current.keys()})))

        with torch.no_grad():
            for (group, condition), centre in current.items():
                self.visual_cond_proto_sum[group, condition] += centre.detach()
                self.visual_cond_proto_count[group, condition] += 1.0
            for (group, condition), centre in current_fine.items():
                self.visual_cond_fine_proto_sum[group, condition] += centre.detach()
                self.visual_cond_fine_proto_count[group, condition] += 1.0
            if self.visual_angle_score_intraorth:
                for group, centre in current_angle_groups.items():
                    self.visual_angle_group_proto_sum[group] += centre.detach()
                    self.visual_angle_group_proto_count[group] += 1.0
                for (group, angle_index), centre in current_angle_cells.items():
                    self.visual_angle_cell_proto_sum[group, angle_index] += centre.detach()
                    self.visual_angle_cell_proto_count[group, angle_index] += 1.0
        return losses

    @force_fp32(apply_to=('intraorth_embedding_list',))
    def _loss_visual_adversarial_intraorth(
            self, main_embedding_list, fine_embedding_list, cls_score_list,
            labels, pos_assigned_gt_inds_list, gt_domains,
            pos_gt_bboxes_list, intraorth_embedding_list, dosl_text_anchors=None):
        """Conditional CON plus a PCGrad-safe fine-group adversary.

        The previous IntraOrth objectives modified or projected the detector's
        forward embedding.  Here the vehicle detector keeps exactly its
        ordinary embedding at training and inference.  A detached nuisance
        probe first learns which fine group is recoverable from it; a second
        view reverses only the feature gradient.  ``_FeaturePCGradSplit``
        removes the portion opposed to detector classification before it can
        reach the shared RoI/FPN/backbone representation.
        """
        # Preserve the established, condition-aware and class-balanced CON
        # calculation verbatim.  Its legacy IntraOrth value is overwritten below.
        if self.visual_conditioned_common:
            losses = self._loss_visual_three_branch_conditioned(
                main_embedding_list, fine_embedding_list, cls_score_list,
                labels, pos_assigned_gt_inds_list, gt_domains,
                pos_gt_bboxes_list or [], intraorth_embedding_list=intraorth_embedding_list,
                dosl_text_anchors=dosl_text_anchors)
        else:
            # The strict experiment always uses conditioned CON.  Retaining a
            # safe fallback keeps older configs executable without silently
            # applying the adversary to an undefined geometry.
            losses = dict()

        ref = next((item for item in intraorth_embedding_list or []
                    if item is not None), self.fc_cls.weight)
        zero = ref.sum() * 0.0
        if self.fc_visual_adv_cls is None or intraorth_embedding_list is None or \
                gt_domains is None:
            losses['loss_dosl_intraorth'] = zero
            losses['visual_intraorth_raw'] = zero.detach()
            losses['visual_intraorth_class_count'] = zero.detach()
            return losses

        feature_pos, domain_pos = [], []
        for image_id, embedding in enumerate(intraorth_embedding_list):
            if (embedding is None or image_id >= len(pos_assigned_gt_inds_list)
                    or image_id >= len(gt_domains)):
                continue
            assigned = torch.as_tensor(pos_assigned_gt_inds_list[image_id],
                                       device=embedding.device,
                                       dtype=torch.long).view(-1)
            source_domains = torch.as_tensor(gt_domains[image_id],
                                             device=embedding.device,
                                             dtype=torch.long).view(-1)
            count = min(embedding.size(0), assigned.numel())
            if count == 0 or source_domains.numel() == 0:
                continue
            domains = source_domains[assigned[:count].clamp(
                min=0, max=source_domains.numel() - 1)]
            if self.visual_three_branch_domain_group_map:
                group_map = torch.as_tensor(
                    self.visual_three_branch_domain_group_map,
                    device=embedding.device, dtype=torch.long)
                mapped = domains.new_full(domains.shape, -1)
                valid_source = (domains >= 0) & (domains < group_map.numel())
                mapped[valid_source] = group_map[domains[valid_source]]
                domains = mapped
            valid = ((domains >= 0) &
                     (domains < self.visual_three_branch_num_domains))
            if valid.any():
                feature_pos.append(embedding[:count][valid])
                domain_pos.append(domains[valid])

        if not feature_pos:
            losses['loss_dosl_intraorth'] = zero
            losses['visual_intraorth_raw'] = zero.detach()
            losses['visual_intraorth_class_count'] = zero.detach()
            return losses
        features = torch.cat(feature_pos)
        domains = torch.cat(domain_pos)
        # The probe learns normally but cannot backpropagate to the detector.
        probe_logits = self.fc_visual_adv_cls(features.detach().float())
        losses['loss_visual_adv_probe'] = F.cross_entropy(probe_logits, domains)
        # Make the frozen probe maximally uncertain instead of maximizing CE.
        # Reversed CE is unbounded: once a feature crosses into a confidently
        # wrong class, it keeps increasing the loss and drives the minimax
        # game to infinity.  KL(p || Uniform) has the same invariance fixed
        # point but is bounded by log(G), requiring no temperature, margin or
        # gradient-scale hyperparameter.
        adversarial_logits = F.linear(
            features.float(),
            self.fc_visual_adv_cls.weight.detach(),
            (None if self.fc_visual_adv_cls.bias is None else
             self.fc_visual_adv_cls.bias.detach()))
        log_prob = F.log_softmax(adversarial_logits, dim=-1)
        prob = log_prob.exp()
        intraorth_raw = (prob * (log_prob + math.log(prob.size(-1)))).sum(dim=-1).mean()
        losses['loss_dosl_intraorth'] = intraorth_raw * self.dosl_lambda_intraorth * self._dosl_scale()
        losses['visual_intraorth_raw'] = intraorth_raw.detach()
        losses['visual_intraorth_class_count'] = features.new_tensor(
            float(domains.unique().numel()))
        return losses

    @force_fp32(apply_to=('main_embedding_list', 'intraorth_embedding_list'))
    def _loss_visual_pairwise_margin_intraorth(
            self, main_embedding_list, intraorth_embedding_list,
            pos_assigned_gt_inds_list, gt_domains, dosl_text_anchors):
        """Common vehicle evidence without erasing visual fine residuals.

        CON scores the midpoint of every pair of fine-group visual centres as
        a vehicle.  IntraOrth does not suppress a residual vector; it only makes the
        *vehicle/background decision margin* constant across those centres.
        This is the functional statement ``r_fine ⟂ vehicle decision`` and
        retains fine geometry for RPN, localization and one-class scoring.
        """
        ref = next((item for item in main_embedding_list if item is not None),
                   self.fc_cls.weight)
        zero = ref.sum() * 0.0
        losses = dict(loss_visual_vehicle=zero, loss_visual_fine=zero,
                      loss_dosl_con=zero, loss_dosl_intraorth=zero,
                      visual_con_raw=zero.detach(), visual_intraorth_raw=zero.detach(),
                      visual_con_group_count=zero.detach(),
                      visual_intraorth_class_count=zero.detach())
        if (intraorth_embedding_list is None or gt_domains is None or
                dosl_text_anchors is None or
                'generic' not in dosl_text_anchors or
                'background' not in dosl_text_anchors):
            return losses
        main_pos, intraorth_pos, domain_pos = [], [], []
        for image_id, main in enumerate(main_embedding_list):
            intraorth = (intraorth_embedding_list[image_id]
                   if image_id < len(intraorth_embedding_list) else None)
            if (main is None or intraorth is None or
                    image_id >= len(pos_assigned_gt_inds_list) or
                    image_id >= len(gt_domains)):
                continue
            assigned = torch.as_tensor(pos_assigned_gt_inds_list[image_id],
                                       device=main.device, dtype=torch.long).view(-1)
            source_domains = torch.as_tensor(gt_domains[image_id],
                                             device=main.device,
                                             dtype=torch.long).view(-1)
            count = min(main.size(0), intraorth.size(0), assigned.numel())
            if count == 0 or source_domains.numel() == 0:
                continue
            domains = source_domains[assigned[:count].clamp(
                min=0, max=source_domains.numel() - 1)]
            if self.visual_three_branch_domain_group_map:
                group_map = torch.as_tensor(
                    self.visual_three_branch_domain_group_map,
                    device=main.device, dtype=torch.long)
                mapped = domains.new_full(domains.shape, -1)
                valid_source = (domains >= 0) & (domains < group_map.numel())
                mapped[valid_source] = group_map[domains[valid_source]]
                domains = mapped
            valid = ((domains >= 0) &
                     (domains < self.visual_three_branch_num_domains))
            if valid.any():
                main_pos.append(main[:count][valid])
                intraorth_pos.append(intraorth[:count][valid])
                domain_pos.append(domains[valid])
        if not main_pos:
            return losses
        main = torch.cat(main_pos)
        intraorth = torch.cat(intraorth_pos)
        domains = torch.cat(domain_pos)
        direction = F.normalize(
            dosl_text_anchors['generic'].to(main.device, dtype=main.dtype) -
            dosl_text_anchors['background'].to(main.device, dtype=main.dtype),
            dim=0, eps=1e-6).detach()
        main_centres = [F.normalize(main[domains == group].mean(0), dim=0,
                                    eps=1e-6)
                        for group in domains.unique(sorted=True).tolist()]
        intraorth_centres = [F.normalize(intraorth[domains == group].mean(0), dim=0,
                                   eps=1e-6)
                       for group in domains.unique(sorted=True).tolist()]
        con_terms = []
        for left in range(len(main_centres)):
            for right in range(left + 1, len(main_centres)):
                midpoint = F.normalize(main_centres[left] + main_centres[right],
                                       dim=0, eps=1e-6)
                con_terms.append(1.0 - midpoint.dot(direction))
        con_raw = torch.stack(con_terms).mean() if con_terms else zero
        margins = torch.stack([centre.dot(direction) for centre in intraorth_centres])
        # Dimensionless relative variance: an IntraOrth on cosine margins should
        # not become inert merely because all valid vehicle margins happen to
        # be numerically small.  The detached energy is a unit conversion,
        # not another loss weight or batch-dependent class multiplier.
        intraorth_raw = (margins.var(unbiased=False) /
                   margins.square().mean().detach().clamp_min(1e-6)
                   if margins.numel() > 1 else zero)
        losses['loss_dosl_con'] = con_raw * self.dosl_lambda_con * self._dosl_scale()
        losses['loss_dosl_intraorth'] = intraorth_raw * self.dosl_lambda_intraorth * self._dosl_scale()
        losses['visual_con_raw'] = con_raw.detach()
        losses['visual_intraorth_raw'] = intraorth_raw.detach()
        losses['visual_con_group_count'] = main.new_tensor(float(len(main_centres)))
        losses['visual_intraorth_class_count'] = main.new_tensor(float(len(intraorth_centres)))
        return losses

    @force_fp32(apply_to=('cls_score_list',))
    def _loss_visual_group_risk_intraorth(
            self, cls_score_list, pos_assigned_gt_inds_list, gt_domains):
        """Group-balanced vehicle risk and one-sided functional IntraOrth.

        The old centre-variance IntraOrth equalised a proxy cosine margin.  Its
        gradient necessarily *decreased* a group whose margin was already
        above the batch mean.  Here both terms use the exact positive BCE
        terms used by the detector.  In the retained SLIP-RS legacy vehicle
        protocol that is exactly ``softplus(-vehicle)``; the background logit
        is trained only on negative RoIs.  The non-legacy path uses the full
        two-column positive BCE.

        CON gives every observed vehicle group one vote.  IntraOrth is deliberately
        one-sided: it makes only groups whose positive risk exceeds the best
        group improve.  The best risk is detached, so a high-performing group
        is never degraded merely to satisfy an invariance constraint.  Hence
        this implements functional invariance (the fine group must not change
        the vehicle decision risk), without deleting visual subtype features.
        """
        ref = next((score for score in (cls_score_list or [])
                    if score is not None), self.fc_cls.weight)
        zero = ref.sum() * 0.0
        losses = dict(
            loss_visual_vehicle=zero,
            loss_visual_fine=zero,
            loss_dosl_con=zero,
            loss_dosl_intraorth=zero,
            visual_con_raw=zero.detach(),
            visual_intraorth_raw=zero.detach(),
            visual_con_group_count=zero.detach(),
            visual_intraorth_class_count=zero.detach())
        if cls_score_list is None or gt_domains is None:
            return losses

        group_risk_rows = [[] for _ in range(
            self.visual_three_branch_num_domains)]
        for image_id, scores in enumerate(cls_score_list):
            if (scores is None or image_id >= len(pos_assigned_gt_inds_list)
                    or image_id >= len(gt_domains) or scores.size(-1) < 2):
                continue
            assigned = torch.as_tensor(
                pos_assigned_gt_inds_list[image_id], device=scores.device,
                dtype=torch.long).view(-1)
            source_domains = torch.as_tensor(
                gt_domains[image_id], device=scores.device,
                dtype=torch.long).view(-1)
            # The sampler orders positives before negatives.  Assigned GT
            # indices therefore identify precisely the prefix that receives
            # positive BCE supervision in the ordinary detection loss.
            count = min(scores.size(0), assigned.numel())
            if count == 0 or source_domains.numel() == 0:
                continue
            domains = source_domains[assigned[:count].clamp(
                min=0, max=source_domains.numel() - 1)]
            if self.visual_three_branch_domain_group_map:
                group_map = torch.as_tensor(
                    self.visual_three_branch_domain_group_map,
                    device=scores.device, dtype=torch.long)
                mapped = domains.new_full(domains.shape, -1)
                valid_source = ((domains >= 0) &
                                (domains < group_map.numel()))
                mapped[valid_source] = group_map[domains[valid_source]]
                domains = mapped

            positive_scores = scores[:count]
            # Match the detector's actual positive loss exactly.  The strict
            # vehicle baseline uses the historical mode in which positives
            # supervise only the vehicle prompt; adding a background term
            # here would silently create a different training objective.
            positive_risk = F.softplus(-positive_scores[:, 0])
            if not self.dosl_legacy_cls_loss:
                positive_risk = (positive_risk +
                                 F.softplus(positive_scores[:, -1]))
            for group in domains.unique(sorted=True).tolist():
                if group < 0 or group >= len(group_risk_rows):
                    continue
                selected = positive_risk[domains == group]
                if selected.numel() > 0:
                    # The detector averages a sampled image's BCE sum by
                    # *all* its sampled RoIs, rather than by positives only.
                    # Use the same denominator before giving each fine group
                    # one vote.  A positive-only mean would amplify this
                    # auxiliary gradient by roughly 512 / #positive-RoIs.
                    group_risk_rows[group].append(
                        selected.sum() / max(int(scores.size(0)), 1))

        group_risks = [torch.stack(rows).mean() for rows in group_risk_rows
                       if rows]
        if not group_risks:
            return losses
        group_risks = torch.stack(group_risks)
        mean_risk = group_risks.mean()
        # Keep the detector's native BCE units.  Dividing by a detached
        # current risk would silently amplify CON/IntraOrth gradients as training
        # succeeds, turning fixed coefficients into an implicit schedule.
        # Fixed coefficients must retain their meaning in the strict trial.
        con_raw = mean_risk
        best_risk = group_risks.min().detach()
        intraorth_raw = F.relu(group_risks - best_risk).square().mean()
        losses['loss_dosl_con'] = (con_raw * self.dosl_lambda_con *
                                   self._dosl_scale())
        losses['loss_dosl_intraorth'] = (intraorth_raw * self.dosl_lambda_intraorth *
                                   self._dosl_scale())
        # Keep raw logs interpretable: CON is the detector risk, IntraOrth is the
        # one-sided excess-risk disparity in the same BCE units.
        losses['visual_con_raw'] = mean_risk.detach()
        losses['visual_intraorth_raw'] = intraorth_raw.detach()
        losses['visual_con_group_count'] = group_risks.new_tensor(
            float(group_risks.numel()))
        losses['visual_intraorth_class_count'] = group_risks.new_tensor(
            float(group_risks.numel()))
        return losses

    @force_fp32(apply_to=('main_embedding_list', 'intraorth_embedding_list'))
    def _loss_visual_pairwise_onesided_intraorth(
            self, main_embedding_list, intraorth_embedding_list,
            pos_assigned_gt_inds_list, gt_domains, dosl_text_anchors):
        """Cross-group vehicle commonality with non-destructive IntraOrth.

        Let ``d`` be the normalized vehicle-minus-background text direction.
        Since the detector margin is a positive scalar times ``f.dot(d)``,
        this is its exact unit semantic margin, not an unrelated proxy.
        CON classifies every pairwise group midpoint as vehicle.  For IntraOrth,
        each pair's stronger margin is detached and serves as a target for
        only its weaker member.  Thus fine-group residuals are prevented from
        *reducing* vehicle evidence, without a variance objective that can
        reduce evidence of the stronger group.
        """
        ref = next((item for item in main_embedding_list if item is not None),
                   self.fc_cls.weight)
        zero = ref.sum() * 0.0
        losses = dict(loss_visual_vehicle=zero, loss_visual_fine=zero,
                      loss_dosl_con=zero, loss_dosl_intraorth=zero,
                      visual_con_raw=zero.detach(), visual_intraorth_raw=zero.detach(),
                      visual_con_group_count=zero.detach(),
                      visual_intraorth_class_count=zero.detach())
        if (intraorth_embedding_list is None or gt_domains is None or
                dosl_text_anchors is None or
                'generic' not in dosl_text_anchors or
                'background' not in dosl_text_anchors):
            return losses
        main_pos, intraorth_pos, domain_pos = [], [], []
        for image_id, main in enumerate(main_embedding_list):
            intraorth = (intraorth_embedding_list[image_id]
                   if image_id < len(intraorth_embedding_list) else None)
            if (main is None or intraorth is None or
                    image_id >= len(pos_assigned_gt_inds_list) or
                    image_id >= len(gt_domains)):
                continue
            assigned = torch.as_tensor(pos_assigned_gt_inds_list[image_id],
                                       device=main.device, dtype=torch.long).view(-1)
            source_domains = torch.as_tensor(gt_domains[image_id],
                                             device=main.device,
                                             dtype=torch.long).view(-1)
            count = min(main.size(0), intraorth.size(0), assigned.numel())
            if count == 0 or source_domains.numel() == 0:
                continue
            domains = source_domains[assigned[:count].clamp(
                min=0, max=source_domains.numel() - 1)]
            if self.visual_three_branch_domain_group_map:
                group_map = torch.as_tensor(
                    self.visual_three_branch_domain_group_map,
                    device=main.device, dtype=torch.long)
                mapped = domains.new_full(domains.shape, -1)
                valid_source = (domains >= 0) & (domains < group_map.numel())
                mapped[valid_source] = group_map[domains[valid_source]]
                domains = mapped
            valid = ((domains >= 0) &
                     (domains < self.visual_three_branch_num_domains))
            if valid.any():
                main_pos.append(main[:count][valid])
                intraorth_pos.append(intraorth[:count][valid])
                domain_pos.append(domains[valid])
        if not main_pos:
            return losses
        main = torch.cat(main_pos)
        intraorth = torch.cat(intraorth_pos)
        domains = torch.cat(domain_pos)
        direction = F.normalize(
            dosl_text_anchors['generic'].to(main.device, dtype=main.dtype) -
            dosl_text_anchors['background'].to(main.device, dtype=main.dtype),
            dim=0, eps=1e-6).detach()
        main_centres = [F.normalize(main[domains == group].mean(0), dim=0,
                                    eps=1e-6)
                        for group in domains.unique(sorted=True).tolist()]
        intraorth_centres = [F.normalize(intraorth[domains == group].mean(0), dim=0,
                                   eps=1e-6)
                       for group in domains.unique(sorted=True).tolist()]
        con_terms, intraorth_terms = [], []
        for left in range(len(main_centres)):
            for right in range(left + 1, len(main_centres)):
                midpoint = F.normalize(main_centres[left] + main_centres[right],
                                       dim=0, eps=1e-6)
                con_terms.append(1.0 - midpoint.dot(direction))
                left_margin = intraorth_centres[left].dot(direction)
                right_margin = intraorth_centres[right].dot(direction)
                stronger = torch.maximum(left_margin, right_margin).detach()
                weaker = torch.minimum(left_margin, right_margin)
                intraorth_terms.append(F.relu(stronger - weaker).square())
        con_raw = torch.stack(con_terms).mean() if con_terms else zero
        intraorth_raw = torch.stack(intraorth_terms).mean() if intraorth_terms else zero
        losses['loss_dosl_con'] = con_raw * self.dosl_lambda_con * self._dosl_scale()
        losses['loss_dosl_intraorth'] = intraorth_raw * self.dosl_lambda_intraorth * self._dosl_scale()
        losses['visual_con_raw'] = con_raw.detach()
        losses['visual_intraorth_raw'] = intraorth_raw.detach()
        losses['visual_con_group_count'] = main.new_tensor(float(len(main_centres)))
        losses['visual_intraorth_class_count'] = main.new_tensor(float(len(intraorth_centres)))
        return losses

    @force_fp32(apply_to=('main_embedding_list', 'cls_score_list'))
    def _loss_visual_meta_gradient_intraorth(
            self, main_embedding_list, cls_score_list,
            pos_assigned_gt_inds_list, gt_domains, dosl_text_anchors):
        """LOO update-consensus CON+IntraOrth for fine-group generalisation.

        For a held-out group ``h``, take the detector's positive vehicle loss
        on all other groups as the source objective.  IntraOrth is
        ``1-cos(grad(source), stopgrad(grad(h)))`` at the real shared
        classifier matrix.  It therefore rewards an update learned from
        other vehicle forms exactly when its first-order effect also improves
        the held-out form.  No group embedding, detection score, or residual
        is forced equal to another group.
        """
        ref = next((item for item in main_embedding_list if item is not None),
                   self.fc_cls.weight)
        zero = ref.sum() * 0.0
        losses = dict(loss_visual_vehicle=zero, loss_visual_fine=zero,
                      loss_dosl_con=zero, loss_dosl_intraorth=zero,
                      visual_con_raw=zero.detach(), visual_intraorth_raw=zero.detach(),
                      visual_con_group_count=zero.detach(),
                      visual_intraorth_class_count=zero.detach())
        if (cls_score_list is None or gt_domains is None or
                dosl_text_anchors is None or
                'generic' not in dosl_text_anchors or
                'background' not in dosl_text_anchors or
                not self.fc_cls.weight.requires_grad):
            return losses

        group_embeddings = [[] for _ in range(
            self.visual_three_branch_num_domains)]
        group_losses = [[] for _ in range(
            self.visual_three_branch_num_domains)]
        for image_id, main in enumerate(main_embedding_list):
            if (main is None or image_id >= len(cls_score_list) or
                    image_id >= len(pos_assigned_gt_inds_list) or
                    image_id >= len(gt_domains)):
                continue
            scores = cls_score_list[image_id]
            if scores is None:
                continue
            assigned = torch.as_tensor(pos_assigned_gt_inds_list[image_id],
                                       device=main.device, dtype=torch.long).view(-1)
            source_domains = torch.as_tensor(gt_domains[image_id],
                                             device=main.device,
                                             dtype=torch.long).view(-1)
            count = min(main.size(0), scores.size(0), assigned.numel())
            if count == 0 or source_domains.numel() == 0:
                continue
            domains = source_domains[assigned[:count].clamp(
                min=0, max=source_domains.numel() - 1)]
            if self.visual_three_branch_domain_group_map:
                group_map = torch.as_tensor(
                    self.visual_three_branch_domain_group_map,
                    device=main.device, dtype=torch.long)
                mapped = domains.new_full(domains.shape, -1)
                valid_source = (domains >= 0) & (domains < group_map.numel())
                mapped[valid_source] = group_map[domains[valid_source]]
                domains = mapped
            valid = ((domains >= 0) &
                     (domains < self.visual_three_branch_num_domains))
            if not valid.any():
                continue
            # This exactly matches the legacy one-class positive BCE used by
            # the strict detector.  Non-legacy variants also supervise the
            # background column for a positive target.
            positive_risk = F.softplus(-scores[:count, 0])
            if not self.dosl_legacy_cls_loss:
                positive_risk = (positive_risk +
                                 F.softplus(scores[:count, -1]))
            for group in domains[valid].unique(sorted=True).tolist():
                mask = domains == group
                group_embeddings[group].append(main[:count][mask])
                group_losses[group].append(positive_risk[mask])

        active = [group for group, rows in enumerate(group_losses) if rows]
        if len(active) < 2:
            return losses
        direction = F.normalize(
            dosl_text_anchors['generic'].to(ref.device, dtype=ref.dtype) -
            dosl_text_anchors['background'].to(ref.device, dtype=ref.dtype),
            dim=0, eps=1e-6).detach()
        centres = [F.normalize(torch.cat(group_embeddings[group]).mean(0),
                               dim=0, eps=1e-6) for group in active]
        con_terms = []
        for left in range(len(centres)):
            for right in range(left + 1, len(centres)):
                midpoint = F.normalize(centres[left] + centres[right],
                                       dim=0, eps=1e-6)
                con_terms.append(1.0 - midpoint.dot(direction))
        con_raw = torch.stack(con_terms).mean() if con_terms else zero

        # One positive loss per group gives each group one vote, independent
        # of its RoI count.  Gradients are taken at the shared semantic
        # matrix, the smallest parameter seam that still governs the real
        # vehicle detector.  Target gradients are detached: a held-out group
        # judges source updates but is not pulled toward source appearance.
        group_risk = [torch.cat(group_losses[group]).mean() for group in active]
        group_grad = []
        for risk in group_risk:
            grad = torch.autograd.grad(
                risk, self.fc_cls.weight, retain_graph=True,
                create_graph=True, allow_unused=True)[0]
            group_grad.append(grad)
        intraorth_terms = []
        for target_idx, target_grad in enumerate(group_grad):
            if target_grad is None:
                continue
            source_grads = [grad for idx, grad in enumerate(group_grad)
                            if idx != target_idx and grad is not None]
            if not source_grads:
                continue
            source_grad = torch.stack(source_grads, dim=0).mean(0)
            target_grad = target_grad.detach()
            source_flat = source_grad.flatten()
            target_flat = target_grad.flatten()
            cosine = (source_flat * target_flat).sum() / (
                source_flat.norm().clamp_min(1e-12) *
                target_flat.norm().clamp_min(1e-12))
            intraorth_terms.append(1.0 - cosine)
        intraorth_raw = torch.stack(intraorth_terms).mean() if intraorth_terms else zero
        losses['loss_dosl_con'] = con_raw * self.dosl_lambda_con * self._dosl_scale()
        losses['loss_dosl_intraorth'] = intraorth_raw * self.dosl_lambda_intraorth * self._dosl_scale()
        losses['visual_con_raw'] = con_raw.detach()
        losses['visual_intraorth_raw'] = intraorth_raw.detach()
        losses['visual_con_group_count'] = ref.new_tensor(float(len(active)))
        losses['visual_intraorth_class_count'] = ref.new_tensor(float(len(intraorth_terms)))
        return losses

    def loss_visual_three_branch(self, main_embedding_list,
                                 vehicle_embedding_list,
                                 fine_embedding_list, cls_score_list, labels,
                                 pos_assigned_gt_inds_list, gt_domains,
                                 dosl_text_anchors,
                                 pos_gt_bboxes_list=None,
                                 intraorth_embedding_list=None,
                                 gt_nuisance_domains=None,
                                 pos_iou_list=None):
        """Visual CON/IntraOrth on a shared ROI feature space.

        ``main`` is the unmodified detector embedding and ``fine`` learns
        the observed vehicle groups.  ``aux_vehicle`` retains the historical
        auxiliary vehicle projection.  ``main_group_loo`` instead defines
        vehicle commonality exclusively from class-balanced main-detector
        centres, so no duplicate vehicle classifier participates in CON.
        """
        if self.visual_delta_hard_intraorth:
            return self._loss_visual_delta_hard_intraorth(
                main_embedding_list, fine_embedding_list,
                intraorth_embedding_list, labels, pos_assigned_gt_inds_list,
                gt_domains)
        if self.visual_adversarial_intraorth:
            return self._loss_visual_adversarial_intraorth(
                main_embedding_list, fine_embedding_list, cls_score_list,
                labels, pos_assigned_gt_inds_list, gt_domains,
                pos_gt_bboxes_list, intraorth_embedding_list,
                dosl_text_anchors=dosl_text_anchors)
        if self.visual_group_risk_intraorth:
            return self._loss_visual_group_risk_intraorth(
                cls_score_list, pos_assigned_gt_inds_list, gt_domains)
        if self.visual_pairwise_onesided_intraorth:
            return self._loss_visual_pairwise_onesided_intraorth(
                main_embedding_list, intraorth_embedding_list,
                pos_assigned_gt_inds_list, gt_domains, dosl_text_anchors)
        if self.visual_meta_gradient_intraorth:
            return self._loss_visual_meta_gradient_intraorth(
                main_embedding_list, cls_score_list,
                pos_assigned_gt_inds_list, gt_domains, dosl_text_anchors)
        if self.visual_pairwise_margin_intraorth:
            return self._loss_visual_pairwise_margin_intraorth(
                main_embedding_list, intraorth_embedding_list,
                pos_assigned_gt_inds_list, gt_domains, dosl_text_anchors)
        if self.visual_conditioned_common:
            return self._loss_visual_three_branch_conditioned(
                main_embedding_list, fine_embedding_list, cls_score_list,
                labels, pos_assigned_gt_inds_list, gt_domains,
                pos_gt_bboxes_list or [], intraorth_embedding_list=intraorth_embedding_list,
                dosl_text_anchors=dosl_text_anchors,
                gt_nuisance_domains=gt_nuisance_domains)
        ref = next((x for x in main_embedding_list if x is not None),
                   self.fc_cls.weight)
        zero = ref.sum() * 0.0
        losses = dict(loss_visual_vehicle=zero, loss_visual_fine=zero,
                      loss_dosl_con=zero, loss_dosl_intraorth=zero)
        use_aux_vehicle = self.visual_common_mode == 'aux_vehicle'
        if (fine_embedding_list is None or
                (use_aux_vehicle and (vehicle_embedding_list is None or
                                      dosl_text_anchors is None))):
            return losses
        group_weights = (torch.as_tensor(
            self.visual_group_loss_weights, device=ref.device,
            dtype=torch.float32) if self.visual_group_loss_weights else
            torch.ones(self.visual_three_branch_num_domains,
                       device=ref.device, dtype=torch.float32))

        vehicle_all, vehicle_target = [], []
        main_all, main_target = [], []
        main_pos, vehicle_pos, fine_pos, domain_pos = [], [], [], []
        if use_aux_vehicle:
            generic = F.normalize(dosl_text_anchors['generic'].to(ref.device),
                                  dim=0, eps=1e-6)
            background = F.normalize(
                dosl_text_anchors['background'].to(ref.device),
                dim=0, eps=1e-6)
        for image_id, main in enumerate(main_embedding_list):
            vehicle = (vehicle_embedding_list[image_id]
                       if vehicle_embedding_list is not None else None)
            fine = fine_embedding_list[image_id]
            if (main is None or fine is None or
                    (use_aux_vehicle and vehicle is None) or
                    main.numel() == 0 or image_id >= len(labels)):
                continue
            image_labels = torch.as_tensor(labels[image_id], device=main.device,
                                           dtype=torch.long).view(-1)
            count = min(main.size(0), fine.size(0), image_labels.numel())
            if use_aux_vehicle:
                count = min(count, vehicle.size(0))
            if count == 0:
                continue
            main, fine, image_labels = (
                main[:count], fine[:count], image_labels[:count])
            if use_aux_vehicle:
                vehicle = vehicle[:count]
            bg_label = int(cls_score_list[image_id].shape[-1]) - 1
            pos_count = min(
                int(pos_assigned_gt_inds_list[image_id].numel()), count)
            # Optional object-level reduction for the detached common branch.
            # RCNN normally supplies many overlapping positive proposals for
            # one GT.  Pick the proposal with the largest matched IoU for
            # each GT and retain every negative proposal.  This changes only
            # the auxiliary common-support observations; the detector losses
            # still consume the complete sampled set above.
            keep = torch.ones(count, device=main.device, dtype=torch.bool)
            selected_pos = None
            if (use_aux_vehicle and self.visual_common_topquality and
                    pos_count > 0):
                assigned_for_keep = torch.as_tensor(
                    pos_assigned_gt_inds_list[image_id],
                    device=main.device, dtype=torch.long).view(-1)[:pos_count]
                quality_for_keep = None
                if (pos_iou_list is not None and
                        image_id < len(pos_iou_list)):
                    quality = torch.as_tensor(
                        pos_iou_list[image_id], device=main.device,
                        dtype=main.dtype).view(-1)
                    if quality.numel() >= pos_count:
                        quality_for_keep = quality[:pos_count]
                selected_rows = []
                for gt_index in assigned_for_keep.unique(sorted=True).tolist():
                    rows = torch.nonzero(
                        assigned_for_keep == int(gt_index),
                        as_tuple=False).squeeze(-1)
                    if rows.numel() == 0:
                        continue
                    if quality_for_keep is None:
                        best = rows[0]
                    else:
                        best = rows[quality_for_keep[rows].argmax()]
                    selected_rows.append(best)
                if selected_rows:
                    selected_pos = torch.stack(selected_rows)
                    keep[:pos_count] = False
                    keep[selected_pos] = True
            if (pos_count == 0 or gt_domains is None or
                    image_id >= len(gt_domains)):
                if use_aux_vehicle:
                    vehicle_all.append(vehicle[keep])
                    main_all.append(main[keep])
                    vehicle_target.append((image_labels[keep] == bg_label).long())
                    main_target.append((image_labels[keep] == bg_label).long())
                continue
            domains = torch.as_tensor(gt_domains[image_id], device=main.device,
                                      dtype=torch.long).view(-1)
            assigned = torch.as_tensor(pos_assigned_gt_inds_list[image_id],
                                       device=main.device, dtype=torch.long).view(-1)
            pos_count = min(pos_count, assigned.numel())
            if domains.numel() == 0 or pos_count == 0:
                continue
            assigned = assigned[:pos_count].clamp(0, domains.numel() - 1)
            fine_domains = domains[assigned]
            if self.visual_three_branch_domain_group_map:
                group_map = torch.as_tensor(
                    self.visual_three_branch_domain_group_map,
                    device=main.device, dtype=torch.long)
                raw_valid = ((fine_domains >= 0) &
                             (fine_domains < group_map.numel()))
                mapped_domains = fine_domains.new_full(fine_domains.shape, -1)
                if raw_valid.any():
                    mapped_domains[raw_valid] = group_map[fine_domains[raw_valid]]
                fine_domains = mapped_domains
            valid = ((fine_domains >= 0) &
                     (fine_domains < self.visual_three_branch_num_domains))
            if valid.any():
                if selected_pos is None:
                    positive_rows = torch.arange(
                        pos_count, device=main.device, dtype=torch.long)
                else:
                    positive_rows = selected_pos
                selected_domains = fine_domains[positive_rows]
                selected_valid = ((selected_domains >= 0) &
                                  (selected_domains <
                                   self.visual_three_branch_num_domains))
                main_pos.append(main[positive_rows][selected_valid])
                if use_aux_vehicle:
                    vehicle_pos.append(vehicle[positive_rows][
                        selected_valid])
                fine_pos.append(fine[positive_rows][
                    selected_valid])
                domain_pos.append(selected_domains[selected_valid])
            if use_aux_vehicle:
                vehicle_all.append(vehicle[keep])
                main_all.append(main[keep])
                # ``vehicle_logits`` is ordered as (generic vehicle,
                # background).  Positive RoIs are label 0 and background
                # RoIs are the last label (1 for the one-class head).
                vehicle_target.append((image_labels[keep] == bg_label).long())
                main_target.append((image_labels[keep] == bg_label).long())

        if use_aux_vehicle and vehicle_all:
            fv_all = F.normalize(torch.cat(vehicle_all), dim=-1, eps=1e-6)
            target = torch.cat(vehicle_target)
            generic_score = generic.to(device=fv_all.device,
                                       dtype=fv_all.dtype)
            background_score = background.to(device=fv_all.device,
                                              dtype=fv_all.dtype)
            if self.dosl_legacy_cls_loss:
                # The strict one-class SLIP-RS detector has no learned
                # background text logit.  Training the sidecar against a
                # synthetic ``[vehicle, background]`` text pair creates an
                # uncalibrated 2-way objective (and can produce very large
                # losses) that is inconsistent with inference.  Use the
                # exact one-column vehicle logit and a balanced BCE instead.
                vehicle_logits = self.logit_scale.exp() * (fv_all @
                                                            generic_score)
                vehicle_target = (target == 0).to(vehicle_logits.dtype)
                per_roi = F.binary_cross_entropy_with_logits(
                    vehicle_logits, vehicle_target, reduction='none')
                # Match the detector's native one-class reduction exactly.
                # Equalising positive/negative means here makes the sidecar
                # systematically over-score background RoIs, even though the
                # main detector averages all sampled RoIs together.
                vehicle_loss = per_roi.mean()
            else:
                vehicle_logits = self.logit_scale.exp() * torch.stack(
                    (fv_all @ generic_score, fv_all @ background_score), dim=-1)
                if self.visual_detached_vehicle_branch:
                    per_roi = F.cross_entropy(
                        vehicle_logits, target, reduction='none')
                    terms = []
                    pos = target == 0
                    neg = target == 1
                    if pos.any():
                        terms.append(per_roi[pos].mean())
                    if neg.any():
                        terms.append(per_roi[neg].mean())
                    vehicle_loss = (torch.stack(terms).mean()
                                    if terms else per_roi.mean())
                else:
                    vehicle_loss = F.cross_entropy(vehicle_logits, target)
            if (self.visual_common_mixup and main_all and main_target and
                    len(main_all) == len(vehicle_all)):
                # Main-branch margin is a detached calibration teacher.  The
                # common sidecar starts identical to fc_cls, so this term is
                # exactly zero at initialization and keeps its known-object
                # ranking/background calibration while it learns the
                # cross-group virtual support below.
                fm_all = F.normalize(torch.cat(main_all).float(), dim=-1,
                                     eps=1e-6)
                if self.dosl_legacy_cls_loss:
                    main_logits = self.logit_scale.exp() * (
                        fm_all @ generic_score.float())
                    common_margin = vehicle_logits
                    main_margin = main_logits.detach()
                else:
                    main_logits = self.logit_scale.exp() * torch.stack(
                        (fm_all @ generic_score.float(),
                         fm_all @ background_score.float()), dim=-1)
                    common_margin = vehicle_logits[:, 0] - vehicle_logits[:, 1]
                    main_margin = (main_logits[:, 0] -
                                   main_logits[:, 1]).detach()
                if self.dosl_legacy_cls_loss:
                    # Teacher envelope: a common sidecar may rescue a weak
                    # positive, but it must never raise a background score
                    # above the main detector or lower a known positive below
                    # its calibrated main score.  This asymmetric constraint
                    # is the structural guarantee needed by max fusion.
                    pos_mask = target == 0
                    neg_mask = target == 1
                    envelope_terms = []
                    if pos_mask.any():
                        envelope_terms.append(F.relu(
                            main_margin[pos_mask] -
                            common_margin[pos_mask]).square().mean())
                    if neg_mask.any():
                        envelope_terms.append(F.relu(
                            common_margin[neg_mask] -
                            main_margin[neg_mask]).square().mean())
                    calibration = (torch.stack(envelope_terms).mean()
                                   if envelope_terms else common_margin.sum() * 0.0)
                else:
                    calibration = F.smooth_l1_loss(common_margin, main_margin)

                # Use one centroid per observed fine group.  The group map
                # merges car/SUV before pairing, and the pair midpoint is a
                # virtual vehicle appearance between known subtypes.  Its
                # target is the weaker endpoint's detached detector margin,
                # so no real endpoint is pulled down and no background
                # proposal is used to invent a positive target.
                pair_features, pair_targets = [], []
                if main_pos and vehicle_pos and domain_pos:
                    mv = F.normalize(torch.cat(main_pos).float(), dim=-1,
                                     eps=1e-6)
                    cv = F.normalize(torch.cat(vehicle_pos).float(), dim=-1,
                                     eps=1e-6)
                    dv = torch.cat(domain_pos)
                    group_rows = []
                    for group_id in dv.unique(sorted=True).tolist():
                        mask = dv == int(group_id)
                        if mask.any():
                            group_rows.append((
                                F.normalize(cv[mask].mean(0), dim=0, eps=1e-6),
                                (self.logit_scale.exp() * (
                                    mv[mask] @ generic_score.float() -
                                    (mv[mask] @ background_score.float()
                                     if not self.dosl_legacy_cls_loss else
                                     mv[mask] @ generic_score.float())
                                )).mean().detach()))
                    for left in range(len(group_rows)):
                        for right in range(left + 1, len(group_rows)):
                            midpoint = F.normalize(
                                0.5 * (group_rows[left][0] +
                                       group_rows[right][0]),
                                dim=0, eps=1e-6)
                            pair_features.append(midpoint)
                            pair_targets.append(torch.minimum(
                                group_rows[left][1], group_rows[right][1]))
                if pair_features:
                    mixed = torch.stack(pair_features)
                    if self.dosl_legacy_cls_loss:
                        mixed_margin = self.logit_scale.exp() * (
                            mixed @ generic_score.float())
                    else:
                        mixed_logits = self.logit_scale.exp() * torch.stack(
                            (mixed @ generic_score.float(),
                             mixed @ background_score.float()), dim=-1)
                        mixed_margin = (mixed_logits[:, 0] -
                                        mixed_logits[:, 1])
                    mix_loss = F.softplus(
                        torch.stack(pair_targets) - mixed_margin).mean()
                    vehicle_loss = torch.stack(
                        (vehicle_loss, calibration, mix_loss)).mean()
                    losses['loss_visual_common_calibration'] = calibration.detach()
                    losses['loss_visual_common_mixup'] = mix_loss.detach()
                    losses['visual_common_pair_count'] = fv_all.new_tensor(
                        float(len(pair_features)))
                else:
                    vehicle_loss = torch.stack(
                        (vehicle_loss, calibration)).mean()
                    losses['loss_visual_common_calibration'] = calibration.detach()
                    losses['loss_visual_common_mixup'] = calibration.new_zeros(())
                    losses['visual_common_pair_count'] = fv_all.new_zeros(())
            if (self.visual_common_proto_con and vehicle_pos and
                    domain_pos):
                # Leave-one-group-out prototype CON on the *independent*
                # common branch.  Each group contributes one centroid and
                # its target is detached, so the branch learns a shared
                # vehicle support without allowing one class to dominate or
                # changing the main detector embedding.
                common_rows = {}
                cv = F.normalize(torch.cat(vehicle_pos).float(),
                                 dim=-1, eps=1e-6)
                dv = torch.cat(domain_pos)
                for group_id in dv.unique(sorted=True).tolist():
                    mask = dv == int(group_id)
                    if mask.any():
                        common_rows[int(group_id)] = F.normalize(
                            cv[mask].mean(0), dim=0, eps=1e-6)
                proto_terms = []
                for group_id, source in common_rows.items():
                    other = [value.detach() for other_id, value
                             in common_rows.items()
                             if other_id != group_id]
                    if other:
                        target = F.normalize(torch.stack(other).mean(0),
                                             dim=0, eps=1e-6).detach()
                        proto_terms.append(1.0 - (source * target).sum())
                if proto_terms:
                    proto_con = torch.stack(proto_terms).mean()
                    vehicle_loss = torch.stack(
                        (vehicle_loss, proto_con)).mean()
                    losses['loss_visual_common_proto_con'] = proto_con.detach()
                else:
                    losses['loss_visual_common_proto_con'] = (
                        vehicle_loss.sum() * 0.0).detach()
            losses['loss_visual_vehicle'] = (
                vehicle_loss * self.visual_three_branch_aux_weight)
        if not main_pos:
            return losses

        fm = F.normalize(torch.cat(main_pos), dim=-1, eps=1e-6)
        fv = (F.normalize(torch.cat(vehicle_pos), dim=-1, eps=1e-6)
              if use_aux_vehicle else None)
        fq = F.normalize(torch.cat(fine_pos), dim=-1, eps=1e-6)
        domains = torch.cat(domain_pos)
        fine_logits = self.fc_fine_cls(
            fq.to(dtype=self.fc_fine_cls.weight.dtype))
        losses['loss_visual_fine'] = (
            # Fixed inverse-frequency weights are applied only to the
            # auxiliary fine classifier.  The detector/RPN/regression path
            # remains exactly the baseline objective and sampling process.
            F.cross_entropy(fine_logits, domains, weight=group_weights) *
            self.visual_three_branch_aux_weight)

        if use_aux_vehicle:
            # Historical two-branch CON retained for prior ablations.
            con_raw = (1.0 - (fm * fv).sum(dim=-1)).mean()
            common_axis = F.normalize(fv.detach().mean(dim=0), dim=0,
                                      eps=1e-6)
            current_main = {}
        else:
            # Main-only CON: source group k is attracted to a detached
            # leave-one-group-out target.  A group cannot define its own
            # commonality and proposal-rich car images cannot dominate it.
            current_main = {
                int(class_id): F.normalize(fm[domains == int(class_id)].mean(0),
                                            dim=0, eps=1e-6)
                for class_id in domains.unique(sorted=True).tolist()
            }
            con_terms = []
            common_candidates = []
            for class_id in range(self.visual_three_branch_num_domains):
                if class_id in current_main:
                    common_candidates.append(current_main[class_id].detach())
                elif self.visual_main_proto_count[class_id] > 0:
                    common_candidates.append(F.normalize(
                        self.visual_main_proto_sum[class_id] /
                        self.visual_main_proto_count[class_id].clamp_min(1.0),
                        dim=0, eps=1e-6).detach())
            for class_id, source in current_main.items():
                # Exactly one detached prototype per *other* group.  If a
                # group appears now, its current centre supersedes history;
                # adding both would give frequently occurring car/SUV two
                # votes and silently bias the nominally balanced target.
                targets = []
                for other_id in range(self.visual_three_branch_num_domains):
                    if other_id == class_id:
                        continue
                    if other_id in current_main:
                        targets.append(current_main[other_id].detach())
                    elif self.visual_main_proto_count[other_id] > 0:
                        targets.append(F.normalize(
                            self.visual_main_proto_sum[other_id] /
                            self.visual_main_proto_count[other_id].clamp_min(1.0),
                            dim=0, eps=1e-6).detach())
                if targets:
                    target = F.normalize(torch.stack(targets).mean(0), dim=0,
                                         eps=1e-6).detach()
                    con_terms.append((int(class_id),
                                      1.0 - (source * target).sum()))
            if con_terms:
                con_ids = torch.as_tensor([item[0] for item in con_terms],
                                          device=fm.device, dtype=torch.long)
                con_values = torch.stack([item[1] for item in con_terms])
                con_weights = group_weights[con_ids].to(con_values.dtype)
                con_raw = (con_values * con_weights).sum() / con_weights.sum()
            else:
                con_raw = zero
            # A single group cannot establish an inter-group vehicle common
            # axis.  Skip IntraOrth until another current or historical group is
            # available rather than treating that group's own centre as
            # commonality.
            common_axis = (F.normalize(torch.stack(common_candidates).mean(0),
                                       dim=0, eps=1e-6).detach()
                           if len(common_candidates) >= 2 else None)
            losses['visual_con_group_count'] = fm.new_tensor(
                float(len(con_terms)))
        losses['loss_dosl_con'] = con_raw * self.dosl_lambda_con * self._dosl_scale()
        losses['visual_con_raw'] = con_raw.detach()

        # Class-balanced visual IntraOrth: each fine prototype is stripped of its
        # vehicle component, then the main embedding is made orthogonal only
        # to the residual for its *true* class.  Prototype directions are
        # detached cumulative statistics; fine representation is not pushed
        # toward zero by IntraOrth.
        class_terms = []
        vehicle_proto = common_axis
        for class_id in domains.unique(sorted=True).tolist():
            mask = domains == int(class_id)
            current = fq[mask].detach().mean(dim=0)
            if self.visual_fine_proto_count[class_id] > 0:
                history = (self.visual_fine_proto_sum[class_id] /
                           self.visual_fine_proto_count[class_id].clamp_min(1.0))
                prototype = 0.5 * (current + history.to(current.device))
            else:
                prototype = current
            prototype = F.normalize(prototype, dim=0, eps=1e-6)
            if vehicle_proto is None:
                continue
            residual = prototype - (prototype * vehicle_proto).sum() * vehicle_proto
            residual_norm = residual.norm()
            if residual_norm > 1e-6:
                residual = (residual / residual_norm).detach()
                projection = (fm[mask] * residual.unsqueeze(0)).sum(dim=-1)
                class_terms.append((int(class_id), projection.square().mean()))
        if class_terms:
            intraorth_ids = torch.as_tensor([item[0] for item in class_terms],
                                      device=fm.device, dtype=torch.long)
            intraorth_values = torch.stack([item[1] for item in class_terms])
            intraorth_weights = group_weights[intraorth_ids].to(intraorth_values.dtype)
            intraorth_raw = (intraorth_values * intraorth_weights).sum() / intraorth_weights.sum()
        else:
            intraorth_raw = zero
        losses['loss_dosl_intraorth'] = intraorth_raw * self.dosl_lambda_intraorth * self._dosl_scale()
        losses['visual_intraorth_raw'] = intraorth_raw.detach()
        losses['visual_intraorth_class_count'] = fm.new_tensor(float(len(class_terms)))
        losses['visual_group_weight_mean'] = group_weights.mean().detach()
        with torch.no_grad():
            for class_id in domains.unique(sorted=True).tolist():
                mask = domains == int(class_id)
                # Store one centroid per observed group, not every proposal.
                # This keeps historical references class-balanced.
                self.visual_fine_proto_sum[class_id] += fq[mask].detach().mean(0)
                self.visual_fine_proto_count[class_id] += 1.0
                if not use_aux_vehicle:
                    self.visual_main_proto_sum[class_id] += (
                        current_main[int(class_id)].detach())
                    self.visual_main_proto_count[class_id] += 1.0
        return losses

    def _frozen_margin_intraorth_features(self, factual, intraorth):
        """Observation seam; legacy frozen-margin heads keep factual features."""
        return factual

    @force_fp32(apply_to=('dosl_vis_embedding_list',))
    def loss_dosl(self,
                  dosl_vis_embedding_list,
                  cls_score_list,
                  labels,
                  pos_assigned_gt_inds_list,
                  gt_domains,
                  dosl_text_anchors,
                  ood_prob_list=None,
                  individual_embedding_list=None,
                  pos_iou_list=None,
                  intraorth_embedding_list=None,
                  style_embedding_list=None,
                  roi_feature_map_list=None,
                  shared_embedding_list=None,
                  vehicle_embedding_list=None,
                  fine_embedding_list=None,
                  gt_nuisance_domains=None,
                  pos_gt_bboxes_list=None,
                  teacher_cls_score_list=None,
                  teacher_logit_scale=None,
                  teacher_dosl_embedding_list=None):
        losses = dict()
        self._pareto_query_group = None
        if not self.use_dosl or dosl_vis_embedding_list is None:
            return losses
        if self.prototype_gradient_split is not None:
            losses.update(self.prototype_gradient_split.last_stats)

        if self.use_data_common_projection:
            # This mode is intentionally inference-structural rather than a
            # new scalar-loss ablation.  Accumulate the empirical visual
            # class geometry during the ordinary training pass, but leave
            # BCE, regression and the calibrated semantic head untouched.
            # The learned checkpoint is therefore directly comparable to the
            # canonical baseline; only the test-time common projection is
            # enabled.
            prototype_embeddings = (
                individual_embedding_list
                if individual_embedding_list is not None
                else dosl_vis_embedding_list)
            self._update_data_common_prototypes(
                prototype_embeddings, labels, pos_assigned_gt_inds_list,
                gt_domains)
            ref = next((x for x in dosl_vis_embedding_list
                        if x is not None and x.numel() > 0),
                       self.fc_cls.weight)
            zero = ref.sum() * 0.0
            losses['loss_dosl_con'] = zero
            losses['loss_dosl_intraorth'] = zero
            losses['data_common_group_count'] = (
                self.data_common_proto_count.gt(0).sum().to(
                    device=ref.device, dtype=ref.dtype).detach())
            return losses

        if self.use_visual_three_branch:
            return self.loss_visual_three_branch(
                dosl_vis_embedding_list, vehicle_embedding_list,
                fine_embedding_list, cls_score_list, labels,
                pos_assigned_gt_inds_list, gt_domains, dosl_text_anchors,
                pos_gt_bboxes_list=pos_gt_bboxes_list,
                intraorth_embedding_list=intraorth_embedding_list,
                gt_nuisance_domains=gt_nuisance_domains,
                pos_iou_list=pos_iou_list)

        scale = self._dosl_scale()
        if scale <= 0.0:
            z = sum(v.sum() for v in dosl_vis_embedding_list) * 0.0
            losses['loss_dosl_con'] = z
            losses['loss_dosl_intraorth'] = z
            return losses

        pos_embeddings = []
        all_embeddings = []
        all_targets = []
        all_negative_scores = []
        pos_individual_embeddings = []
        pos_intraorth_embeddings = []
        pos_style_embeddings = []
        pos_roi_feature_maps = []
        pos_detector_gradients = []
        pos_shared_embeddings = []
        pos_domain_ids = []
        pos_image_ids = []
        pos_quality = []
        pos_instance_ids = []
        pos_teacher_vehicle_scores = []
        pos_student_vehicle_scores = []
        pos_teacher_embeddings = []
        for img_id, img_vis_embedding in enumerate(dosl_vis_embedding_list):
            if img_vis_embedding.numel() == 0:
                continue
            img_labels = labels[img_id]
            bg_label = int(cls_score_list[img_id].shape[-1]) - 1
            if img_vis_embedding.size(0) == img_labels.numel():
                all_embeddings.append(img_vis_embedding)
                # Class index 0 is vehicle and index 1 is background, matching
                # common_logits = [vehicle, background] below.
                all_targets.append((img_labels == bg_label).long())
                # A larger background-minus-vehicle logit identifies a more
                # reliable negative RoI.  Store it only as a detached
                # selection statistic; it never changes the detector loss.
                if (cls_score_list is not None and img_id < len(cls_score_list)
                        and cls_score_list[img_id].size(0) == img_vis_embedding.size(0)
                        and cls_score_list[img_id].size(1) >= 2):
                    all_negative_scores.append((
                        cls_score_list[img_id][:, bg_label].detach().float() -
                        cls_score_list[img_id][:, 0].detach().float()))
                else:
                    all_negative_scores.append(None)
            fg_inds = torch.nonzero(img_labels != bg_label, as_tuple=False).squeeze(-1)
            if fg_inds.numel() == 0:
                continue
            pos_embeddings.append(img_vis_embedding[fg_inds])
            pos_image_ids.append(torch.full((fg_inds.numel(),), int(img_id),
                                             device=img_vis_embedding.device,
                                             dtype=torch.long))
            pos_student_vehicle_scores.append(
                cls_score_list[img_id][fg_inds, 0].float())
            if (teacher_cls_score_list is not None and
                    img_id < len(teacher_cls_score_list)):
                teacher_score = teacher_cls_score_list[img_id].float()
                if teacher_score.size(0) == img_vis_embedding.size(0):
                    pos_teacher_vehicle_scores.append(
                        teacher_score[fg_inds, 0].detach())
            if (teacher_dosl_embedding_list is not None and
                    img_id < len(teacher_dosl_embedding_list)):
                teacher_embedding = teacher_dosl_embedding_list[img_id]
                if (teacher_embedding is not None and
                        teacher_embedding.size(0) == img_vis_embedding.size(0)):
                    pos_teacher_embeddings.append(
                        teacher_embedding[fg_inds].detach().float())
            # Compute the local positive classification gradient in the
            # normalized semantic coordinate system.  This is used only by
            # the new task-tangent IntraOrth backward route; the detector loss
            # itself is untouched and is still evaluated below as usual.
            if (cls_score_list is not None and
                    img_id < len(cls_score_list) and
                    'generic' in dosl_text_anchors and
                    'background' in dosl_text_anchors and
                    cls_score_list[img_id].size(0) == img_vis_embedding.size(0) and
                    cls_score_list[img_id].size(1) == 2):
                task_text = torch.stack((
                    F.normalize(dosl_text_anchors['generic'].to(
                        img_vis_embedding.device), dim=0, eps=1e-6),
                    F.normalize(dosl_text_anchors['background'].to(
                        img_vis_embedding.device), dim=0, eps=1e-6)))
                task_logits = cls_score_list[img_id][fg_inds].float()
                task_prob = task_logits.sigmoid()
                task_target = torch.zeros_like(task_prob)
                task_target[:, 0] = 1.0
                task_grad = (task_prob - task_target) @ task_text
                task_scale = self.logit_scale.exp().detach().to(
                    task_grad.device, task_grad.dtype)
                task_grad = task_grad * task_scale
                task_embedding = F.normalize(
                    img_vis_embedding[fg_inds].float(), dim=-1, eps=1e-6)
                # Account for the derivative of L2 normalization used by the
                # detector before taking its tangent direction.
                task_grad = task_grad - (
                    task_grad * task_embedding).sum(dim=-1, keepdim=True) * task_embedding
                pos_detector_gradients.append(task_grad)
            if (individual_embedding_list is not None and
                    img_id < len(individual_embedding_list)):
                individual = individual_embedding_list[img_id].float()
                if individual.size(0) == img_vis_embedding.size(0):
                    pos_individual_embeddings.append(individual[fg_inds])
            if (intraorth_embedding_list is not None and
                    img_id < len(intraorth_embedding_list)):
                intraorth_emb = intraorth_embedding_list[img_id].float()
                if intraorth_emb.size(0) == img_vis_embedding.size(0):
                    pos_intraorth_embeddings.append(intraorth_emb[fg_inds])
            if (style_embedding_list is not None and
                    img_id < len(style_embedding_list)):
                style_emb = style_embedding_list[img_id]
                if (style_emb is not None and
                        style_emb.size(0) == img_vis_embedding.size(0)):
                    pos_style_embeddings.append(style_emb.float()[fg_inds])
            if (roi_feature_map_list is not None and
                    img_id < len(roi_feature_map_list)):
                roi_feature_map = roi_feature_map_list[img_id]
                if roi_feature_map.size(0) == img_vis_embedding.size(0):
                    pos_roi_feature_maps.append(roi_feature_map[fg_inds])
            if (shared_embedding_list is not None and
                    img_id < len(shared_embedding_list)):
                shared = shared_embedding_list[img_id]
                if shared.size(0) == img_vis_embedding.size(0):
                    pos_shared_embeddings.append(shared[fg_inds])
            if gt_domains is not None and img_id < len(gt_domains):
                gt_domain = torch.as_tensor(
                    gt_domains[img_id], device=img_vis_embedding.device,
                    dtype=torch.long).view(-1)
                assigned_gt = torch.as_tensor(
                    pos_assigned_gt_inds_list[img_id],
                    device=img_vis_embedding.device, dtype=torch.long).view(-1)
                # Positive samples are ordered first by the RCNN sampler.
                if assigned_gt.numel() >= fg_inds.numel() and gt_domain.numel() > 0:
                    assigned_gt = assigned_gt[:fg_inds.numel()].clamp(
                        0, gt_domain.numel() - 1)
                    pos_domain_ids.append(gt_domain[assigned_gt])
                    # ``assigned_gt`` is local to one image.  Offset it so
                    # equal GT indices from separate batch images never share
                    # a prototype.
                    pos_instance_ids.append(
                        assigned_gt + int(img_id) * 1000000)
            if pos_iou_list is not None and img_id < len(pos_iou_list):
                quality = torch.as_tensor(
                    pos_iou_list[img_id], device=img_vis_embedding.device,
                    dtype=img_vis_embedding.dtype).view(-1)
                if quality.numel() >= fg_inds.numel():
                    pos_quality.append(quality[:fg_inds.numel()])

        if not pos_embeddings:
            z = sum(v.sum() for v in dosl_vis_embedding_list) * 0.0
            losses['loss_dosl_con'] = z
            losses['loss_dosl_intraorth'] = z
            losses['loss_dosl_individual'] = z
            if self.dosl_intraorth_mode in (
                    self._LOSO_QUERYPCGRAD_MODE,
                    self._LOSO_QUERY_ACCEPT_MODE):
                losses['pareto_query_group'] = z.detach().new_tensor(-1.0)
                losses['pareto_query_count'] = z.detach().new_zeros(())
                losses['pareto_present_group_count'] = z.detach().new_zeros(())
                losses['pareto_support_group_count'] = z.detach().new_zeros(())
                losses['pareto_support_pair_count'] = z.detach().new_zeros(())
                losses['pareto_zero_intraorth_batch'] = z.detach().new_ones(())
            return losses

        raw_common = torch.cat(pos_embeddings, dim=0).float()
        f_common = F.normalize(raw_common, dim=-1, eps=1e-6)
        if (pos_teacher_embeddings and
                sum(x.size(0) for x in pos_teacher_embeddings) ==
                f_common.size(0)):
            teacher_common = F.normalize(
                torch.cat(pos_teacher_embeddings, dim=0), dim=-1, eps=1e-6)
        else:
            teacher_common = None
        if (pos_image_ids and
                sum(x.numel() for x in pos_image_ids) == f_common.size(0)):
            assigned_image_ids = torch.cat(pos_image_ids)
        else:
            assigned_image_ids = None
        if (pos_intraorth_embeddings and
                sum(x.size(0) for x in pos_intraorth_embeddings) == f_common.size(0)):
            f_intraorth_common = F.normalize(torch.cat(pos_intraorth_embeddings, dim=0), dim=-1, eps=1e-6)
        else:
            f_intraorth_common = f_common
        if (pos_style_embeddings and
                sum(x.size(0) for x in pos_style_embeddings) == f_common.size(0)):
            f_style_common = F.normalize(torch.cat(pos_style_embeddings, dim=0),
                                         dim=-1, eps=1e-6)
        else:
            f_style_common = None
        f_s = F.normalize(dosl_text_anchors['generic'].to(f_common.device), dim=0, eps=1e-6)
        domain = F.normalize(dosl_text_anchors['domain'].to(f_common.device), dim=-1, eps=1e-6)
        domain_residual = F.normalize(dosl_text_anchors['domain_residual'].to(f_common.device), dim=-1, eps=1e-6)

        # Calibrate the common branch on both positive and negative sampled
        # RoIs.  The con/IntraOrth objectives are positive-only, so without this
        # term a generic vehicle projector can also score background highly.
        if (all_embeddings and all_targets and
                not self.visual_projected_common_consistency and
                not self.visual_roi_style_exchange and
                'background' in dosl_text_anchors):
            f_all = F.normalize(torch.cat(all_embeddings, dim=0), dim=-1, eps=1e-6)
            y_all = torch.cat(all_targets, dim=0)
            t_bg = F.normalize(dosl_text_anchors['background'].to(f_all.device), dim=0, eps=1e-6)
            common_logits = torch.stack((f_all @ f_s, f_all @ t_bg), dim=-1)
            loss_common_cls = F.cross_entropy(
                common_logits / max(self.ood_temperature, 1e-6), y_all)
            losses['loss_dosl_common_cls'] = (
                loss_common_cls * self.dosl_lambda_common_cls * scale)
        else:
            losses['loss_dosl_common_cls'] = f_common.sum() * 0.0

        if pos_domain_ids and sum(x.numel() for x in pos_domain_ids) == f_common.size(0):
            assigned_domains = torch.cat(pos_domain_ids)
            missing_domains = assigned_domains < 0
            # The DoSL text anchors may merge semantically redundant fine
            # classes (currently car+suv).  Convert the original dataset
            # domain id to the grouped anchor id before matching residuals.
            group_map = dosl_text_anchors.get('domain_group_map', None)
            if group_map is not None:
                group_map = torch.as_tensor(group_map,
                                            device=assigned_domains.device,
                                            dtype=torch.long)
                assigned_domains = assigned_domains.clamp(
                    min=0, max=group_map.numel() - 1)
                assigned_domains = group_map[assigned_domains]
            assigned_domains = assigned_domains.clamp(
                min=0, max=domain_residual.size(0) - 1)
            if getattr(self, 'preserve_missing_domains', False):
                # Partial coarse labels must not become fine group zero.
                # CON still sees the coarse positive; IntraOrth's valid mask below
                # excludes it. Historical fully-labelled protocols are intact.
                assigned_domains = assigned_domains.masked_fill(missing_domains, -1)
        else:
            assigned_domains = None

        if (self.visual_projected_common_consistency and
                assigned_domains is not None and all_embeddings and
                all_targets):
            # Build a detached between-subtype basis from positive RoI
            # centroids.  Removing this basis defines a common-support view;
            # unlike IntraOrth, the original detector embedding is not projected
            # and inference is not changed.
            group_centers = []
            for group_id in assigned_domains.unique(sorted=True).tolist():
                group_mask = assigned_domains == int(group_id)
                if group_mask.any():
                    group_centers.append(
                        F.normalize(f_common[group_mask].mean(0),
                                    dim=0, eps=1e-6).detach())
            if len(group_centers) >= 2:
                centers = torch.stack(group_centers)
                centered = centers - centers.mean(dim=0, keepdim=True)
                rank = int(torch.linalg.matrix_rank(centered).item())
                if rank > 0:
                    basis = torch.linalg.qr(
                        centered.t(), mode='reduced').Q[:, :rank].detach()
                    f_all = F.normalize(torch.cat(all_embeddings, dim=0).float(),
                                        dim=-1, eps=1e-6)
                    common_view = f_all - (f_all @ basis) @ basis.t()
                    common_view = F.normalize(common_view, dim=-1, eps=1e-6)
                    generic = F.normalize(
                        dosl_text_anchors['generic'].to(
                            common_view.device), dim=0, eps=1e-6)
                    common_logits = self.logit_scale.exp().detach() * (
                        common_view @ generic)
                    targets = 1.0 - torch.cat(all_targets).to(
                        device=common_logits.device,
                        dtype=common_logits.dtype)
                    projected_loss = F.binary_cross_entropy_with_logits(
                        common_logits, targets)
                    losses['loss_dosl_projected_common'] = (
                        projected_loss * self.dosl_lambda_common_cls * scale)
                    losses['projected_common_rank'] = common_view.new_tensor(
                        float(basis.size(1)))
                else:
                    losses['loss_dosl_projected_common'] = f_common.sum() * 0.0
            else:
                losses['loss_dosl_projected_common'] = f_common.sum() * 0.0
        if (pos_instance_ids and
                sum(x.numel() for x in pos_instance_ids) == f_common.size(0)):
            assigned_instances = torch.cat(pos_instance_ids)
        else:
            assigned_instances = None
        if (pos_quality and
                sum(x.numel() for x in pos_quality) == f_common.size(0)):
            assigned_quality = torch.cat(pos_quality).clamp(0.0, 1.0)
        else:
            assigned_quality = None
        if (pos_roi_feature_maps and
                sum(x.size(0) for x in pos_roi_feature_maps) ==
                f_common.size(0)):
            pos_roi_feature_map = torch.cat(pos_roi_feature_maps, dim=0)
        else:
            pos_roi_feature_map = None
        if (pos_detector_gradients and
                sum(x.size(0) for x in pos_detector_gradients) ==
                f_common.size(0)):
            detector_gradient = torch.cat(pos_detector_gradients, dim=0)
        else:
            detector_gradient = None
        if (pos_shared_embeddings and
                sum(x.size(0) for x in pos_shared_embeddings) ==
                f_common.size(0)):
            pos_shared_embedding = torch.cat(pos_shared_embeddings, dim=0)
        else:
            pos_shared_embedding = None

        if (self.visual_roi_style_exchange and
                pos_roi_feature_map is not None and
                assigned_domains is not None and
                pos_roi_feature_map.size(0) == f_common.size(0)):
            # Leave-one-group-out object-level MixStyle.  Each positive RoI
            # keeps its spatial/content pattern, but receives channel mean and
            # scale statistics from the other observed vehicle groups.  Donor
            # statistics are detached so groups cannot collude through the
            # intervention; the source content remains differentiable.
            exchange_terms = []
            exchange_groups = assigned_domains.unique(sorted=True).tolist()
            if len(exchange_groups) >= 2:
                roi_map = pos_roi_feature_map.float()
                for group_id in exchange_groups:
                    source_mask = assigned_domains == int(group_id)
                    donor_mask = ~source_mask
                    if not source_mask.any() or not donor_mask.any():
                        continue
                    source = roi_map[source_mask]
                    donor = roi_map[donor_mask]
                    source_mean = source.mean(dim=(2, 3), keepdim=True).detach()
                    source_std = source.var(
                        dim=(2, 3), unbiased=False,
                        keepdim=True).add(1e-6).sqrt().detach()
                    donor_mean = donor.mean(
                        dim=(0, 2, 3), keepdim=True).detach()
                    donor_std = donor.var(
                        dim=(0, 2, 3), unbiased=False,
                        keepdim=True).add(1e-6).sqrt().detach()
                    exchanged = ((source - source_mean) / source_std *
                                 donor_std + donor_mean)
                    exchanged = exchanged.to(
                        dtype=self.fc_cls.weight.dtype)
                    exchanged = exchanged.flatten(1)
                    for fc in self.shared_fcs:
                        exchanged = self.relu(fc(exchanged))
                    exchanged_embedding = F.normalize(
                        self.fc_cls(exchanged).float(), dim=-1, eps=1e-6)
                    exchanged_logit = (
                        self.logit_scale.exp().detach() *
                        (exchanged_embedding * f_s.unsqueeze(0)).sum(dim=-1))
                    cls_term = F.binary_cross_entropy_with_logits(
                        exchanged_logit,
                        exchanged_logit.new_ones(exchanged_logit.shape))
                    if pos_shared_embedding is not None:
                        original_reg = self.fc_reg(
                            pos_shared_embedding[source_mask].detach().to(
                                dtype=self.fc_reg.weight.dtype))
                        exchanged_reg = self.fc_reg(exchanged)
                        reg_term = F.smooth_l1_loss(
                            exchanged_reg, original_reg)
                        exchange_terms.append(0.5 * (cls_term + reg_term))
                    else:
                        exchange_terms.append(cls_term)
            if exchange_terms:
                exchange_loss = torch.stack(exchange_terms).mean()
                losses['loss_dosl_style_exchange'] = (
                    exchange_loss * self.dosl_lambda_style_exchange * scale)
                losses['style_exchange_group_count'] = f_common.new_tensor(
                    float(len(exchange_terms)))
            else:
                losses['loss_dosl_style_exchange'] = f_common.sum() * 0.0
                losses['style_exchange_group_count'] = f_common.new_zeros(())

        if (self.visual_roi_style_floor_exchange and
                pos_roi_feature_map is not None and
                assigned_domains is not None and
                assigned_instances is not None and
                assigned_quality is not None and
                pos_roi_feature_map.size(0) == f_common.size(0)):
            # Object-level conservative style counterfactual.  Select one
            # highest-IoU RoI for each GT object, exchange only channel
            # statistics across observed vehicle groups, and require the
            # counterfactual vehicle logit to stay above the original logit.
            # There is no BCE-to-one target and no box-regression equality,
            # so useful localization/subtype evidence in the main branch is
            # not explicitly flattened.
            selected = []
            for instance_id in assigned_instances.unique(sorted=True).tolist():
                mask = assigned_instances == int(instance_id)
                idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                if idx.numel() > 0:
                    selected.append(idx[assigned_quality[idx].argmax()])
            if selected:
                selected = torch.stack(selected)
            else:
                selected = torch.empty(0, dtype=torch.long,
                                       device=f_common.device)

            floor_terms = []
            floor_gaps = []
            exchange_groups = assigned_domains[selected].unique(
                sorted=True).tolist() if selected.numel() > 0 else []
            if len(exchange_groups) >= 2:
                roi_map = pos_roi_feature_map.float()
                for group_id in exchange_groups:
                    source_idx = selected[
                        assigned_domains[selected] == int(group_id)]
                    donor_idx = selected[
                        assigned_domains[selected] != int(group_id)]
                    if source_idx.numel() == 0 or donor_idx.numel() == 0:
                        continue
                    source = roi_map[source_idx]
                    donor = roi_map[donor_idx]
                    source_mean = source.mean(
                        dim=(2, 3), keepdim=True).detach()
                    source_std = source.var(
                        dim=(2, 3), unbiased=False,
                        keepdim=True).add(1e-6).sqrt().detach()
                    donor_mean = donor.mean(
                        dim=(0, 2, 3), keepdim=True).detach()
                    donor_std = donor.var(
                        dim=(0, 2, 3), unbiased=False,
                        keepdim=True).add(1e-6).sqrt().detach()
                    exchanged = ((source - source_mean) / source_std *
                                 donor_std + donor_mean)
                    exchanged = exchanged.to(
                        dtype=self.fc_cls.weight.dtype).flatten(1)
                    for fc in self.shared_fcs:
                        exchanged = self.relu(fc(exchanged))
                    exchanged_embedding = F.normalize(
                        self.fc_cls(exchanged).float(), dim=-1, eps=1e-6)
                    score_scale = self.logit_scale.exp().detach()
                    exchanged_logit = score_scale * (
                        exchanged_embedding * f_s.unsqueeze(0)).sum(dim=-1)
                    original_logit = score_scale * (
                        f_common[source_idx].detach() *
                        f_s.unsqueeze(0)).sum(dim=-1)
                    gap = (original_logit - self.dosl_style_floor_margin -
                           exchanged_logit)
                    floor_terms.append(F.relu(gap).mean())
                    floor_gaps.append(gap.detach())
            if floor_terms:
                floor_loss = torch.stack(floor_terms).mean()
                losses['loss_dosl_style_floor'] = (
                    floor_loss * self.dosl_lambda_style_floor_exchange *
                    scale)
                all_gaps = torch.cat(floor_gaps)
                losses['style_floor_group_count'] = f_common.new_tensor(
                    float(len(floor_terms)))
                losses['style_floor_violation_rate'] = (
                    all_gaps.gt(0).float().mean())
                losses['style_floor_gap_mean'] = all_gaps.mean()
                losses['style_floor_instance_count'] = f_common.new_tensor(
                    float(selected.numel()))
            else:
                losses['loss_dosl_style_floor'] = f_common.sum() * 0.0
                losses['style_floor_group_count'] = f_common.new_zeros(())
                losses['style_floor_violation_rate'] = f_common.new_zeros(())
                losses['style_floor_gap_mean'] = f_common.new_zeros(())
                losses['style_floor_instance_count'] = f_common.new_zeros(())

        student_score_scale = self.logit_scale.exp().detach().clamp_min(1e-6)
        if teacher_logit_scale is None:
            teacher_score_scale = student_score_scale
        else:
            teacher_score_scale = teacher_logit_scale.detach().to(
                f_common.device, dtype=f_common.dtype).clamp_min(1e-6)
        student_vehicle_score = (
            torch.cat(pos_student_vehicle_scores) / student_score_scale
            if pos_student_vehicle_scores and
            sum(x.numel() for x in pos_student_vehicle_scores) == f_common.size(0)
            else None)
        teacher_vehicle_score = (
            torch.cat(pos_teacher_vehicle_scores) / teacher_score_scale
            if pos_teacher_vehicle_scores and
            sum(x.numel() for x in pos_teacher_vehicle_scores) == f_common.size(0)
            else None)
        protected_by_pos = torch.zeros(
            f_common.size(0), dtype=torch.bool, device=f_common.device)
        floor_violated_by_pos = protected_by_pos.clone()
        floor_zero = f_common.sum() * 0.0
        losses['loss_vehicle_floor'] = floor_zero
        losses['protect_floor_raw'] = floor_zero.detach()
        losses['protect_violation_rate'] = floor_zero.detach()
        losses['protect_gap_mean'] = floor_zero.detach()
        losses['protect_count'] = floor_zero.detach()
        losses['loss_teacher_vehicle_floor'] = floor_zero
        losses['teacher_floor_pos_raw'] = floor_zero.detach()
        losses['teacher_floor_neg_raw'] = floor_zero.detach()
        losses['teacher_floor_pos_violation_rate'] = floor_zero.detach()
        losses['teacher_floor_neg_violation_rate'] = floor_zero.detach()
        losses['teacher_floor_pos_count'] = floor_zero.detach()
        losses['teacher_floor_neg_count'] = floor_zero.detach()
        if (self.dosl_lambda_vehicle_floor > 0.0 and
                teacher_cls_score_list is not None and
                cls_score_list is not None):
            teacher_floor_pos_terms = []
            teacher_floor_neg_terms = []
            teacher_floor_pos_violations = []
            teacher_floor_neg_violations = []
            teacher_floor_pos_count = 0
            teacher_floor_neg_count = 0
            if self.dosl_vehicle_floor_mode not in (
                    'pos_neg', 'positive_only', 'negative_only'):
                raise ValueError(
                    'Unsupported dosl_vehicle_floor_mode: '
                    f'{self.dosl_vehicle_floor_mode}')
            for img_id, student_scores in enumerate(cls_score_list):
                if img_id >= len(teacher_cls_score_list):
                    continue
                teacher_scores = teacher_cls_score_list[img_id]
                if (student_scores is None or teacher_scores is None or
                        student_scores.size(0) != teacher_scores.size(0) or
                        student_scores.size(1) < 1 or
                        teacher_scores.size(1) < 1):
                    continue
                img_labels = labels[img_id]
                if img_labels.numel() != student_scores.size(0):
                    continue
                bg_label = int(student_scores.size(1)) - 1
                pos_mask = img_labels != bg_label
                neg_mask = img_labels == bg_label
                student_vehicle = (
                    student_scores[:, 0].float() / student_score_scale)
                teacher_vehicle = (
                    teacher_scores[:, 0].detach().float() /
                    teacher_score_scale)
                gap = student_vehicle - teacher_vehicle
                if (self.dosl_vehicle_floor_mode in
                        ('pos_neg', 'positive_only') and pos_mask.any()):
                    pos_gap = gap[pos_mask]
                    pos_violation = F.relu(-pos_gap)
                    teacher_floor_pos_terms.append(
                        pos_violation.square().mean())
                    teacher_floor_pos_violations.append(
                        (pos_gap < 0).float().mean())
                    teacher_floor_pos_count += int(pos_mask.sum().item())
                if (self.dosl_vehicle_floor_mode in
                        ('pos_neg', 'negative_only') and neg_mask.any()):
                    neg_gap = gap[neg_mask]
                    neg_violation = F.relu(neg_gap)
                    teacher_floor_neg_terms.append(
                        neg_violation.square().mean())
                    teacher_floor_neg_violations.append(
                        (neg_gap > 0).float().mean())
                    teacher_floor_neg_count += int(neg_mask.sum().item())
            teacher_floor_terms = []
            if teacher_floor_pos_terms:
                pos_raw = torch.stack(teacher_floor_pos_terms).mean()
                teacher_floor_terms.append(pos_raw)
                losses['teacher_floor_pos_raw'] = pos_raw.detach()
                losses['teacher_floor_pos_violation_rate'] = (
                    torch.stack(teacher_floor_pos_violations).mean().detach())
                losses['teacher_floor_pos_count'] = f_common.new_tensor(
                    float(teacher_floor_pos_count)).detach()
            if teacher_floor_neg_terms:
                neg_raw = torch.stack(teacher_floor_neg_terms).mean()
                teacher_floor_terms.append(neg_raw)
                losses['teacher_floor_neg_raw'] = neg_raw.detach()
                losses['teacher_floor_neg_violation_rate'] = (
                    torch.stack(teacher_floor_neg_violations).mean().detach())
                losses['teacher_floor_neg_count'] = f_common.new_tensor(
                    float(teacher_floor_neg_count)).detach()
            if teacher_floor_terms:
                teacher_floor_raw = torch.stack(teacher_floor_terms).mean()
                losses['loss_teacher_vehicle_floor'] = (
                    teacher_floor_raw * self.dosl_lambda_vehicle_floor * scale)
        losses['loss_teacher_vehicle_rank'] = floor_zero
        losses['teacher_rank_raw'] = floor_zero.detach()
        losses['teacher_rank_violation_rate'] = floor_zero.detach()
        losses['teacher_rank_pair_count'] = floor_zero.detach()
        losses['teacher_rank_teacher_margin'] = floor_zero.detach()
        losses['teacher_rank_student_margin'] = floor_zero.detach()
        if (self.dosl_lambda_teacher_rank > 0.0 and
                teacher_cls_score_list is not None and
                cls_score_list is not None):
            rank_terms = []
            rank_violations = []
            rank_teacher_margins = []
            rank_student_margins = []
            rank_pair_count = 0
            for img_id, student_scores in enumerate(cls_score_list):
                if img_id >= len(teacher_cls_score_list):
                    continue
                teacher_scores = teacher_cls_score_list[img_id]
                if (student_scores is None or teacher_scores is None or
                        student_scores.size(0) != teacher_scores.size(0) or
                        student_scores.size(1) < 1 or
                        teacher_scores.size(1) < 1):
                    continue
                img_labels = labels[img_id]
                if img_labels.numel() != student_scores.size(0):
                    continue
                bg_label = int(student_scores.size(1)) - 1
                pos_mask = img_labels != bg_label
                neg_mask = img_labels == bg_label

                # Preserve the teacher's real detector ordering, not its
                # absolute vehicle logit.  The hard negative is selected by
                # the frozen teacher, so the student cannot satisfy this loss
                # by merely following its own current mistakes.
                teacher_vehicle = teacher_scores[:, 0].detach().float()
                student_vehicle = student_scores[:, 0].float()
                if self.dosl_teacher_rank_mode == 'hardneg_ceiling':
                    if not neg_mask.any():
                        continue
                    neg_indices = torch.nonzero(
                        neg_mask, as_tuple=False).squeeze(-1)
                    hard_neg = neg_indices[
                        teacher_vehicle[neg_indices].argmax()]
                    violation = F.relu(
                        student_vehicle[hard_neg] -
                        teacher_vehicle[hard_neg])
                    rank_terms.append(violation.square())
                    rank_violations.append((violation > 0).float())
                    rank_teacher_margins.append(teacher_vehicle[hard_neg])
                    rank_student_margins.append(student_vehicle[hard_neg])
                    rank_pair_count += 1
                    continue

                if not (pos_mask.any() and neg_mask.any()):
                    continue
                neg_indices = torch.nonzero(
                    neg_mask, as_tuple=False).squeeze(-1)
                hard_neg = neg_indices[teacher_vehicle[neg_indices].argmax()]
                teacher_margin = (
                    teacher_vehicle[pos_mask] -
                    teacher_vehicle[hard_neg])
                student_margin = (
                    student_vehicle[pos_mask] -
                    student_vehicle[hard_neg])
                if self.dosl_teacher_rank_mode == \
                        'highconf_pos_hardneg_margin':
                    highconf_thr = teacher_margin.detach().mean().clamp_min(
                        0.0)
                    highconf_mask = teacher_margin.detach() > highconf_thr
                    if not highconf_mask.any():
                        continue
                    teacher_margin = teacher_margin[highconf_mask]
                    student_margin = student_margin[highconf_mask]
                elif self.dosl_teacher_rank_mode != 'pos_hardneg_margin':
                    raise ValueError(
                        'Unsupported dosl_teacher_rank_mode: '
                        f'{self.dosl_teacher_rank_mode}')
                violation = F.relu(teacher_margin - student_margin)
                rank_terms.append(violation.square().mean())
                rank_violations.append((violation > 0).float().mean())
                rank_teacher_margins.append(teacher_margin.mean())
                rank_student_margins.append(student_margin.mean())
                rank_pair_count += int(teacher_margin.numel())
            if rank_terms:
                rank_raw = torch.stack(rank_terms).mean()
                losses['loss_teacher_vehicle_rank'] = (
                    rank_raw * self.dosl_lambda_teacher_rank * scale)
                losses['teacher_rank_raw'] = rank_raw.detach()
                losses['teacher_rank_violation_rate'] = (
                    torch.stack(rank_violations).mean().detach())
                losses['teacher_rank_pair_count'] = f_common.new_tensor(
                    float(rank_pair_count)).detach()
                losses['teacher_rank_teacher_margin'] = (
                    torch.stack(rank_teacher_margins).mean().detach())
                losses['teacher_rank_student_margin'] = (
                    torch.stack(rank_student_margins).mean().detach())
        if (student_vehicle_score is not None and
                teacher_vehicle_score is not None and
                assigned_domains is not None and
                assigned_instances is not None and
                assigned_quality is not None and
                self.dosl_protected_domain_ids):
            protected_ids = torch.as_tensor(
                self.dosl_protected_domain_ids, device=f_common.device,
                dtype=assigned_domains.dtype)
            protected_by_pos = (
                assigned_domains[:, None] == protected_ids[None, :]).any(dim=1)
            floor_violated_by_pos = (
                protected_by_pos &
                (student_vehicle_score < teacher_vehicle_score))
            best_indices = []
            for instance_id in assigned_instances.unique(sorted=True).tolist():
                mask = assigned_instances == int(instance_id)
                idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                best_indices.append(idx[assigned_quality[idx].argmax()])
            best_indices = torch.stack(best_indices)
            protected_best = best_indices[protected_by_pos[best_indices]]
            if protected_best.numel() > 0:
                group_terms = []
                gaps = teacher_vehicle_score - student_vehicle_score
                for domain_id in protected_ids.unique(sorted=True).tolist():
                    group_mask = (
                        assigned_domains[protected_best] == int(domain_id))
                    if group_mask.any():
                        group_gap = gaps[protected_best[group_mask]]
                        group_terms.append(F.relu(group_gap).square().mean())
                floor_raw = torch.stack(group_terms).mean()
                losses['loss_vehicle_floor'] = (
                    floor_raw * self.dosl_lambda_con * scale)
                selected_gap = gaps[protected_best]
                losses['protect_floor_raw'] = floor_raw.detach()
                losses['protect_violation_rate'] = (
                    (selected_gap > 0).float().mean().detach())
                losses['protect_gap_mean'] = selected_gap.mean().detach()
                losses['protect_count'] = protected_best.new_tensor(
                    float(protected_best.numel()), dtype=f_common.dtype)


        # Update known-class visual prototypes from labelled positives.  This
        # is used only for inference uncertainty and has no gradient path.
        if (individual_embedding_list is not None and pos_individual_embeddings
                and assigned_domains is not None):
            f_individual_pos = F.normalize(
                torch.cat(pos_individual_embeddings, dim=0), dim=-1, eps=1e-6)
            with torch.no_grad():
                for domain_id in assigned_domains.unique().tolist():
                    if domain_id < 0 or domain_id >= self.id_proto_count.numel():
                        continue
                    mask = assigned_domains == int(domain_id)
                    self.id_proto_sum[int(domain_id)] += f_individual_pos[mask].sum(dim=0)
                    self.id_proto_count[int(domain_id)] += mask.sum().to(self.id_proto_count.dtype)
        else:
            f_individual_pos = None

        con_embedding = (f_individual_pos if self.dosl_con_on_individual and
                         f_individual_pos is not None else f_common)
        intraorth_embedding = con_embedding
        image_mode = (self.dosl_intraorth_mode == 'image_mean' and
                      assigned_image_ids is not None and
                      assigned_domains is not None)
        if self.dosl_intraorth_mode == 'detached_classifier_intraorth':
            intraorth_embedding = f_intraorth_common
        if image_mode:
            # Match DoSL's image-level embedding: aggregate positive RoIs from
            # each image before applying either objective.  This prevents a
            # car/suv/bus RoI from being mistaken for a domain style vector in
            # a mixed multi-object scene.
            image_common, image_residual = [], []
            for image_id in assigned_image_ids.unique(sorted=True).tolist():
                mask = assigned_image_ids == int(image_id)
                image_common.append(f_common[mask].mean(dim=0))
                image_residual.append(domain_residual[assigned_domains[mask]].mean(dim=0))
            con_embedding = F.normalize(torch.stack(image_common), dim=-1, eps=1e-6)
            intraorth_embedding = con_embedding
            image_residual = F.normalize(torch.stack(image_residual), dim=-1, eps=1e-6)
            sim_generic = (con_embedding * f_s.unsqueeze(0)).sum(dim=-1)
            target_sim = 1.0 - float(self.dosl_con_margin)
            loss_con = F.relu(target_sim - sim_generic).pow(2).mean()
            # Image residuals are already vehicle-subtracted text anchors.
            loss_intraorth = ((intraorth_embedding * image_residual).sum(dim=-1)).pow(2).mean()
            losses['intraorth_image_count'] = torch.tensor(
                float(con_embedding.size(0)), device=con_embedding.device)
            losses['intraorth_valid_count'] = torch.tensor(
                float(f_common.size(0)), device=con_embedding.device)
            losses['intraorth_class_count'] = torch.tensor(
                float(domain_residual.size(0)), device=con_embedding.device)
            losses['intraorth_abs_mean'] = ((f_common * domain_residual[assigned_domains]).sum(dim=-1)).abs().mean().detach()
        if self.dosl_intraorth_mode == 'projected_common':
            # Analytical debiasing: subtract the projection of each visual
            # ROI onto the fine-class residual subspace before applying the
            # vehicle consistency objective.  This is the direct geometric
            # realization of "subtract then orthogonalize"; the detector's
            # original classification branch remains untouched.
            residual_basis = torch.linalg.qr(
                domain_residual.t(), mode='reduced').Q.t()
            residual_component = (con_embedding @ residual_basis.t()) @ residual_basis
            con_embedding = F.normalize(
                con_embedding - residual_component, dim=-1, eps=1e-6)
        if (self.dosl_intraorth_mode ==
                'instance_topquality_projectedcommon_relative_square' and
                assigned_domains is not None):
            # Matched subtract-then-align: each positive RoI is first
            # analytically stripped of *its own GT group's* text-residual
            # component, and only that debiased representation is pulled to
            # ``vehicle``.  Unlike ``projected_common``, this neither removes
            # all four residual directions nor needs a learned gate.  The
            # original feature remains the IntraOrth source below, so the explicit
            # zero-projection constraint and the vehicle alignment have
            # distinct, complementary roles.
            matched_raw = dosl_text_anchors.get(
                'domain_residual_raw', domain_residual).to(f_common.device)
            matched_raw = matched_raw[assigned_domains]
            matched_direction = F.normalize(matched_raw, dim=-1, eps=1e-6)
            matched_component = (con_embedding * matched_direction).sum(
                dim=-1, keepdim=True) * matched_direction
            con_embedding = F.normalize(
                con_embedding - matched_component, dim=-1, eps=1e-6)
        # Default DoSL consistency uses all positive samples.  The matched
        # top-quality mode instead gives every GT object exactly one clean
        # semantic observation, mirroring object-level IntraOrth.  This prevents
        # objects with many partial proposals from dominating the vehicle
        # alignment merely because of the sampler's multiplicity.
        con_loss_embedding = con_embedding
        if (self.dosl_intraorth_mode in (
                'instance_topquality_conintraorth_relative_square',
                'instance_topquality_con_only',
                'instance_topquality_visualprototype_conmatched_relative_square') and
                assigned_instances is not None and assigned_quality is not None):
            con_values = []
            for instance_id in assigned_instances.unique(sorted=True).tolist():
                mask = assigned_instances == int(instance_id)
                idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                best = idx[assigned_quality[idx].argmax()]
                con_values.append(con_embedding[best])
            con_loss_embedding = F.normalize(torch.stack(con_values), dim=-1,
                                             eps=1e-6)
            losses['con_instance_count'] = torch.tensor(
                float(con_loss_embedding.size(0)), device=con_embedding.device)
        elif (self.dosl_intraorth_mode ==
                'instance_topquality_visualprototype_conmean_relative_square' and
                assigned_instances is not None):
            # Instance pooling supplies CON with one robust semantic view per
            # GT without letting objects with many sampled proposals dominate.
            # IntraOrth remains on the best-localized RoI below, where localisation
            # purity matters more than averaging.
            con_values = []
            for instance_id in assigned_instances.unique(sorted=True).tolist():
                mask = assigned_instances == int(instance_id)
                con_values.append(con_embedding[mask].mean(dim=0))
            con_loss_embedding = F.normalize(torch.stack(con_values), dim=-1,
                                             eps=1e-6)
            losses['con_instance_count'] = torch.tensor(
                float(con_loss_embedding.size(0)), device=con_embedding.device)
        if (self.dosl_intraorth_mode ==
                'instance_topquality_replaceddebiasedcon_relative_square' and
                assigned_instances is not None and assigned_quality is not None and
                assigned_domains is not None):
            # Preserve vehicle alignment for every positive RoI, but make the
            # one cleanest observation of each GT explicitly residual-free
            # before its vehicle match.  This is a local subtract-then-align
            # operation: partial/context proposals retain the calibrated
            # baseline objective rather than being globally reparameterized.
            con_loss_embedding = con_embedding.clone()
            raw = dosl_text_anchors.get(
                'domain_residual_raw', domain_residual).to(f_common.device)
            replaced = []
            for instance_id in assigned_instances.unique(sorted=True).tolist():
                mask = assigned_instances == int(instance_id)
                idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                best = idx[assigned_quality[idx].argmax()]
                direction = F.normalize(raw[assigned_domains[best]], dim=0,
                                        eps=1e-6)
                feat = con_embedding[best]
                con_loss_embedding[best] = F.normalize(
                    feat - (feat * direction).sum() * direction,
                    dim=0, eps=1e-6)
                replaced.append(best)
            losses['con_debiased_instance_count'] = torch.tensor(
                float(len(replaced)), device=con_embedding.device)
        if (self.dosl_intraorth_mode == 'dmg_groupbalanced_con' and
                assigned_domains is not None):
            # Give every observed fine-group one equal contribution to the
            # shared vehicle prototype, independent of proposal count.
            balanced_centroids = []
            for group_id in assigned_domains.unique(sorted=True).tolist():
                group_mask = assigned_domains == int(group_id)
                if group_mask.any():
                    balanced_centroids.append(
                        F.normalize(con_loss_embedding[group_mask].mean(dim=0),
                                    dim=0, eps=1e-6))
            if balanced_centroids:
                con_loss_embedding = torch.stack(balanced_centroids)
                losses['con_group_count'] = torch.tensor(
                    float(len(balanced_centroids)), device=f_common.device)
        if self.dosl_con_mode == 'uncertainty_weighted_topquality':
            # Hard-positive, uncertainty-weighted CON.
            #
            # A uniform positive-only CON spends most of its gradient on
            # already solved car/bus RoIs and can rotate the representation
            # of easy known classes.  The useful signal for a held-out fine
            # class is the *ambiguous but still vehicle-like* part of the
            # known manifold.  Select one highest-IoU RoI per GT, estimate
            # subtype uncertainty from the frozen semantic anchors, and use
            # that detached uncertainty as the only sample weight.
            #
            # The weight is normalized by its batch sum, so this is not a
            # hidden loss-scale sweep.  Easy, confidently identified objects
            # remain under the detector CE; uncertain vehicle positives get
            # the CON update that is relevant to OOD recall.
            loss_con = f_common.sum() * 0.0
            losses['con_uncertain_instance_count'] = f_common.new_tensor(0.0)
            losses['con_uncertain_weight_mean'] = f_common.new_tensor(0.0)
            losses['con_uncertain_entropy'] = f_common.new_tensor(0.0)
            if (assigned_instances is not None and
                    assigned_quality is not None and
                    'domain' in dosl_text_anchors):
                selected = []
                for instance_id in assigned_instances.unique(sorted=True).tolist():
                    mask = assigned_instances == int(instance_id)
                    indices = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                    if indices.numel() > 0:
                        selected.append(indices[assigned_quality[indices].argmax()])
                if selected:
                    selected = torch.stack(selected)
                    selected_embedding = F.normalize(
                        con_embedding[selected], dim=-1, eps=1e-6)
                    selected_generic = (
                        selected_embedding * f_s.unsqueeze(0)).sum(dim=-1)
                    selected_domain = F.normalize(
                        dosl_text_anchors['domain'].to(
                            selected_embedding.device), dim=-1, eps=1e-6)
                    subtype_logits = selected_embedding @ selected_domain.t()
                    subtype_prob = F.softmax(
                        subtype_logits / max(self.ood_temperature, 1e-6),
                        dim=-1)
                    entropy = -(
                        subtype_prob *
                        subtype_prob.clamp_min(1e-8).log()).sum(dim=-1)
                    entropy = entropy / float(
                        np.log(max(subtype_prob.size(-1), 2)))
                    ambiguity = 1.0 - subtype_prob.max(dim=-1).values
                    # Generic evidence gates out weak/poorly localized
                    # positives; it is detached and therefore cannot be
                    # gamed by the auxiliary objective.
                    vehicle_evidence = selected_generic.clamp_min(0.0)
                    weights = (entropy * ambiguity *
                               vehicle_evidence).detach()
                    if float(weights.sum().item()) <= 1e-8:
                        weights = torch.ones_like(weights)
                    weights = weights / weights.sum().clamp_min(1e-6)
                    selected_sim = selected_generic
                    # Preserve the established linear CON scalar while
                    # changing only which clean GT observations contribute.
                    loss_con = ((1.0 - selected_sim) * weights).sum()
                    losses['con_uncertain_instance_count'] = f_common.new_tensor(
                        float(selected.numel()))
                    losses['con_uncertain_weight_mean'] = weights.mean().detach()
                    losses['con_uncertain_entropy'] = entropy.mean().detach()
            else:
                loss_con = (1.0 - (
                    con_embedding * f_s.unsqueeze(0)).sum(dim=-1)).mean()
        elif self.dosl_con_mode == 'head_virtual_logit_consistency':
            # Head-only virtual vehicle consistency.
            #
            # Feature-level CON/IntraOrth changed the shared RoI geometry and
            # repeatedly damaged the detector.  This variant leaves every
            # real RoI feature detached and trains only ``fc_cls`` on
            # synthetic points between fine-group prototypes.  The target is
            # the endpoint detector margin, so the classifier becomes smooth
            # between observed vehicle subtypes without pulling either
            # endpoint toward a text vector.
            loss_con = f_common.sum() * 0.0
            losses['virtual_pair_count'] = f_common.new_tensor(0.0)
            losses['virtual_group_count'] = f_common.new_tensor(0.0)
            losses['virtual_consistency_raw'] = f_common.new_tensor(0.0)
            if (pos_shared_embedding is not None and
                    assigned_domains is not None and
                    assigned_instances is not None and
                    assigned_quality is not None and
                    'generic' in dosl_text_anchors and
                    'background' in dosl_text_anchors):
                object_features, object_domains = [], []
                for instance_id in assigned_instances.unique(sorted=True).tolist():
                    instance_mask = assigned_instances == int(instance_id)
                    indices = torch.nonzero(
                        instance_mask, as_tuple=False).squeeze(-1)
                    if indices.numel() == 0:
                        continue
                    best = indices[assigned_quality[indices].argmax()]
                    object_features.append(pos_shared_embedding[best].float())
                    object_domains.append(assigned_domains[best])
                if object_features:
                    object_features = torch.stack(object_features)
                    object_domains = torch.stack(object_domains).long()
                    group_features = []
                    for group_id in object_domains.unique(sorted=True).tolist():
                        group_mask = object_domains == int(group_id)
                        group_features.append(
                            object_features[group_mask].mean(dim=0))
                    if len(group_features) >= 2:
                        group_features = torch.stack(group_features)
                        task_text = F.normalize(torch.stack((
                            dosl_text_anchors['generic'].to(
                                group_features.device),
                            dosl_text_anchors['background'].to(
                                group_features.device))), dim=-1, eps=1e-6)
                        logit_scale = self.logit_scale.exp().detach()
                        pair_losses = []
                        for left_id in range(group_features.size(0)):
                            for right_id in range(left_id + 1,
                                                   group_features.size(0)):
                                # Endpoints are detached: only the semantic
                                # classifier matrix can receive this
                                # auxiliary gradient.
                                left = group_features[left_id].detach()
                                right = group_features[right_id].detach()
                                mixed = 0.5 * (left + right)
                                endpoint_emb = F.normalize(torch.stack((
                                    F.linear(left, self.fc_cls.weight,
                                             self.fc_cls.bias),
                                    F.linear(right, self.fc_cls.weight,
                                             self.fc_cls.bias))), dim=-1,
                                                           eps=1e-6)
                                mixed_emb = F.normalize(
                                    F.linear(mixed, self.fc_cls.weight,
                                             self.fc_cls.bias), dim=0,
                                    eps=1e-6)
                                endpoint_logits = logit_scale * (
                                    endpoint_emb @ task_text.t())
                                mixed_logits = logit_scale * (
                                    mixed_emb @ task_text.t())
                                target = endpoint_logits.detach().mean(dim=0)
                                # Keep the vehicle/background margin
                                # continuous, while retaining the endpoint
                                # background reference.  A smooth L1 loss is
                                # bounded and does not introduce a margin
                                # hyperparameter.
                                pair_losses.append(F.smooth_l1_loss(
                                    mixed_logits, target, beta=1.0))
                        if pair_losses:
                            loss_con = torch.stack(pair_losses).mean()
                            losses['virtual_pair_count'] = f_common.new_tensor(
                                float(len(pair_losses)))
                            losses['virtual_group_count'] = f_common.new_tensor(
                                float(group_features.size(0)))
                            losses['virtual_consistency_raw'] = (
                                loss_con.detach())
        elif self.dosl_con_mode == 'task_null_group_mean':
            # Task-nullspace group-mean invariance.
            #
            # Text CON/IntraOrth act directly on the semantic embedding and can
            # therefore rotate the vehicle/background decision direction.
            # Here we work on the shared RoI feature instead.  First build
            # one clean vote per GT object, then one mean per observed fine
            # group.  Only differences between those group means are
            # penalized, so a global feature translation cannot satisfy the
            # objective by itself.
            #
            # The detector task subspace is spanned by the two semantic
            # directions (vehicle/background) and the box-regression rows.
            # We remove that subspace analytically and align group means only
            # in its orthogonal complement.  Consequently the auxiliary
            # gradient is first-order invisible to the detector's calibrated
            # score and box directions; shape/detail needed by the detector
            # is not explicitly erased.
            loss_con = f_common.sum() * 0.0
            losses['null_group_count'] = f_common.new_tensor(0.0)
            losses['null_task_rank'] = f_common.new_tensor(0.0)
            losses['null_group_raw'] = f_common.new_tensor(0.0)
            if (pos_shared_embedding is not None and
                    assigned_domains is not None and
                    assigned_instances is not None and
                    assigned_quality is not None):
                object_features, object_domains = [], []
                for instance_id in assigned_instances.unique(sorted=True).tolist():
                    instance_mask = assigned_instances == int(instance_id)
                    indices = torch.nonzero(
                        instance_mask, as_tuple=False).squeeze(-1)
                    if indices.numel() == 0:
                        continue
                    best = indices[assigned_quality[indices].argmax()]
                    object_features.append(pos_shared_embedding[best].float())
                    object_domains.append(assigned_domains[best])
                if object_features:
                    object_features = torch.stack(object_features)
                    object_domains = torch.stack(object_domains).long()
                    group_means = []
                    for group_id in object_domains.unique(sorted=True).tolist():
                        group_mask = object_domains == int(group_id)
                        group_means.append(object_features[group_mask].mean(dim=0))
                    if len(group_means) >= 2:
                        group_means = torch.stack(group_means)
                        centered = group_means - group_means.mean(dim=0,
                                                                   keepdim=True)
                        # Build a detached detector-task basis in the shared
                        # feature coordinates.  The basis is recomputed from
                        # current head weights but never receives gradients.
                        task_dirs = []
                        if ('generic' in dosl_text_anchors and
                                'background' in dosl_text_anchors):
                            task_text = torch.stack((
                                F.normalize(dosl_text_anchors['generic'].to(
                                    centered.device), dim=0, eps=1e-6),
                                F.normalize(dosl_text_anchors['background'].to(
                                    centered.device), dim=0, eps=1e-6)))
                            task_dirs.append(self.fc_cls.weight.detach().float().t().matmul(
                                task_text.t()))
                        if self.fc_reg is not None and hasattr(
                                self.fc_reg, 'weight'):
                            task_dirs.append(self.fc_reg.weight.detach().float().t())
                        if task_dirs:
                            task_matrix = torch.cat(task_dirs, dim=1)
                            task_basis = torch.linalg.qr(
                                task_matrix, mode='reduced').Q.detach()
                            task_rank = int(task_basis.size(1))
                            nuisance = centered - (
                                centered @ task_basis) @ task_basis.t()
                        else:
                            task_rank = 0
                            nuisance = centered
                        # Normalise by detached observed group spread.  This
                        # keeps the loss scale stable across batches without
                        # introducing a new tunable coefficient.
                        denom = centered.square().mean().detach().clamp_min(1e-6)
                        loss_con = nuisance.square().mean() / denom
                        losses['null_group_count'] = f_common.new_tensor(
                            float(len(group_means)))
                        losses['null_task_rank'] = f_common.new_tensor(
                            float(task_rank))
                        losses['null_group_raw'] = loss_con.detach()
            # ``sim_generic`` is still computed below for diagnostics, but
            # the nullspace objective above is the complete CON value.
        elif self.dosl_con_mode in (
                'endpoint_preserving_mix',
                'endpoint_onesided_linear'):
            # Build one visual endpoint per present fine-group.  A GT object
            # contributes at most one vote (its highest-IoU positive RoI), and
            # each group contributes at most one prototype.  This removes the
            # proposal-count bias that made earlier pairwise CON variants
            # unstable on mixed scenes.
            endpoint_groups = {}
            if (assigned_domains is not None and
                    assigned_instances is not None and
                    assigned_quality is not None):
                valid_endpoint = (
                    (assigned_domains >= 0) &
                    (assigned_domains < int(domain_residual.size(0))))
                for group_id in assigned_domains[valid_endpoint].unique(
                        sorted=True).tolist():
                    group_mask = valid_endpoint & (
                        assigned_domains == int(group_id))
                    object_rows = []
                    for instance_id in assigned_instances[group_mask].unique(
                            sorted=True).tolist():
                        instance_mask = group_mask & (
                            assigned_instances == int(instance_id))
                        indices = torch.nonzero(
                            instance_mask, as_tuple=False).squeeze(-1)
                        if indices.numel() == 0:
                            continue
                        best = indices[assigned_quality[indices].argmax()]
                        object_rows.append(con_loss_embedding[best])
                    if object_rows:
                        endpoint_groups[int(group_id)] = F.normalize(
                            torch.stack(object_rows).mean(dim=0),
                            dim=0, eps=1e-6)

            # Only a missing group may fall back to history.  The history is
            # indexed by the already-mapped group IDs (car+suv share group 0),
            # so no raw five-class ID can be mixed with the four group IDs.
            if hasattr(self, 'intraorth_group_proto_count') and hasattr(
                    self, 'intraorth_group_proto_sum'):
                max_groups = min(int(domain_residual.size(0)),
                                 int(self.intraorth_group_proto_count.numel()))
                for group_id in range(max_groups):
                    if group_id in endpoint_groups:
                        continue
                    if float(self.intraorth_group_proto_count[group_id].item()) > 0:
                        endpoint_groups[group_id] = F.normalize(
                            (self.intraorth_group_proto_sum[group_id] /
                             self.intraorth_group_proto_count[group_id].clamp_min(
                                 1.0)).to(
                                     con_loss_embedding.device,
                                     dtype=con_loss_embedding.dtype),
                            dim=0, eps=1e-6).detach()

            endpoint_ids = sorted(endpoint_groups)
            pair_terms, pair_weights = [], []
            for left_pos, left_id in enumerate(endpoint_ids):
                for right_id in endpoint_ids[left_pos + 1:]:
                    left = endpoint_groups[left_id]
                    right = endpoint_groups[right_id]
                    # The virtual sample lies on the chord between two
                    # observed subtype endpoints.  The symmetric variant
                    # updates both endpoints and was found to damage known
                    # class calibration.  The one-sided variant updates only
                    # the endpoint with weaker current vehicle support; the
                    # stronger endpoint is a detached teacher.
                    left_score = (left.detach() * f_s).sum()
                    right_score = (right.detach() * f_s).sum()
                    if self.dosl_con_mode == 'endpoint_onesided_linear':
                        if bool(left_score <= right_score):
                            low, high = left, right
                        else:
                            low, high = right, left
                        midpoint = F.normalize(
                            low + high.detach(), dim=0, eps=1e-6)
                        pair_terms.append(1.0 - (midpoint * f_s).sum())
                    else:
                        midpoint_left = F.normalize(
                            left + right.detach(), dim=0, eps=1e-6)
                        midpoint_right = F.normalize(
                            right + left.detach(), dim=0, eps=1e-6)
                        loss_left = 1.0 - (midpoint_left * f_s).sum()
                        loss_right = 1.0 - (midpoint_right * f_s).sum()
                        pair_terms.append(0.5 * (loss_left + loss_right))
                    # Equal pair votes are deliberate: this is a structural
                    # class-balancing rule, not another tunable coefficient.
                    pair_weights.append(
                        (1.0 - (left.detach() * right.detach()).sum()
                         ).clamp_min(1e-4))

            if pair_terms:
                pair_values = torch.stack(pair_terms)
                weights = torch.stack(pair_weights).to(
                    pair_values.device, pair_values.dtype)
                loss_con = (pair_values * weights).sum() / (
                    weights.sum().clamp_min(1e-6))
            else:
                # Early batches may expose a single group.  Preserve the
                # canonical positive-only CON until a second endpoint exists.
                loss_con = (1.0 - (
                    con_loss_embedding * f_s.unsqueeze(0)).sum(dim=-1)).mean()
            losses['con_mix_pair_count'] = f_common.new_tensor(
                float(len(pair_terms)))
            losses['con_mix_group_count'] = f_common.new_tensor(
                float(len(endpoint_ids)))
            losses['con_mix_raw'] = loss_con.detach()

            # Update the detached group memory after constructing the current
            # loss.  It is used only when a later batch lacks that group.
            if endpoint_groups and hasattr(self, 'intraorth_group_proto_sum'):
                with torch.no_grad():
                    for group_id, prototype in endpoint_groups.items():
                        if (assigned_domains is not None and
                                group_id in assigned_domains.unique().tolist()):
                            self.intraorth_group_proto_sum[group_id].add_(
                                prototype.detach())
                            self.intraorth_group_proto_count[group_id].add_(1.0)
        else:
            sim_generic = (con_loss_embedding * f_s.unsqueeze(0)).sum(dim=-1)
        if self.dosl_con_mode in (
                'endpoint_preserving_mix',
                'endpoint_onesided_linear'):
            # ``loss_con`` was fully constructed from the class-balanced
            # endpoint pairs above; do not replace it with the legacy
            # proposal-wise CON below.
            pass
        elif self.dosl_con_mode in (
                'uncertainty_weighted_topquality',
                'head_virtual_logit_consistency',
                'task_null_group_mean'):
            # ``loss_con`` was constructed by the selected structural
            # objective above.
            pass
        elif self.dosl_con_mode == 'axis_linear':
            # Same forward value as linear CON, but the backward signal does
            # not penalize dimensions orthogonal to the vehicle axis.
            if con_loss_embedding.size(0) == f_common.size(0):
                axis_embedding = raw_common
            else:
                # Group-balanced CON replaces samples with centroids.  Use
                # those centroids as the raw backward carrier in that case.
                axis_embedding = con_loss_embedding
            loss_con = _AxisOnlyVehicleCon.apply(
                axis_embedding, f_s, self.dosl_con_margin, True)
            if f_style_common is not None and not self.dosl_style_intraorth_only:
                style_loss = _AxisOnlyVehicleCon.apply(
                    f_style_common, f_s, self.dosl_con_margin, True)
                loss_con = 0.5 * (loss_con + style_loss)
                losses['dosl_style_con_raw'] = style_loss.detach()
        elif self.dosl_con_mode == 'axis_hinge':
            if con_loss_embedding.size(0) == f_common.size(0):
                axis_embedding = raw_common
            else:
                axis_embedding = con_loss_embedding
            loss_con = _AxisOnlyVehicleCon.apply(
                axis_embedding, f_s, self.dosl_con_margin, False)
            if f_style_common is not None and not self.dosl_style_intraorth_only:
                style_loss = _AxisOnlyVehicleCon.apply(
                    f_style_common, f_s, self.dosl_con_margin, False)
                loss_con = 0.5 * (loss_con + style_loss)
                losses['dosl_style_con_raw'] = style_loss.detach()
        elif self.dosl_con_mode == 'linear':
            loss_con = (1.0 - sim_generic).mean()
            if f_style_common is not None and not self.dosl_style_intraorth_only:
                style_sim = (f_style_common * f_s.unsqueeze(0)).sum(dim=-1)
                # Equal-weight two-view CON has the exact same total CON
                # coefficient as the baseline.  The normalized RoI is an
                # extra observation of the object, not a replacement for the
                # original semantic coordinate system used by IntraOrth.
                loss_con = 0.5 * (loss_con + (1.0 - style_sim).mean())
                losses['dosl_style_con_raw'] = (1.0 - style_sim).mean().detach()
        else:
            # Bounded margin target: once cosine similarity reaches
            # 1-margin, DoSL stops pulling.
            target_sim = 1.0 - float(self.dosl_con_margin)
            loss_con = F.relu(target_sim - sim_generic).pow(2).mean()
            if f_style_common is not None and not self.dosl_style_intraorth_only:
                style_sim = (f_style_common * f_s.unsqueeze(0)).sum(dim=-1)
                style_loss = F.relu(target_sim - style_sim).pow(2).mean()
                loss_con = 0.5 * (loss_con + style_loss)
                losses['dosl_style_con_raw'] = style_loss.detach()

        if (self.dosl_lambda_group_risk_con > 0.0 and
                assigned_domains is not None and
                assigned_image_ids is not None and
                pos_student_vehicle_scores and
                sum(x.numel() for x in pos_student_vehicle_scores) ==
                f_common.size(0)):
            # Detection-native CON.  Text-cosine CON regularizes the semantic
            # direction of positive RoIs; this companion term keeps the same
            # "learn vehicle commonality" intent in the detector's own unit:
            # each observed fine group contributes one equal vote to the
            # positive vehicle BCE risk.  The per-image denominator matches
            # the legacy detector classification normalization, so this term
            # does not get an artificial boost from using positives only.
            positive_scores = torch.cat(pos_student_vehicle_scores).float()
            positive_risk = F.softplus(-positive_scores)
            group_risk_rows = [[] for _ in range(int(domain_residual.size(0)))]
            if (self.dosl_group_risk_con_mode ==
                    'teacher_preserving_crossmix_margin' and
                    assigned_instances is not None and
                    assigned_quality is not None and
                    teacher_cls_score_list is not None):
                # Teacher-preserving synthetic CON.
                #
                # The earlier cross-group mix loss expanded the vehicle
                # region by forcing virtual subtype mixes to beat the current
                # hardest background score.  That directly moved the detector
                # decision boundary and hurt AP.  Here the frozen strict
                # baseline defines the *real RoI* boundary:
                #   - positives should not drop below the teacher vehicle logit
                #   - negatives should not rise above the teacher vehicle logit
                # The synthetic mix is then only required to reach the
                # teacher's known-positive support, not to fight hard
                # negatives.  This keeps the commonality signal from
                # overwriting the detector's calibrated ranking.
                preserve_pos_terms = []
                preserve_neg_terms = []
                for image_id in assigned_image_ids.unique(sorted=True).tolist():
                    image_id = int(image_id)
                    if (image_id >= len(cls_score_list) or
                            image_id >= len(teacher_cls_score_list)):
                        continue
                    student_scores = cls_score_list[image_id].float()
                    teacher_scores = teacher_cls_score_list[image_id].float()
                    if (student_scores.size(0) != teacher_scores.size(0) or
                            student_scores.size(1) < 1 or
                            teacher_scores.size(1) < 1):
                        continue
                    img_labels = torch.as_tensor(
                        labels[image_id], device=student_scores.device,
                        dtype=torch.long).view(-1)
                    if img_labels.numel() != student_scores.size(0):
                        continue
                    bg_label = int(student_scores.size(1)) - 1
                    pos_mask = img_labels != bg_label
                    neg_mask = img_labels == bg_label
                    gap = student_scores[:, 0] - teacher_scores[:, 0].detach()
                    if pos_mask.any():
                        preserve_pos_terms.append(
                            F.relu(-gap[pos_mask]).square().mean())
                    if neg_mask.any():
                        preserve_neg_terms.append(
                            F.relu(gap[neg_mask]).square().mean())

                group_embeddings = [
                    [] for _ in range(int(domain_residual.size(0)))]
                group_teacher_support = [
                    [] for _ in range(int(domain_residual.size(0)))]
                for instance_id in assigned_instances.unique(sorted=True).tolist():
                    mask = assigned_instances == int(instance_id)
                    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                    if idx.numel() == 0:
                        continue
                    best = idx[assigned_quality[idx].argmax()]
                    group_id = int(assigned_domains[best])
                    if group_id < 0 or group_id >= len(group_embeddings):
                        continue
                    image_id = int(assigned_image_ids[best])
                    if image_id >= len(teacher_cls_score_list):
                        continue
                    image_pos = torch.nonzero(
                        assigned_image_ids == image_id,
                        as_tuple=False).squeeze(-1)
                    local_pos = torch.nonzero(image_pos == best,
                                              as_tuple=False).squeeze(-1)
                    if local_pos.numel() == 0:
                        continue
                    # Positive samples are stored first in each image's
                    # sampled RoI list, matching ``fg_inds`` above.
                    local_roi = int(local_pos[0])
                    teacher_scores = teacher_cls_score_list[image_id].float()
                    if local_roi >= teacher_scores.size(0):
                        continue
                    group_embeddings[group_id].append(con_embedding[best])
                    group_teacher_support[group_id].append(
                        teacher_scores[local_roi, 0].detach())

                centroids = []
                support_scores = []
                for rows, supports in zip(group_embeddings,
                                          group_teacher_support):
                    if rows and supports:
                        centroids.append(F.normalize(torch.stack(rows).mean(0),
                                                     dim=0, eps=1e-6))
                        support_scores.append(torch.stack(supports).mean())

                terms = []
                if preserve_pos_terms:
                    terms.append(torch.stack(preserve_pos_terms).mean())
                if preserve_neg_terms:
                    terms.append(torch.stack(preserve_neg_terms).mean())
                if len(centroids) >= 2 and support_scores:
                    # Conservative support: the mixed vehicle should reach
                    # the weakest teacher-supported observed group.  This
                    # extends between known subtypes without pushing real
                    # negatives down/up.
                    support_floor = torch.stack(support_scores).min()
                    logit_scale = self.logit_scale.exp()
                    pair_losses = []
                    for left in range(len(centroids)):
                        for right in range(left + 1, len(centroids)):
                            mixed = F.normalize(
                                0.5 * centroids[left] + 0.5 * centroids[right],
                                dim=0, eps=1e-6)
                            mixed_vehicle = logit_scale * (mixed * f_s).sum()
                            pair_losses.append(
                                F.softplus(support_floor - mixed_vehicle))
                    if pair_losses:
                        terms.append(torch.stack(pair_losses).mean())
                if terms:
                    group_risk_rows[0].append(torch.stack(terms).mean())
            elif (self.dosl_group_risk_con_mode == 'cross_group_mix_margin' and
                    assigned_instances is not None and
                    assigned_quality is not None):
                # Synthetic OOD CON.  Build one clean centroid per observed
                # fine group from each GT's best-localized RoI, then enforce
                # that cross-group interpolations still outrank the hardest
                # background RoI.  Unlike positive mining, this does not
                # blindly increase every training positive score; it expands
                # the vehicle decision region between known subtypes.
                hard_neg_scores = []
                for image_id in assigned_image_ids.unique(sorted=True).tolist():
                    image_id = int(image_id)
                    if image_id >= len(cls_score_list):
                        continue
                    img_scores = cls_score_list[image_id].float()
                    img_labels = torch.as_tensor(
                        labels[image_id], device=img_scores.device,
                        dtype=torch.long).view(-1)
                    if img_labels.numel() != img_scores.size(0):
                        continue
                    bg_label = int(img_scores.size(1)) - 1
                    neg_mask = img_labels == bg_label
                    if neg_mask.any():
                        hard_neg_scores.append(img_scores[neg_mask, 0].max())
                group_embeddings = [
                    [] for _ in range(int(domain_residual.size(0)))]
                for instance_id in assigned_instances.unique(sorted=True).tolist():
                    mask = assigned_instances == int(instance_id)
                    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                    if idx.numel() == 0:
                        continue
                    best = idx[assigned_quality[idx].argmax()]
                    group_id = int(assigned_domains[best])
                    if 0 <= group_id < len(group_embeddings):
                        group_embeddings[group_id].append(con_embedding[best])
                centroids = []
                for rows in group_embeddings:
                    if rows:
                        centroids.append(F.normalize(torch.stack(rows).mean(0),
                                                     dim=0, eps=1e-6))
                if len(centroids) >= 2 and hard_neg_scores:
                    hard_neg = torch.stack(hard_neg_scores).max()
                    logit_scale = self.logit_scale.exp()
                    pair_losses = []
                    for left in range(len(centroids)):
                        for right in range(left + 1, len(centroids)):
                            mixed = F.normalize(
                                0.5 * centroids[left] + 0.5 * centroids[right],
                                dim=0, eps=1e-6)
                            mixed_vehicle = logit_scale * (mixed * f_s).sum()
                            pair_losses.append(
                                F.softplus(hard_neg - mixed_vehicle))
                    if pair_losses:
                        # Store as one row per virtual group so the common
                        # reducer/logging below remains unchanged.
                        group_risk_rows[0].append(torch.stack(pair_losses).mean())
            elif (self.dosl_group_risk_con_mode == 'instance_hard_margin' and
                    assigned_instances is not None and
                    assigned_quality is not None):
                # Ranking CON for detection.  The failed positive-only
                # variant raised recall but collapsed precision.  Here the
                # signal is a local vehicle/background ordering constraint:
                # the best-localized positive RoI for each GT should outrank
                # the hardest background RoI in the same image.  This keeps
                # CON tied to AP ranking instead of blindly increasing every
                # positive vehicle logit.
                hard_neg_by_image = {}
                for image_id in assigned_image_ids.unique(sorted=True).tolist():
                    image_id = int(image_id)
                    if image_id >= len(cls_score_list):
                        continue
                    img_scores = cls_score_list[image_id].float()
                    img_labels = torch.as_tensor(
                        labels[image_id], device=img_scores.device,
                        dtype=torch.long).view(-1)
                    if img_labels.numel() != img_scores.size(0):
                        continue
                    bg_label = int(img_scores.size(1)) - 1
                    neg_mask = img_labels == bg_label
                    if neg_mask.any():
                        hard_neg_by_image[image_id] = img_scores[neg_mask, 0].max()
                per_group_instance_risks = [
                    [] for _ in range(int(domain_residual.size(0)))]
                for instance_id in assigned_instances.unique(sorted=True).tolist():
                    mask = assigned_instances == int(instance_id)
                    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                    if idx.numel() == 0:
                        continue
                    best = idx[assigned_quality[idx].argmax()]
                    image_id = int(assigned_image_ids[best])
                    if image_id not in hard_neg_by_image:
                        continue
                    group_id = int(assigned_domains[best])
                    if 0 <= group_id < len(per_group_instance_risks):
                        per_group_instance_risks[group_id].append(
                            F.softplus(hard_neg_by_image[image_id] -
                                       positive_scores[best]))
                for group_id, rows in enumerate(per_group_instance_risks):
                    if rows:
                        group_risk_rows[group_id].append(
                            torch.stack(rows).max())
            elif (self.dosl_group_risk_con_mode == 'instance_hardest' and
                    assigned_instances is not None and
                    assigned_quality is not None):
                # Hard-positive coverage CON.  Ordinary cls loss quickly
                # becomes dominated by easy positive RoIs.  For vehicle OOD
                # recall the critical failure is different: at least one
                # well-localized RoI for every labelled object must keep a
                # high vehicle score.  Therefore each GT contributes once,
                # using its best-localized sampled RoI; each fine group then
                # contributes its hardest object.  This is class-balanced and
                # one-sided: it raises weak vehicle evidence but does not
                # force already easy cars/vans/trucks to move toward text.
                per_group_instance_risks = [
                    [] for _ in range(int(domain_residual.size(0)))]
                for instance_id in assigned_instances.unique(sorted=True).tolist():
                    mask = assigned_instances == int(instance_id)
                    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                    if idx.numel() == 0:
                        continue
                    best = idx[assigned_quality[idx].argmax()]
                    group_id = int(assigned_domains[best])
                    if 0 <= group_id < len(per_group_instance_risks):
                        per_group_instance_risks[group_id].append(
                            positive_risk[best])
                for group_id, rows in enumerate(per_group_instance_risks):
                    if rows:
                        group_risk_rows[group_id].append(
                            torch.stack(rows).max())
            else:
                for image_id in assigned_image_ids.unique(sorted=True).tolist():
                    img_mask = assigned_image_ids == int(image_id)
                    if not img_mask.any():
                        continue
                    denom = max(int(cls_score_list[int(image_id)].size(0)), 1)
                    img_domains = assigned_domains[img_mask]
                    img_risk = positive_risk[img_mask]
                    for group_id in img_domains.unique(sorted=True).tolist():
                        group_id = int(group_id)
                        if group_id < 0 or group_id >= len(group_risk_rows):
                            continue
                        group_mask = img_domains == group_id
                        if group_mask.any():
                            group_risk_rows[group_id].append(
                                img_risk[group_mask].sum() / denom)
            group_risks = [torch.stack(rows).mean()
                           for rows in group_risk_rows if rows]
            if group_risks:
                group_risk_con = torch.stack(group_risks).mean()
            else:
                group_risk_con = loss_con.sum() * 0.0
            losses['loss_dosl_group_risk_con'] = (
                group_risk_con * self.dosl_lambda_group_risk_con * scale)
            losses['group_risk_con_raw'] = group_risk_con.detach()
            losses['group_risk_con_group_count'] = loss_con.new_tensor(
                float(len(group_risks)))

        # IntraOrth: use the true fine-grained GT domain for each
        # positive RoI, average the signed projection within each class, then
        # sum the class means.  Missing classes contribute no term; present
        # classes are not reweighted by their number of RoIs.
        if (assigned_domains is not None and domain_residual.numel() > 0 and
                not image_mode):
            valid = ((assigned_domains >= 0) &
                     (assigned_domains < domain_residual.size(0)))
            if valid.any():
                intraorth_source = (f_style_common if self.dosl_style_intraorth_only and
                              f_style_common is not None else
                              f_intraorth_common if (self.dosl_feature_pcgrad or
                                               self.dosl_intraorth_head_only or
                                               self.dosl_intraorth_shared_only or
                                               self.dosl_intraorth_mode in (
                                                   'style_statistics',
                                                   'fixed_style_statistics',
                                                   'delta_reference_residual',
                                               'delta_residual_increase',
                                               'head_residual_intraorth')) else
                              intraorth_embedding if self.dosl_intraorth_mode in (
                                  'projected_common',
                                  'instance_topquality_projectedcommon_relative_square')
                              else con_embedding)
                matched_residual = domain_residual[assigned_domains[valid]]
                matched_sim = (intraorth_source[valid] * matched_residual).sum(dim=-1)
                # Diagnostic only: does the current visual embedding identify
                # the true fine-grained GT domain among the five text labels?
                # This is not added to the objective and has no gradient path.
                diagnostic_embedding = (
                    intraorth_embedding if self.dosl_intraorth_mode ==
                    'instance_topquality_projectedcommon_relative_square'
                    else con_embedding)
                subtype_pred = (diagnostic_embedding[valid] @ domain.t()).argmax(dim=-1)
                losses['intraorth_label_hit_rate'] = (
                    (subtype_pred == assigned_domains[valid]).float().mean().detach())
                # Structural IntraOrth modes must use the IntraOrth split as well.  The
                # older variants read f_common directly, which silently
                # bypassed feature-space PCGrad even when it was enabled.
                intraorth_valid_embedding = (f_intraorth_common[valid]
                                       if self.dosl_feature_pcgrad
                                       else f_common[valid])
                if self.dosl_intraorth_mode == 'bias_subspace_safe':
                    # Safe bias-subspace IntraOrth.  The main detector keeps its
                    # complete semantic RoI embedding.  We estimate only
                    # the low-rank between-group component from one clean
                    # (highest-IoU) RoI per GT, and constrain that component
                    # against the matched fine-class residual.  A
                    # counterfactual margin check disables IntraOrth whenever
                    # removing the component would lower vehicle-vs-
                    # background evidence, preserving shape/edge cues that
                    # happen to correlate with a subtype.
                    feature = f_common[valid]
                    domains_valid = assigned_domains[valid]
                    instances_valid = (assigned_instances[valid]
                                       if assigned_instances is not None and
                                       assigned_instances.numel() ==
                                       assigned_domains.numel() else None)
                    quality_valid = (assigned_quality[valid]
                                     if assigned_quality is not None and
                                     assigned_quality.numel() ==
                                     assigned_domains.numel() else None)
                    selected, selected_domains, bias_basis = (
                        self._bias_subspace_from_features(
                            feature, domains_valid, instances_valid,
                            quality_valid))
                    if bias_basis is None or selected is None or \
                            selected.numel() == 0:
                        loss_intraorth = feature.sum() * 0.0
                        losses['intraorth_bias_safe_fraction'] = feature.new_zeros(())
                        losses['intraorth_bias_subspace_rank'] = feature.new_zeros(())
                        losses['intraorth_bias_group_count'] = feature.new_zeros(())
                        losses['intraorth_bias_instance_count'] = feature.new_zeros(())
                        losses['intraorth_bias_projection_abs'] = feature.new_zeros(())
                        class_count = int(domain_residual.size(0))
                    else:
                        clean_feature = feature[selected]
                        bias_component = (clean_feature @ bias_basis) @ \
                            bias_basis.t()
                        debiased = F.normalize(
                            clean_feature - bias_component, dim=-1,
                            eps=1e-6)
                        clean_residual = domain_residual[
                            selected_domains]
                        projection = (bias_component * clean_residual).sum(
                            dim=-1)

                        if ('generic' in dosl_text_anchors and
                                'background' in dosl_text_anchors):
                            task_text = torch.stack((
                                F.normalize(dosl_text_anchors['generic'].to(
                                    clean_feature.device), dim=0, eps=1e-6),
                                F.normalize(dosl_text_anchors['background'].to(
                                    clean_feature.device), dim=0, eps=1e-6)))
                            factual = clean_feature @ task_text.t()
                            counterfactual = debiased @ task_text.t()
                            margin_drop = ((factual[:, 0] - factual[:, 1])
                                           .detach() -
                                           (counterfactual[:, 0] -
                                            counterfactual[:, 1]))
                            safe = margin_drop <= 0.0
                        else:
                            margin_drop = projection.detach().new_zeros(
                                projection.shape)
                            safe = torch.ones_like(projection, dtype=torch.bool)

                        # One equal vote per observed group.  Averaging the
                        # signed projection before squaring suppresses only a
                        # systematic group offset and leaves within-group
                        # appearance variance available to the detector.
                        group_terms = []
                        for group_id in selected_domains.unique(
                                sorted=True).tolist():
                            group_mask = ((selected_domains == int(group_id)) &
                                          safe)
                            if group_mask.any():
                                group_terms.append(
                                    projection[group_mask].mean().square())
                        if group_terms:
                            loss_intraorth = torch.stack(group_terms).mean()
                        else:
                            loss_intraorth = projection.sum() * 0.0

                        losses['intraorth_bias_safe_fraction'] = safe.float().mean().detach()
                        losses['intraorth_bias_subspace_rank'] = feature.new_tensor(
                            float(bias_basis.size(1)))
                        losses['intraorth_bias_group_count'] = feature.new_tensor(
                            float(selected_domains.unique().numel()))
                        losses['intraorth_bias_instance_count'] = feature.new_tensor(
                            float(selected.numel()))
                        losses['intraorth_bias_projection_abs'] = projection.abs().mean().detach()
                        losses['intraorth_bias_margin_drop'] = margin_drop.mean().detach()
                        losses['intraorth_bias_margin_violation_rate'] = (
                            (~safe).float().mean().detach())

                        # Update history after constructing the current loss;
                        # an observed group always replaces its historical
                        # centre for this batch and contributes one vote.
                        with torch.no_grad():
                            for group_id in selected_domains.unique(
                                    sorted=True).tolist():
                                group_id = int(group_id)
                                if group_id >= self.bias_group_proto_count.numel():
                                    continue
                                group_mask = selected_domains == group_id
                                centre = F.normalize(
                                    clean_feature[group_mask].mean(dim=0),
                                    dim=0, eps=1e-6)
                                self.bias_group_proto_sum[group_id].add_(
                                    centre.to(self.bias_group_proto_sum))
                                self.bias_group_proto_count[group_id].add_(1.0)
                        class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode in ('delta_reference_residual',
                                          'delta_residual_increase',
                                          'instance_topquality_delta_residual_increase'):
                    # Update-space IntraOrth: only the student's change relative to
                    # the checkpoint reference is constrained.  Existing
                    # fine-class structure in the pretrained representation
                    # is therefore preserved, while newly introduced class
                    # residual bias is suppressed.
                    student = f_common[valid]
                    reference = f_intraorth_common[valid].detach()
                    if (self.dosl_intraorth_mode ==
                            'instance_topquality_delta_residual_increase' and
                            assigned_instances is not None and
                            assigned_quality is not None):
                        # One clean observation per object.  Proposal
                        # multiplicity and partial crops must not determine
                        # the residual target or its gradient magnitude.
                        selected = []
                        valid_instances = assigned_instances[valid]
                        valid_quality = assigned_quality[valid]
                        for instance_id in valid_instances.unique(sorted=True).tolist():
                            idx = torch.nonzero(
                                valid_instances == int(instance_id),
                                as_tuple=False).squeeze(-1)
                            selected.append(idx[valid_quality[idx].argmax()])
                        if selected:
                            selected = torch.stack(selected)
                            student = student[selected]
                            reference = reference[selected]
                            valid = valid.clone()
                            # Keep matching residual/domain arrays aligned with
                            # the selected top-quality instances below.
                            selected_domains = assigned_domains[valid][selected]
                        else:
                            selected_domains = assigned_domains[valid]
                    else:
                        selected_domains = assigned_domains[valid]
                    if self.dosl_intraorth_mode in (
                            'delta_residual_increase',
                            'instance_topquality_delta_residual_increase'):
                        # One-sided update-space IntraOrth.  Preserve all residual
                        # structure already present in the pretrained
                        # detector and penalize only newly increased
                        # fine-class projection magnitude.  This prevents
                        # adaptation from memorising seen subtype directions
                        # without erasing useful shape/texture cues.
                        raw_residual = dosl_text_anchors.get(
                            'domain_residual_raw', domain_residual).to(
                                f_common.device)
                        matched = raw_residual[selected_domains]
                        current_projection = (student * matched).sum(dim=-1).abs()
                        reference_projection = (reference * matched).sum(
                            dim=-1).abs()
                        excess = F.relu(current_projection -
                                        reference_projection.detach())
                        loss_intraorth = excess.pow(2).mean()
                        losses['intraorth_residual_excess'] = excess.mean().detach()
                        losses['intraorth_residual_current_abs'] = (
                            current_projection.mean().detach())
                        losses['intraorth_residual_reference_abs'] = (
                            reference_projection.mean().detach())
                        losses['intraorth_delta_norm'] = (
                            (student - reference).norm(dim=-1).mean().detach())
                        class_count = int(domain_residual.size(0))
                        # Skip the absolute-delta branch below.
                        delta = None
                    else:
                        delta = student - reference
                    # The update itself starts at zero, so its absolute norm
                    # is not commensurate with the unit-length feature used
                    # by the original IntraOrth.  Normalize by the detached batch
                    # RMS to make this a directional constraint, not an
                    # implicit reduction of the fixed IntraOrth coefficient.
                    if delta is not None:
                        delta_rms = delta.pow(2).sum(dim=-1).mean().sqrt()
                        delta_direction = delta / delta_rms.detach().clamp_min(1e-6)
                        raw_residual = dosl_text_anchors.get(
                            'domain_residual_raw', domain_residual).to(
                                f_common.device)
                        residual_rms = raw_residual.pow(2).sum(dim=-1).mean().sqrt()
                        matched_delta_residual = (
                            raw_residual / residual_rms.clamp_min(1e-6)
                        )[selected_domains]
                        delta_projection = (
                            delta_direction * matched_delta_residual).sum(dim=-1)
                        loss_intraorth = delta_projection.pow(2).mean()
                        losses['intraorth_delta_norm'] = delta.norm(dim=-1).mean().detach()
                        losses['intraorth_delta_rms'] = delta_rms.detach()
                        losses['intraorth_delta_projection_abs'] = (
                            delta_projection.abs().mean().detach())
                        losses['intraorth_residual_rms'] = residual_rms.detach()
                        class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'residual_reflection_logit_invariance':
                    # Functional IntraOrth: do not suppress the RoI feature itself.
                    # Instead, reflect it across the GT fine-residual axis
                    # (a norm-preserving Householder transform) and require
                    # the frozen text classifier to retain the same
                    # vehicle/background probabilities.  A true vehicle
                    # decision should not depend on whether a matched
                    # fine-class residual component has one sign or the
                    # other.  This changes neither the prediction path nor
                    # the object representation used by the detector.
                    feature = f_common[valid]
                    residual = domain_residual[assigned_domains[valid]]
                    reflected = feature - 2.0 * (
                        feature * residual).sum(dim=-1, keepdim=True) * residual
                    reflected = F.normalize(reflected, dim=-1, eps=1e-6)
                    task_text = torch.stack((
                        F.normalize(dosl_text_anchors['generic'].to(
                            feature.device), dim=0, eps=1e-6),
                        F.normalize(dosl_text_anchors['background'].to(
                            feature.device), dim=0, eps=1e-6)))
                    scale_logit = self.logit_scale.exp()
                    reference_prob = torch.sigmoid(
                        scale_logit * feature @ task_text.t()).detach()
                    reflected_logits = scale_logit * reflected @ task_text.t()
                    loss_intraorth = F.binary_cross_entropy_with_logits(
                        reflected_logits, reference_prob)
                    losses['intraorth_reflection_shift'] = (
                        (reflected - feature).norm(dim=-1).mean().detach())
                    losses['intraorth_reflection_vehicle_logit_delta'] = (
                        (reflected_logits[:, 0] -
                         (scale_logit * feature @ task_text.t())[:, 0]
                    ).abs().mean().detach())
                    losses['intraorth_reflection_background_logit_delta'] = (
                        (reflected_logits[:, 1] -
                         (scale_logit * feature @ task_text.t())[:, 1]
                    ).abs().mean().detach())
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'shared_metric_reflection_invariance':
                    # Move the invariance intervention upstream of the CLIP
                    # semantic embedding.  Map each frozen text residual into
                    # the detector's 1024-D shared-RoI metric with fc_cls^T,
                    # then apply a norm-preserving reflection there.  The
                    # loss is functional (matching logits), rather than an
                    # absolute feature projection penalty, so useful visual
                    # detail can remain as long as the vehicle decision does
                    # not depend on this text-induced visual direction.
                    if pos_shared_embedding is None:
                        loss_intraorth = f_common.sum() * 0.0
                        class_count = 0
                    else:
                        shared = pos_shared_embedding[valid]
                        residual = domain_residual[assigned_domains[valid]]
                        visual_direction = F.normalize(
                            residual.matmul(self.fc_cls.weight), dim=-1,
                            eps=1e-6)
                        reflected_shared = shared - 2.0 * (
                            shared * visual_direction).sum(
                                dim=-1, keepdim=True) * visual_direction
                        reflected_embedding = F.normalize(F.linear(
                            reflected_shared, self.fc_cls.weight,
                            self.fc_cls.bias), dim=-1, eps=1e-6)
                        task_text = torch.stack((
                            F.normalize(dosl_text_anchors['generic'].to(
                                shared.device), dim=0, eps=1e-6),
                            F.normalize(dosl_text_anchors['background'].to(
                                shared.device), dim=0, eps=1e-6)))
                        scale_logit = self.logit_scale.exp()
                        reference_logits = scale_logit * f_common[valid] @ task_text.t()
                        reflected_logits = scale_logit * reflected_embedding @ task_text.t()
                        loss_intraorth = F.binary_cross_entropy_with_logits(
                            reflected_logits,
                            torch.sigmoid(reference_logits).detach())
                        losses['intraorth_shared_reflection_shift'] = (
                            (reflected_shared - shared).norm(
                                dim=-1).mean().detach())
                        losses['intraorth_shared_reflection_vehicle_logit_delta'] = (
                            (reflected_logits[:, 0] - reference_logits[:, 0]).abs()
                            .mean().detach())
                        losses['intraorth_shared_reflection_background_logit_delta'] = (
                            (reflected_logits[:, 1] - reference_logits[:, 1]).abs()
                            .mean().detach())
                        class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'residual_reflection_margin_preserve':
                    # One-sided counterfactual IntraOrth.  A matched fine-residual
                    # may still contain structure that helps suppress true
                    # background, so matching the complete reflected logit
                    # vector is unnecessarily destructive.  Reflect the
                    # semantic feature in the residual direction and require
                    # only that a positive RoI's vehicle-vs-background margin
                    # cannot become worse.  Zero is the intrinsic hinge
                    # boundary; no threshold, temperature, or new weight is
                    # introduced.
                    feature = f_common[valid]
                    residual = domain_residual[assigned_domains[valid]]
                    reflected = F.normalize(
                        feature - 2.0 * (feature * residual).sum(
                            dim=-1, keepdim=True) * residual,
                        dim=-1, eps=1e-6)
                    task_text = torch.stack((
                        F.normalize(dosl_text_anchors['generic'].to(
                            feature.device), dim=0, eps=1e-6),
                        F.normalize(dosl_text_anchors['background'].to(
                            feature.device), dim=0, eps=1e-6)))
                    # Work in the unit cosine coordinate.  The detector's
                    # learned logit temperature is a calibration scale, not
                    # an IntraOrth-strength parameter; including it would multiply
                    # this otherwise parameter-free margin by about 14.
                    factual_logits = feature @ task_text.t()
                    counterfactual_logits = reflected @ task_text.t()
                    factual_margin = factual_logits[:, 0] - factual_logits[:, 1]
                    counterfactual_margin = (
                        counterfactual_logits[:, 0] - counterfactual_logits[:, 1])
                    margin_drop = factual_margin.detach() - counterfactual_margin
                    loss_intraorth = F.relu(margin_drop).mean()
                    losses['intraorth_margin_drop'] = margin_drop.mean().detach()
                    losses['intraorth_margin_violation_rate'] = (
                        (margin_drop > 0).float().mean().detach())
                    losses['intraorth_reflection_shift'] = (
                        (reflected - feature).norm(dim=-1).mean().detach())
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'matched_projection_safe_intraorth':
                    # Detection-safe matched IntraOrth.  Removing a fine-class
                    # residual is useful only when it does not reduce the
                    # vehicle/background margin.  For those safe RoIs, the
                    # usual squared matched projection removes subtype
                    # leakage.  If the residual carries structure needed by
                    # the detector, use the counterfactual margin drop as the
                    # objective instead of suppressing that structure.
                    feature = f_common[valid]
                    residual = domain_residual[assigned_domains[valid]]
                    projection = (feature * residual).sum(dim=-1)
                    debiased = F.normalize(
                        feature - projection.unsqueeze(-1) * residual,
                        dim=-1, eps=1e-6)
                    task_text = torch.stack((
                        F.normalize(dosl_text_anchors['generic'].to(
                            feature.device), dim=0, eps=1e-6),
                        F.normalize(dosl_text_anchors['background'].to(
                            feature.device), dim=0, eps=1e-6)))
                    factual = feature @ task_text.t()
                    counterfactual = debiased @ task_text.t()
                    factual_margin = factual[:, 0] - factual[:, 1]
                    counterfactual_margin = (
                        counterfactual[:, 0] - counterfactual[:, 1])
                    margin_drop = factual_margin.detach() - counterfactual_margin
                    safe = margin_drop <= 0.0
                    safe_term = projection.pow(2)
                    # An unsafe counterfactual is not an IntraOrth target: its
                    # residual carries detector structure and must be left
                    # to the ordinary classification loss.  In particular,
                    # backpropagating ``margin_drop`` here would encourage
                    # the network to enlarge the very fine-class residual we
                    # intend to remove.  Detached masking gives zero IntraOrth
                    # gradient for those ROIs while retaining diagnostics.
                    loss_intraorth = torch.where(safe, safe_term,
                                           safe_term.detach() * 0.0).mean()
                    losses['intraorth_safe_fraction'] = safe.float().mean().detach()
                    losses['intraorth_margin_drop'] = margin_drop.mean().detach()
                    losses['intraorth_margin_violation_rate'] = (
                        (~safe).float().mean().detach())
                    losses['intraorth_matched_projection_abs'] = (
                        projection.abs().mean().detach())
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'residual_task_nullspace':
                    # Residual IntraOrth in the detector-task null space.  The
                    # fine-class residual is first defined relative to the
                    # vehicle text axis (already encoded by
                    # ``domain_residual``), then its components in the
                    # vehicle/background classifier subspace are removed.
                    # Consequently this term cannot directly rotate the two
                    # logits used by the detector, while it still suppresses
                    # fine-class leakage in the remaining semantic space.
                    # CON remains on the exact final detector embedding.
                    feature = f_common[valid]
                    residual = domain_residual[assigned_domains[valid]]
                    task_basis = torch.stack((
                        F.normalize(dosl_text_anchors['generic'].to(
                            feature.device), dim=0, eps=1e-6),
                        F.normalize(dosl_text_anchors['background'].to(
                            feature.device), dim=0, eps=1e-6)), dim=0)
                    task_basis = torch.linalg.qr(task_basis.t(),
                                                 mode='reduced').Q
                    residual_task = residual - (
                        residual @ task_basis) @ task_basis.t()
                    residual_task_norm = residual_task.norm(dim=-1,
                                                            keepdim=True)
                    valid_residual = residual_task_norm.squeeze(-1) > 1e-5
                    if valid_residual.any():
                        residual_task = residual_task / residual_task_norm.clamp_min(1e-6)
                        projection = (feature * residual_task).sum(dim=-1)
                        loss_intraorth = projection[valid_residual].pow(2).mean()
                        losses['intraorth_task_nullspace_fraction'] = (
                            valid_residual.float().mean().detach())
                        losses['intraorth_task_nullspace_projection_abs'] = (
                            projection[valid_residual].abs().mean().detach())
                        losses['intraorth_task_nullspace_residual_norm'] = (
                            residual_task_norm[valid_residual].mean().detach())
                    else:
                        loss_intraorth = feature.sum() * 0.0
                        losses['intraorth_task_nullspace_fraction'] = (
                            valid_residual.float().mean().detach())
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'head_residual_intraorth':
                    # IntraOrth updates only fc_cls: f_intraorth_common was computed
                    # from a detached ROI representation in forward().
                    feature = f_intraorth_common[valid]
                    residual = domain_residual[assigned_domains[valid]]
                    projection = (feature * residual).sum(dim=-1)
                    loss_intraorth = projection.pow(2).mean()
                    losses['intraorth_head_projection_abs'] = projection.abs().mean().detach()
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'mean_residual_intraorth':
                    # Minimal residual IntraOrth: constrain only the shared mean
                    # nuisance direction of all fine groups.  Unlike a full
                    # residual subspace, this cannot suppress independent
                    # shape/texture directions that distinguish vehicles.
                    feature = f_common[valid]
                    mean_residual = F.normalize(
                        domain_residual.mean(dim=0), dim=0, eps=1e-6)
                    projection = (feature * mean_residual).sum(dim=-1)
                    loss_intraorth = projection.pow(2).mean()
                    losses['intraorth_mean_projection_abs'] = projection.abs().mean().detach()
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'noncommon_matched_residual_intraorth':
                    # Exact vehicle-common/specific decomposition:
                    # z_perp = z - proj_vehicle(z).  IntraOrth is applied only to
                    # the visual residual z_perp against the GT-matched text
                    # residual r_k.  The vehicle axis itself is therefore
                    # completely protected and remains governed by CON and
                    # the detector classification loss.
                    feature = f_common[valid]
                    vehicle = F.normalize(
                        dosl_text_anchors['generic'].to(feature.device),
                        dim=0, eps=1e-6)
                    feature_residual = feature - (
                        feature * vehicle.unsqueeze(0)).sum(
                            dim=-1, keepdim=True) * vehicle.unsqueeze(0)
                    feature_residual = F.normalize(
                        feature_residual, dim=-1, eps=1e-6)
                    residual = domain_residual[assigned_domains[valid]]
                    projection = (feature_residual * residual).sum(dim=-1)
                    loss_intraorth = projection.pow(2).mean()
                    losses['intraorth_noncommon_projection_abs'] = (
                        projection.abs().mean().detach())
                    losses['intraorth_noncommon_feature_norm'] = (
                        feature_residual.norm(dim=-1).mean().detach())
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'class_centered_residual_intraorth':
                    # Class-centered residual IntraOrth.  Absolute per-ROI
                    # orthogonality can erase legitimate vehicle geometry.
                    # Instead, remove only the systematic fine-class bias by
                    # equalising the mean residual projection of each class
                    # present in the batch.  Within-class variation is left
                    # untouched, so shape/texture cues remain available to
                    # the detector while class-specific offsets are reduced.
                    feature = f_common[valid]
                    residual = domain_residual[assigned_domains[valid]]
                    projection = (feature * residual).sum(dim=-1)
                    class_means = []
                    for class_id in assigned_domains[valid].unique(
                            sorted=True).tolist():
                        mask = assigned_domains[valid] == int(class_id)
                        if mask.any():
                            class_means.append(projection[mask].mean())
                    if len(class_means) > 1:
                        class_means = torch.stack(class_means)
                        centered = class_means - class_means.mean().detach()
                        loss_intraorth = centered.pow(2).mean()
                        losses['intraorth_class_center_count'] = torch.tensor(
                            float(class_means.numel()), device=f_common.device)
                        losses['intraorth_class_center_std'] = (
                            class_means.std(unbiased=False).detach())
                        losses['intraorth_class_center_abs_mean'] = (
                            class_means.abs().mean().detach())
                    else:
                        loss_intraorth = feature.sum() * 0.0
                        losses['intraorth_class_center_count'] = torch.tensor(
                            float(len(class_means)), device=f_common.device)
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'learned_residual_projector':
                    # Learn the amount of residual removal without sending
                    # IntraOrth gradients into the detector representation.  The
                    # detached feature preserves every structure learned by
                    # CON/classification; only the tiny per-group projector
                    # parameters are updated by this objective.
                    feature = f_common[valid].detach()
                    raw_residual = dosl_text_anchors.get(
                        'domain_residual_raw', domain_residual).to(
                            feature.device)
                    residual = F.normalize(
                        raw_residual[assigned_domains[valid]], dim=-1,
                        eps=1e-6)
                    if self.dosl_residual_strength is not None:
                        group_index = assigned_domains[valid].clamp(
                            min=0, max=self.dosl_residual_strength.numel() - 1)
                        strength = torch.tanh(
                            self.dosl_residual_strength[group_index]).clamp(
                                0.0, 1.0)
                        projection = (feature * residual).sum(dim=-1)
                        # Normalize by a detached batch RMS.  The visual
                        # feature is detached, so without this normalization
                        # the tiny cosine residual (~1e-2) gives the
                        # projector almost no usable gradient in one epoch.
                        # This changes only the auxiliary projector scale,
                        # never the detector/CON feature path.
                        projection_rms = projection.pow(2).mean().sqrt()
                        normalized_projection = projection / projection_rms.detach().clamp_min(1e-6)
                        remaining = (1.0 - strength) * normalized_projection
                        loss_intraorth = remaining.pow(2).mean()
                        losses['intraorth_projector_strength'] = strength.mean().detach()
                        losses['intraorth_projector_remaining_abs'] = (
                            remaining.abs().mean().detach())
                        losses['intraorth_projector_raw_abs'] = (
                            projection.abs().mean().detach())
                        losses['intraorth_projector_rms'] = projection_rms.detach()
                    else:
                        loss_intraorth = feature.sum() * 0.0
                    class_count = int(domain_residual.size(0))
                elif (self.dosl_intraorth_mode == 'crossclass_mutual_support' and
                      assigned_instances is not None):
                    # Cross-class support IntraOrth.  Aggregate proposal features
                    # to one GT-object representation, then connect only
                    # mutual nearest neighbours from *different* fine groups.
                    # These pairs are empirical evidence of vehicle-common
                    # appearance already present in the data; unlike all
                    # previous IntraOrth variants, no individual feature is pushed
                    # away from a text residual or forced into a global
                    # prototype.  Mutual selection prevents a frequent car
                    # object from becoming an attraction hub for every other
                    # group, and it introduces no threshold or temperature.
                    object_features, object_domains = [], []
                    for instance_id in assigned_instances[valid].unique(
                            sorted=True).tolist():
                        mask = assigned_instances[valid] == int(instance_id)
                        object_features.append(f_common[valid][mask].mean(0))
                        object_domains.append(assigned_domains[valid][mask][0])
                    object_features = F.normalize(torch.stack(object_features),
                                                  dim=-1, eps=1e-6)
                    object_domains = torch.stack(object_domains)
                    if object_features.size(0) > 1:
                        similarity = object_features @ object_features.t()
                        cross_group = object_domains[:, None] != object_domains[None, :]
                        similarity = similarity.masked_fill(~cross_group, -float('inf'))
                        nearest = similarity.argmax(dim=1)
                        object_index = torch.arange(object_features.size(0),
                                                    device=object_features.device)
                        mutual = ((nearest[nearest] == object_index) &
                                  (nearest != object_index))
                        left = object_index[mutual & (object_index < nearest)]
                        right = nearest[left]
                        if left.numel() > 0:
                            pair_similarity = (object_features[left] *
                                               object_features[right]).sum(dim=-1)
                            loss_intraorth = (1.0 - pair_similarity).mean()
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                float(left.numel()), device=f_common.device)
                            losses['intraorth_support_similarity'] = (
                                pair_similarity.mean().detach())
                        else:
                            loss_intraorth = object_features.sum() * 0.0
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                0.0, device=f_common.device)
                    else:
                        loss_intraorth = object_features.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    class_count = int(object_domains.unique().numel())
                elif (self.dosl_intraorth_mode == 'crossclass_support_margin' and
                      assigned_instances is not None):
                    # Keep the empirical cross-class support pairs from the
                    # preceding mechanism, but do not pull their full visual
                    # embeddings together.  Only equalize the detector's
                    # native cosine vehicle-vs-background confidence within a
                    # mutually supported pair.  This corrects seen-group
                    # ranking bias while preserving subtype shape, texture,
                    # and localisation information in the RoI feature.
                    object_features, object_domains = [], []
                    for instance_id in assigned_instances[valid].unique(
                            sorted=True).tolist():
                        mask = assigned_instances[valid] == int(instance_id)
                        object_features.append(f_common[valid][mask].mean(0))
                        object_domains.append(assigned_domains[valid][mask][0])
                    object_features = F.normalize(torch.stack(object_features),
                                                  dim=-1, eps=1e-6)
                    object_domains = torch.stack(object_domains)
                    if object_features.size(0) > 1:
                        similarity = object_features @ object_features.t()
                        cross_group = object_domains[:, None] != object_domains[None, :]
                        similarity = similarity.masked_fill(~cross_group, -float('inf'))
                        nearest = similarity.argmax(dim=1)
                        object_index = torch.arange(object_features.size(0),
                                                    device=object_features.device)
                        mutual = ((nearest[nearest] == object_index) &
                                  (nearest != object_index))
                        left = object_index[mutual & (object_index < nearest)]
                        right = nearest[left]
                        if left.numel() > 0:
                            task_text = torch.stack((
                                F.normalize(dosl_text_anchors['generic'].to(
                                    object_features.device), dim=0, eps=1e-6),
                                F.normalize(dosl_text_anchors['background'].to(
                                    object_features.device), dim=0, eps=1e-6)))
                            margin = ((object_features @ task_text[0]) -
                                      (object_features @ task_text[1]))
                            pair_delta = margin[left] - margin[right]
                            # A cosine margin has a data-dependent narrow
                            # range in this detector. Normalize its pairwise
                            # discrepancy by the detached positive-object
                            # margin RMS, so the objective measures relative
                            # cross-group calibration error rather than an
                            # arbitrary logit/embedding scale.
                            margin_rms = (margin - margin.mean()).pow(2).mean().sqrt()
                            relative_delta = pair_delta / margin_rms.detach().clamp_min(1e-6)
                            loss_intraorth = relative_delta.pow(2).mean()
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                float(left.numel()), device=f_common.device)
                            losses['intraorth_support_margin_delta'] = (
                                pair_delta.abs().mean().detach())
                            losses['intraorth_support_margin_rms'] = margin_rms.detach()
                            losses['intraorth_support_similarity'] = (
                                (object_features[left] * object_features[right]).sum(
                                    dim=-1).mean().detach())
                        else:
                            loss_intraorth = object_features.sum() * 0.0
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                0.0, device=f_common.device)
                    else:
                        loss_intraorth = object_features.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    class_count = int(object_domains.unique().numel())
                elif (self.dosl_intraorth_mode == 'crossclass_support_chord' and
                      assigned_instances is not None and
                      pos_roi_feature_map is not None):
                    # Cross-class manifold-chord IntraOrth.  A vehicle concept
                    # should occupy the visual path between two genuinely
                    # similar objects from different fine groups.  Form the
                    # parameter-free 1:1 midpoint of their pooled RoI maps
                    # and ask the *existing* detector head to classify that
                    # midpoint as vehicle.  No endpoint embedding is pulled,
                    # so fine-group geometry and localisation details remain
                    # free for the ordinary detector losses.
                    object_features, object_maps, object_domains = [], [], []
                    maps_valid = pos_roi_feature_map[valid]
                    for instance_id in assigned_instances[valid].unique(
                            sorted=True).tolist():
                        mask = assigned_instances[valid] == int(instance_id)
                        object_features.append(f_common[valid][mask].mean(0))
                        object_maps.append(maps_valid[mask].mean(0))
                        object_domains.append(assigned_domains[valid][mask][0])
                    object_features = F.normalize(torch.stack(object_features),
                                                  dim=-1, eps=1e-6)
                    object_maps = torch.stack(object_maps)
                    object_domains = torch.stack(object_domains)
                    if object_features.size(0) > 1:
                        similarity = object_features @ object_features.t()
                        cross_group = object_domains[:, None] != object_domains[None, :]
                        similarity = similarity.masked_fill(~cross_group, -float('inf'))
                        nearest = similarity.argmax(dim=1)
                        object_index = torch.arange(object_features.size(0),
                                                    device=object_features.device)
                        mutual = ((nearest[nearest] == object_index) &
                                  (nearest != object_index))
                        left = object_index[mutual & (object_index < nearest)]
                        right = nearest[left]
                        if left.numel() > 0:
                            chord_map = (0.5 * (
                                object_maps[left] + object_maps[right])).float()
                            chord_shared = chord_map.flatten(1)
                            for fc in self.shared_fcs:
                                chord_shared = self.relu(fc(chord_shared))
                            chord_embedding = F.normalize(F.linear(
                                chord_shared, self.fc_cls.weight,
                                self.fc_cls.bias), dim=-1, eps=1e-6)
                            task_text = torch.stack((
                                F.normalize(dosl_text_anchors['generic'].to(
                                    chord_embedding.device), dim=0, eps=1e-6),
                                F.normalize(dosl_text_anchors['background'].to(
                                    chord_embedding.device), dim=0, eps=1e-6)))
                            chord_logits = self.logit_scale.exp() * (
                                chord_embedding @ task_text.t())
                            chord_target = torch.zeros_like(chord_logits)
                            chord_target[:, 0] = 1.0
                            loss_intraorth = F.binary_cross_entropy_with_logits(
                                chord_logits, chord_target)
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                float(left.numel()), device=f_common.device)
                            losses['intraorth_support_similarity'] = (
                                (object_features[left] * object_features[right]).sum(
                                    dim=-1).mean().detach())
                            losses['intraorth_chord_vehicle_prob'] = torch.sigmoid(
                                chord_logits[:, 0]).mean().detach()
                            losses['intraorth_chord_background_prob'] = torch.sigmoid(
                                chord_logits[:, 1]).mean().detach()
                        else:
                            loss_intraorth = object_features.sum() * 0.0
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                0.0, device=f_common.device)
                    else:
                        loss_intraorth = object_features.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    class_count = int(object_domains.unique().numel())
                elif self.dosl_intraorth_mode == 'detector_jacobian_tangent':
                    # Build a detached first-order detector Jacobian basis in
                    # the shared RoI space.  Classification contributes the
                    # vehicle/background semantic directions; regression
                    # contributes every row of fc_reg.  IntraOrth is evaluated on
                    # the current matched residual, but its gradient is
                    # routed through the complement of this joint task
                    # subspace, protecting both score and box sensitivity.
                    if pos_shared_embedding is None:
                        loss_intraorth = f_common.sum() * 0.0
                        class_count = 0
                    else:
                        classifier_weight = self.fc_cls.weight.detach().float()
                        classifier_bias = (self.fc_cls.bias.detach().float()
                                           if self.fc_cls.bias is not None else None)
                        task_text = torch.stack((
                            F.normalize(dosl_text_anchors['generic'].to(
                                classifier_weight.device), dim=0, eps=1e-6),
                            F.normalize(dosl_text_anchors['background'].to(
                                classifier_weight.device), dim=0, eps=1e-6)))
                        class_dirs = classifier_weight.t().matmul(task_text.t())
                        reg_dirs = self.fc_reg.weight.detach().float().t()
                        detector_dirs = torch.cat((class_dirs, reg_dirs), dim=1)
                        detector_basis = torch.linalg.qr(
                            detector_dirs, mode='reduced').Q.detach()
                        matched_residual = domain_residual[
                            assigned_domains[valid]].detach()
                        shared_valid = pos_shared_embedding[valid]
                        loss_intraorth = _DetectorJacobianTangentIntraOrth.apply(
                            shared_valid, classifier_weight, classifier_bias,
                            matched_residual, detector_basis)
                        losses['intraorth_detector_basis_rank'] = torch.tensor(
                            float(detector_basis.size(1)),
                            device=f_common.device)
                        class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'conflict_only_matched':
                    # Keep aligned IntraOrth updates and remove only the negative
                    # (conflicting) local component.  This preserves any
                    # vehicle-common signal that agrees with classification,
                    # unlike unconditional tangent projection.
                    if detector_gradient is None:
                        loss_intraorth = f_common.sum() * 0.0
                        class_count = 0
                    else:
                        tangent_gradient = detector_gradient[valid]
                        matched_tangent_residual = domain_residual[
                            assigned_domains[valid]]
                        loss_intraorth = _ConflictOnlyIntraOrth.apply(
                            intraorth_valid_embedding,
                            matched_tangent_residual.detach(),
                            tangent_gradient.detach())
                        conflicting = ((
                            (2.0 * (intraorth_valid_embedding *
                                     matched_tangent_residual).sum(dim=-1,
                                                                   keepdim=True) *
                             matched_tangent_residual) * tangent_gradient
                        ).sum(dim=-1) < 0).float().mean().detach()
                        losses['intraorth_conflict_fraction'] = conflicting
                        class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'task_tangent_matched':
                    # New task-tangent IntraOrth: retain the ordinary squared
                    # matched-residual value, but route only its component
                    # orthogonal to the local detector classification
                    # gradient.  This is not a second loss or a changed
                    # coefficient; it is a geometry-preserving derivative of
                    # the same IntraOrth objective.  It prevents IntraOrth from spending
                    # its update on the exact direction needed by the
                    # vehicle detector while still removing subtype leakage
                    # in the remaining tangent space.
                    if detector_gradient is None:
                        loss_intraorth = f_common.sum() * 0.0
                        class_count = 0
                    else:
                        tangent_gradient = detector_gradient[valid]
                        matched_tangent_residual = domain_residual[
                            assigned_domains[valid]]
                        loss_intraorth = _TaskTangentIntraOrth.apply(
                            intraorth_valid_embedding,
                            matched_tangent_residual.detach(),
                            tangent_gradient.detach())
                        losses['intraorth_task_gradient_norm'] = (
                            tangent_gradient.norm(dim=-1).mean().detach())
                        class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'residual_subspace':
                    # Structural DoSL variant: remove vehicle-common
                    # direction from every fine-class text embedding, then
                    # orthonormalize the residuals and penalize the visual
                    # energy in the complete fine-class residual subspace.
                    # This preserves the subtract-and-orthogonalize idea but
                    # avoids selecting one noisy class residual per ROI.
                    residual_basis = torch.linalg.qr(
                        domain_residual.t(), mode='reduced').Q.t()
                    proj = intraorth_valid_embedding @ residual_basis.t()
                    loss_intraorth = proj.pow(2).mean()
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'class_centroid_raw_relative_square':
                    # Object-level class-centroid IntraOrth.  A proposal-wise
                    # penalty treats crop noise, localization error and
                    # class-specific shape as if each were a domain style
                    # factor.  Instead, pool the normalized positive RoI
                    # embeddings belonging to the same GT fine class first,
                    # then constrain only that class semantic centroid.  The
                    # residual keeps its *raw* magnitude (rather than
                    # normalizing every text residual to unit length), so a
                    # weakly separated text class cannot receive an
                    # artificially large IntraOrth gradient.  This is the direct
                    # class-label analogue of DoSL's image embedding: the
                    # vehicle CON term still acts on every positive RoI.
                    raw_residual = dosl_text_anchors.get(
                        'domain_residual_raw', domain_residual).to(
                            f_common.device)
                    centroid_features, centroid_domains = [], []
                    for domain_id in assigned_domains[valid].unique(
                            sorted=True).tolist():
                        class_mask = assigned_domains[valid] == int(domain_id)
                        centroid_features.append(
                            intraorth_valid_embedding[class_mask].mean(dim=0))
                        centroid_domains.append(int(domain_id))
                    centroid_features = F.normalize(
                        torch.stack(centroid_features), dim=-1, eps=1e-6)
                    centroid_domains = torch.as_tensor(
                        centroid_domains, device=f_common.device,
                        dtype=torch.long)
                    residual = raw_residual[centroid_domains]
                    residual_rms = raw_residual.pow(2).sum(dim=-1).mean().sqrt()
                    residual_rms = residual_rms.clamp_min(1e-6)
                    centroid_projection = (
                        centroid_features * (residual / residual_rms)
                    ).sum(dim=-1)
                    loss_intraorth = centroid_projection.pow(2).mean()
                    losses['intraorth_centroid_count'] = torch.tensor(
                        float(centroid_features.size(0)),
                        device=f_common.device)
                    losses['intraorth_centroid_projection_abs'] = (
                        centroid_projection.abs().mean().detach())
                    losses['intraorth_residual_rms'] = residual_rms.detach()
                    class_count = int(centroid_features.size(0))
                elif self.dosl_intraorth_mode == 'weighted_residual':
                    # Weighted residual covariance: preserve the same
                    # subtract-and-orthogonalize principle, but avoid giving
                    # tiny/noisy text residual directions the same strength
                    # as semantically stable ones.  The resulting quadratic
                    # form is normalized by feature dimension, so its scale
                    # does not depend on embedding dimensionality.
                    raw_residual = dosl_text_anchors['domain'].to(
                        f_common.device) - (
                        dosl_text_anchors['domain'].to(f_common.device)
                        @ f_s.unsqueeze(-1)).squeeze(-1).unsqueeze(-1) * f_s
                    raw_norm_sq = raw_residual.pow(2).sum(dim=-1)
                    weights = raw_norm_sq / raw_norm_sq.sum().clamp_min(1e-8)
                    # Normalized residual directions form a PSD operator;
                    # weighting by the original residual energy suppresses
                    # unstable near-zero residuals without selecting a GT
                    # class or changing the training sampler.
                    unit_residual = F.normalize(raw_residual, dim=-1,
                                                 eps=1e-6)
                    covariance = (weights.unsqueeze(-1).unsqueeze(-1)
                                  * (unit_residual.unsqueeze(-1)
                                     @ unit_residual.unsqueeze(-2))).sum(dim=0)
                    proj_energy = (intraorth_valid_embedding @ covariance
                                   * intraorth_valid_embedding).sum(dim=-1)
                    # Energy is already a normalized cosine-space quantity;
                    # do not multiply by embedding dimension (which would
                    # inflate this objective by 512).
                    # Average over the effective residual rank as well as
                    # over ROIs; this makes the weighted quadratic form
                    # comparable to a single cosine-squared constraint.
                    loss_intraorth = proj_energy.mean() / max(
                        int(unit_residual.size(0)), 1)
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'noncommon_residual':
                    # First remove the vehicle-common component from the
                    # visual embedding, then orthogonalize only its residual
                    # component against the fine-class residual subspace.
                    # This prevents IntraOrth from fighting the main con objective
                    # along the very direction con is required to preserve.
                    f_valid = intraorth_valid_embedding
                    f_noncommon = f_valid - (f_valid * f_s).sum(
                        dim=-1, keepdim=True) * f_s
                    f_noncommon = F.normalize(f_noncommon, dim=-1, eps=1e-6)
                    residual_basis = torch.linalg.qr(
                        domain_residual.t(), mode='reduced').Q.t()
                    proj = f_noncommon @ residual_basis.t()
                    loss_intraorth = proj.pow(2).mean() / max(
                        int(residual_basis.size(0)), 1)
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'matched_residual_consensus':
                    # Label-conditioned residual consensus on all positive
                    # RoIs.  This is the proposal-level counterpart of the
                    # top-quality consensus mode: the GT label selects the
                    # fine residual, while the objective retains a shared
                    # residual offset instead of forcing every projection to
                    # zero.  IoU-weighted means make high-purity proposals
                    # dominate without changing the sampler or adding a
                    # quality threshold.
                    f_valid = intraorth_valid_embedding
                    f_noncommon = f_valid - (f_valid * f_s).sum(
                        dim=-1, keepdim=True) * f_s
                    f_noncommon = F.normalize(f_noncommon, dim=-1, eps=1e-6)
                    raw = dosl_text_anchors.get(
                        'domain_residual_raw', domain_residual).to(
                            f_common.device)
                    residual_rms = raw.pow(2).sum(dim=-1).mean().sqrt().clamp_min(
                        1e-6)
                    projection = (f_noncommon * (
                        raw[assigned_domains[valid]] / residual_rms)).sum(dim=-1)
                    ids = assigned_domains[valid]
                    quality = (assigned_quality[valid]
                               if assigned_quality is not None and
                               assigned_quality.numel() == ids.numel()
                               else None)
                    current_means = {}
                    for domain_id in ids.unique(sorted=True).tolist():
                        mask = ids == int(domain_id)
                        if quality is None:
                            current_means[int(domain_id)] = projection[mask].mean()
                        else:
                            weights = quality[mask].clamp_min(1e-3)
                            current_means[int(domain_id)] = (
                                (projection[mask] * weights).sum() /
                                weights.sum().clamp_min(1e-6))

                    prior_sum = self.intraorth_residual_proj_sum.to(
                        projection.device)
                    prior_count = self.intraorth_residual_proj_count.to(
                        projection.device)
                    terms = []
                    for domain_id, mean_value in current_means.items():
                        other_ids = [k for k in current_means
                                     if k != domain_id]
                        if other_ids:
                            target = torch.stack([
                                current_means[k] for k in other_ids]).mean()
                        else:
                            other_mask = ((prior_count > 0) &
                                          (torch.arange(
                                              prior_count.numel(),
                                              device=projection.device) !=
                                           int(domain_id)))
                            if not other_mask.any():
                                continue
                            target = (prior_sum[other_mask] /
                                      prior_count[other_mask].clamp_min(1.0)).mean()
                        terms.append((mean_value - target.detach()).pow(2))
                    loss_intraorth = (torch.stack(terms).mean() if terms else
                                projection.sum() * 0.0)
                    with torch.no_grad():
                        for domain_id, mean_value in current_means.items():
                            self.intraorth_residual_proj_sum[domain_id].add_(
                                mean_value.detach())
                            self.intraorth_residual_proj_count[domain_id].add_(1.0)
                    losses['intraorth_consensus_active'] = projection.new_tensor(
                        float(len(terms)))
                    losses['intraorth_consensus_history_classes'] = (
                        (self.intraorth_residual_proj_count > 0).sum().to(
                            projection.dtype).detach())
                    losses['intraorth_consensus_spread'] = (
                        torch.stack(list(current_means.values())).std(
                            unbiased=False).detach()
                        if len(current_means) > 1 else projection.new_zeros(()))
                    losses['intraorth_residual_rms'] = residual_rms.detach()
                    class_count = int(ids.unique().numel())
                elif self.dosl_intraorth_mode == 'confidence_noncommon':
                    # Use GT fine labels, but softly trust only ROIs whose
                    # visual fine-class evidence agrees with that label. This
                    # keeps ambiguous/OOD positives from receiving a hard
                    # wrong residual direction while preserving the same
                    # vehicle-subtraction and orthogonality principle.
                    f_valid = intraorth_valid_embedding
                    f_noncommon = f_valid - (f_valid * f_s).sum(
                        dim=-1, keepdim=True) * f_s
                    f_noncommon = F.normalize(f_noncommon, dim=-1, eps=1e-6)
                    fine_logits = f_valid @ domain.t()
                    true_sim = fine_logits.gather(
                        1, assigned_domains[valid].unsqueeze(1)).squeeze(1)
                    other_sim = fine_logits.masked_fill(
                        F.one_hot(assigned_domains[valid],
                                  num_classes=domain.size(0)).bool(), -1e4
                    ).max(dim=-1).values
                    # Temperature is already part of the frozen OOD design;
                    # no new tuning parameter is introduced here.
                    conf = torch.sigmoid((true_sim - other_sim) /
                                         max(self.ood_temperature, 1e-6))
                    matched_residual = domain_residual[assigned_domains[valid]]
                    projection = (f_noncommon * matched_residual).sum(dim=-1)
                    loss_intraorth = (conf * projection.pow(2)).sum() / conf.sum().clamp_min(1e-6)
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'leave_one_out':
                    # Preserve the GT class's own residual direction, while
                    # removing only residual directions belonging to the
                    # other fine classes. This retains seen-class evidence
                    # and suppresses cross-class details for generalization.
                    f_valid = intraorth_valid_embedding
                    f_noncommon = f_valid - (f_valid * f_s).sum(
                        dim=-1, keepdim=True) * f_s
                    f_noncommon = F.normalize(f_noncommon, dim=-1, eps=1e-6)
                    terms = []
                    for domain_id in assigned_domains[valid].unique().tolist():
                        sample_mask = assigned_domains[valid] == int(domain_id)
                        keep = torch.ones(domain_residual.size(0),
                                          dtype=torch.bool,
                                          device=f_common.device)
                        keep[int(domain_id)] = False
                        others = domain_residual[keep]
                        basis = torch.linalg.qr(others.t(), mode='reduced').Q.t()
                        proj = f_noncommon[sample_mask] @ basis.t()
                        terms.append(proj.pow(2).mean() /
                                     max(int(basis.size(0)), 1))
                    loss_intraorth = torch.stack(terms).mean()
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'mean_residual':
                    # Conservative geometry: collapse the five fine-class
                    # residuals to their shared mean axis.  Only this common
                    # fine-detail direction is removed/orthogonalized;
                    # class-specific residual differences remain available
                    # to the detector for seen classes.
                    shared_residual = F.normalize(
                        domain_residual.mean(dim=0), dim=0, eps=1e-6)
                    f_valid = intraorth_valid_embedding
                    f_noncommon = f_valid - (f_valid * f_s).sum(
                        dim=-1, keepdim=True) * f_s
                    f_noncommon = F.normalize(f_noncommon, dim=-1, eps=1e-6)
                    projection = (f_noncommon * shared_residual).sum(dim=-1)
                    loss_intraorth = projection.pow(2).mean()
                    class_count = 1
                elif self.dosl_intraorth_mode == 'batch_centered':
                    # Apply IntraOrth to within-batch residual variation rather
                    # than the absolute ROI semantic center.  The centered
                    # residual retains the subtract-and-orthogonalize idea
                    # while preventing a global shift of all vehicle logits.
                    f_valid = intraorth_valid_embedding
                    f_noncommon = f_valid - (f_valid * f_s).sum(
                        dim=-1, keepdim=True) * f_s
                    f_noncommon = F.normalize(f_noncommon, dim=-1, eps=1e-6)
                    centered = f_noncommon - f_noncommon.mean(dim=0, keepdim=True)
                    centered = F.normalize(centered, dim=-1, eps=1e-6)
                    residual_basis = torch.linalg.qr(
                        domain_residual.t(), mode='reduced').Q.t()
                    projection = centered @ residual_basis.t()
                    loss_intraorth = projection.pow(2).mean() / max(
                        int(residual_basis.size(0)), 1)
                    class_count = int(domain_residual.size(0))
                elif (self.dosl_intraorth_mode == 'proposal_centered' and
                      assigned_instances is not None):
                    # Unlike the earlier absolute-feature IntraOrth variants, use
                    # each GT object's own proposal mean as the center.  The
                    # feature itself may retain useful subtype and geometric
                    # evidence; only its proposal-level deviation is made
                    # orthogonal to the GT fine-class residual.
                    loss_intraorth, instance_count, delta_norm, delta_rms = (
                        self._proposal_delta_intraorth_loss(
                            intraorth_valid_embedding, matched_residual,
                            assigned_instances[valid]))
                    losses['intraorth_instance_count'] = torch.tensor(
                        float(instance_count), device=con_embedding.device)
                    losses['intraorth_delta_norm'] = delta_norm
                    losses['intraorth_delta_rms'] = delta_rms
                    class_count = int(assigned_domains[valid].unique().numel())
                elif self.dosl_intraorth_mode == 'centered_one_sided':
                    # DoSL-style semantic residual with a protection for the
                    # vehicle detector.  First remove vehicle-common content
                    # from every fine-class text embedding (the paper's
                    # subtract-then-orthogonalize step), then remove the
                    # residual mean shared by all five classes.  The latter
                    # keeps only class *differences*, rather than treating a
                    # direction common to all vehicle subtypes as nuisance.
                    #
                    # On the visual side, remove the vehicle projection as
                    # well.  Penalize only positive leakage into the matched
                    # class-difference direction.  Squaring signed values
                    # would also push already anti-aligned, useful detector
                    # features farther away and was the source of the earlier
                    # precision drop.
                    residual_mean = domain_residual.mean(dim=0, keepdim=True)
                    centered_residual = F.normalize(
                        domain_residual - residual_mean, dim=-1, eps=1e-6)
                    f_valid = intraorth_valid_embedding
                    f_noncommon = f_valid - (f_valid * f_s).sum(
                        dim=-1, keepdim=True) * f_s
                    f_noncommon = F.normalize(f_noncommon, dim=-1, eps=1e-6)
                    matched_centered = centered_residual[
                        assigned_domains[valid]]
                    projection = (f_noncommon * matched_centered).sum(dim=-1)
                    positive = F.relu(projection)
                    class_terms = []
                    for domain_id in assigned_domains[valid].unique().tolist():
                        class_mask = assigned_domains[valid] == int(domain_id)
                        class_terms.append(positive[class_mask].pow(2).mean())
                    loss_intraorth = torch.stack(class_terms).mean()
                    class_count = len(class_terms)
                elif self.dosl_intraorth_mode == 'classmean_signed':
                    # Closest implementation to DoSL Eq. (6) while retaining
                    # the fine-label supervision needed by this detector.
                    # ``matched_sim`` is the signed cosine with
                    # r_k=t_k-proj_vehicle(t_k).  Average first within each
                    # GT class, then apply a one-sided barrier: a class whose
                    # aggregate projection is already non-positive is left
                    # untouched.  This avoids the precision loss caused by
                    # squaring every proposal independently.
                    class_means = []
                    for domain_id in assigned_domains[valid].unique().tolist():
                        class_mask = assigned_domains[valid] == int(domain_id)
                        class_means.append(matched_sim[class_mask].mean())
                    loss_intraorth = torch.stack(class_means).clamp_min(0.0).mean()
                    class_count = len(class_means)
                elif self.dosl_intraorth_mode == 'classvariance':
                    # Preserve the component shared by all vehicle subtypes;
                    # remove only subtype-dependent leakage.  For each GT
                    # class k, p_k is the mean signed projection on
                    # r_k=t_k-proj_vehicle(t_k).  A variance penalty equalizes
                    # these projections instead of forcing every p_k to zero.
                    # Hence the common vehicle component survives while the
                    # fine-class residual cannot shift the representation in
                    # a class-specific way.
                    class_means = []
                    for domain_id in assigned_domains[valid].unique().tolist():
                        class_mask = assigned_domains[valid] == int(domain_id)
                        class_means.append(matched_sim[class_mask].mean())
                    means = torch.stack(class_means)
                    if means.numel() > 1:
                        loss_intraorth = (means - means.mean().detach()).pow(2).mean()
                    else:
                        loss_intraorth = means.sum() * 0.0
                    class_count = len(class_means)
                elif (self.dosl_intraorth_mode == 'quality_weighted' and
                      assigned_quality is not None):
                    # Concentrate IntraOrth on low-IoU positive proposals, which
                    # are more likely to carry background/style contamination;
                    # high-quality RoIs retain fine-class semantics.
                    quality_weight = (1.0 - assigned_quality[valid]).detach()
                    class_terms = []
                    for domain_id in assigned_domains[valid].unique().tolist():
                        class_mask = assigned_domains[valid] == int(domain_id)
                        w = quality_weight[class_mask]
                        p = matched_sim[class_mask]
                        class_terms.append((w * p.pow(2)).sum() /
                                           w.sum().clamp_min(1e-6))
                    loss_intraorth = torch.stack(class_terms).mean()
                    class_count = len(class_terms)
                elif self.dosl_intraorth_mode == 'classmean_residual_subspace_variance':
                    # Label-conditioned invariant residual subspace.  The
                    # scalar matched projection used by the older modes is
                    # sensitive to which text residual happens to be paired
                    # with a noisy ROI.  Instead, construct a fixed
                    # orthonormal basis of the *vehicle-orthogonal* text
                    # residuals and compare class centroids in that basis.
                    # Only between-class centroid variation is penalized;
                    # within-class/object variation is deliberately retained
                    # because it contains shape, edges and localization cues.
                    # The basis is text-only and detached, so the loss cannot
                    # rotate its target during fine-tuning.
                    raw_residual = dosl_text_anchors.get(
                        'domain_residual_raw', domain_residual).to(
                            f_common.device)
                    raw_residual = F.normalize(raw_residual, dim=-1, eps=1e-6)
                    residual_center = raw_residual - (
                        raw_residual * f_s.unsqueeze(0)).sum(
                            dim=-1, keepdim=True) * f_s.unsqueeze(0)
                    # QR returns an orthonormal basis for the row span.  A
                    # zero-rank span is handled by the existing zero loss.
                    q = torch.linalg.qr(residual_center.t(), mode='reduced').Q.t()
                    if q.numel() == 0:
                        loss_intraorth = f_common.sum() * 0.0
                        class_count = 0
                    else:
                        q = q.detach()
                        f_valid = intraorth_valid_embedding
                        f_noncommon = f_valid - (
                            f_valid * f_s.unsqueeze(0)).sum(
                                dim=-1, keepdim=True) * f_s.unsqueeze(0)
                        f_noncommon = F.normalize(f_noncommon, dim=-1,
                                                   eps=1e-6)
                        coordinates = f_noncommon @ q.t()
                        class_means = []
                        for domain_id in assigned_domains[valid].unique(
                                sorted=True).tolist():
                            class_mask = assigned_domains[valid] == int(domain_id)
                            class_means.append(coordinates[class_mask].mean(dim=0))
                        means = torch.stack(class_means)
                        if means.size(0) > 1:
                            # Stop-gradient on the reference mean prevents a
                            # batch's class imbalance from moving the target.
                            shared = means.mean(dim=0).detach()
                            loss_intraorth = (means - shared).pow(2).sum(dim=-1).mean()
                        else:
                            loss_intraorth = means.sum() * 0.0
                        class_count = int(means.size(0))
                elif self.dosl_intraorth_mode == 'positive_background_residual_calibration':
                    # Detection-aware IntraOrth.  Fine-class residuals are useful
                    # inside a vehicle but should not be spuriously activated
                    # by background proposals.  Keep the positive term as a
                    # class-mean variance (only subtype-dependent shifts are
                    # removed), and use the same frozen residual subspace to
                    # suppress residual responses on sampled background
                    # RoIs.  Both terms are averaged together, so no new
                    # coefficient or training hyperparameter is introduced.
                    raw_residual = dosl_text_anchors.get(
                        'domain_residual_raw', domain_residual).to(
                            f_common.device)
                    residual_center = raw_residual - (
                        raw_residual * f_s.unsqueeze(0)).sum(
                            dim=-1, keepdim=True) * f_s.unsqueeze(0)
                    q = torch.linalg.qr(residual_center.t(), mode='reduced').Q.t().detach()
                    pos_terms = []
                    for domain_id in assigned_domains[valid].unique(
                            sorted=True).tolist():
                        class_mask = assigned_domains[valid] == int(domain_id)
                        # Use the GT-matched residual for the positive class
                        # statistic; this retains label-conditioned IntraOrth.
                        pos_terms.append(matched_sim[class_mask].mean())
                    pos_means = torch.stack(pos_terms)
                    if pos_means.numel() > 1:
                        positive_loss = (pos_means - pos_means.mean().detach()).pow(2).mean()
                    else:
                        positive_loss = pos_means.sum() * 0.0
                    if (q.numel() > 0 and all_embeddings and all_targets):
                        f_all = F.normalize(torch.cat(all_embeddings, dim=0), dim=-1,
                                            eps=1e-6)
                        y_all = torch.cat(all_targets, dim=0)
                        bg = ~y_all.bool()
                        if bg.any():
                            f_bg = f_all[bg]
                            f_bg_noncommon = f_bg - (
                                f_bg * f_s.unsqueeze(0)).sum(
                                    dim=-1, keepdim=True) * f_s.unsqueeze(0)
                            f_bg_noncommon = F.normalize(f_bg_noncommon,
                                                         dim=-1, eps=1e-6)
                            background_loss = (f_bg_noncommon @ q.t()).pow(2).sum(
                                dim=-1).mean()
                        else:
                            background_loss = f_all.sum() * 0.0
                    else:
                        background_loss = positive_loss * 0.0
                    loss_intraorth = 0.5 * (positive_loss + background_loss)
                    class_count = int(pos_means.numel())
                    losses['intraorth_background_count'] = (
                        (~torch.cat(all_targets, dim=0).bool()).sum().detach().float()
                        if all_targets else torch.tensor(0.0, device=f_common.device))
                elif self.dosl_intraorth_mode == 'raw_noncommon_classmean_square':
                    # Do not renormalize after removing the vehicle axis.
                    # Re-normalizing f_perp turns a tiny residual into a
                    # unit-length vector and was the main source of excessive
                    # IntraOrth pressure in earlier variants.  The magnitude of
                    # f_perp is meaningful: CON already makes a vehicle ROI
                    # close to t_v, so its remaining non-common energy should
                    # naturally receive a small gradient.  Aggregate the
                    # GT-matched signed projections per class before squaring.
                    f_valid = intraorth_valid_embedding
                    f_perp = f_valid - (f_valid * f_s).sum(
                        dim=-1, keepdim=True) * f_s
                    matched_raw = dosl_text_anchors.get(
                        'domain_residual_raw', domain_residual).to(
                            f_common.device)
                    matched_raw = F.normalize(matched_raw, dim=-1, eps=1e-6)
                    projection = (f_perp * matched_raw[
                        assigned_domains[valid]]).sum(dim=-1)
                    class_means = []
                    for domain_id in assigned_domains[valid].unique(
                            sorted=True).tolist():
                        class_mask = assigned_domains[valid] == int(domain_id)
                        class_means.append(projection[class_mask].mean())
                    means = torch.stack(class_means)
                    loss_intraorth = means.pow(2).mean()
                    class_count = int(means.numel())
                elif self.dosl_intraorth_mode == 'shared_raw_residual_square':
                    # Paper-faithful conservative IntraOrth for the vehicle task:
                    # use the common component of all fine-class text
                    # residuals, but retain its natural (post vehicle-
                    # subtraction) magnitude.  Unit-normalizing this mean
                    # would amplify a weak/near-synonymous residual and make
                    # the regularizer stronger than its semantic evidence.
                    # Unlike matched IntraOrth, every positive ROI sees the same
                    # shared nuisance direction, so no fine-class frequency
                    # can dominate the update.
                    raw = dosl_text_anchors.get(
                        'domain_residual_raw', domain_residual).to(
                            f_common.device)
                    shared_raw = raw.mean(dim=0)
                    f_valid = intraorth_valid_embedding
                    projection = (f_valid * shared_raw.unsqueeze(0)).sum(
                        dim=-1)
                    loss_intraorth = projection.pow(2).mean()
                    class_count = 1
                elif self.dosl_intraorth_mode == 'paper_all_residual_signed':
                    # Exact DoSL Eq. (6) adapted to the detector's positive
                    # RoIs: minimize the signed similarity with *all*
                    # domain-oriented text residuals.  The residuals are
                    # already orthogonal to vehicle, so no additional visual
                    # normalization or GT-class matching is needed here.  A
                    # signed sum extracts the shared nuisance direction;
                    # squaring each class term would instead remove the whole
                    # subtype semantic span.  Keep the frozen normalized text
                    # residuals, as in the paper's cosine similarity.
                    f_valid = intraorth_valid_embedding
                    all_projection = f_valid @ domain_residual.t()
                    loss_intraorth = all_projection.sum(dim=-1).mean()
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'background_only_residual_suppression':
                    # Detection-safe IntraOrth: fine-class residuals are semantic
                    # evidence for a positive vehicle and must not be removed
                    # from it.  Apply the residual-subspace penalty only to
                    # sampled background RoIs, where such responses are
                    # necessarily spurious.  This leaves the positive CON and
                    # classification gradients bit-identical to the control
                    # while improving foreground/background ranking.
                    raw = dosl_text_anchors.get(
                        'domain_residual_raw', domain_residual).to(
                            f_common.device)
                    q = torch.linalg.qr(raw.t(), mode='reduced').Q.detach()
                    if q.numel() > 0 and all_embeddings and all_targets:
                        f_all = F.normalize(torch.cat(all_embeddings, dim=0),
                                            dim=-1, eps=1e-6)
                        y_all = torch.cat(all_targets, dim=0)
                        bg = ~y_all.bool()
                        if bg.any():
                            f_bg = f_all[bg]
                            f_bg_perp = f_bg - (f_bg * f_s.unsqueeze(0)).sum(
                                dim=-1, keepdim=True) * f_s.unsqueeze(0)
                            loss_intraorth = (f_bg_perp @ q).pow(2).sum(dim=-1).mean()
                        else:
                            loss_intraorth = f_all.sum() * 0.0
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'det_margin_nullspace_classmean':
                    # Project both modalities outside the detector's
                    # vehicle/background decision plane.  The ordinary
                    # classifier depends primarily on span{t_vehicle,
                    # t_background}; constraining that span would directly
                    # fight classification.  IntraOrth therefore uses only the
                    # residual directions in its orthogonal complement and
                    # averages the matched signed projection per GT class.
                    bg = F.normalize(dosl_text_anchors['background'].to(
                        f_common.device), dim=0, eps=1e-6)
                    det_basis = torch.linalg.qr(
                        torch.stack((f_s, bg), dim=1), mode='reduced').Q
                    raw = dosl_text_anchors.get(
                        'domain_residual_raw', domain_residual).to(
                            f_common.device)
                    residual_null = raw - (raw @ det_basis) @ det_basis.t()
                    residual_rms = residual_null.pow(2).sum(
                        dim=-1).mean().sqrt().clamp_min(1e-6).detach()
                    residual_null = residual_null / residual_rms
                    f_valid = intraorth_valid_embedding
                    visual_null = f_valid - (f_valid @ det_basis) @ det_basis.t()
                    projection = (visual_null * residual_null[
                        assigned_domains[valid]]).sum(dim=-1)
                    class_means = []
                    for domain_id in assigned_domains[valid].unique(
                            sorted=True).tolist():
                        class_mask = assigned_domains[valid] == int(domain_id)
                        class_means.append(projection[class_mask].mean())
                    loss_intraorth = torch.stack(class_means).pow(2).mean()
                    class_count = int(len(class_means))
                elif self.dosl_intraorth_mode == 'det_nullspace_square':
                    t_bg = F.normalize(
                        dosl_text_anchors['background'].to(f_common.device),
                        dim=0, eps=1e-6)
                    residual_null = matched_residual - (
                        matched_residual * t_bg).sum(dim=-1, keepdim=True) * t_bg
                    residual_null = F.normalize(residual_null, dim=-1, eps=1e-6)
                    null_projection = (intraorth_source[valid] * residual_null).sum(dim=-1)
                    class_terms = []
                    for domain_id in assigned_domains[valid].unique().tolist():
                        class_mask = assigned_domains[valid] == int(domain_id)
                        class_terms.append(null_projection[class_mask].mean().pow(2))
                    loss_intraorth = torch.stack(class_terms).mean()
                    class_count = len(class_terms)
                elif self.dosl_intraorth_mode == 'noncommon_classmean_square':
                    # Complete subtract-and-orthogonalize construction on both
                    # modalities: f_v is stripped of its vehicle projection,
                    # r_k is stripped of the same projection on text, and the
                    # signed projection is aggregated by GT fine class before
                    # squaring. This avoids both absolute-logit interference
                    # and noisy per-proposal penalties.
                    f_valid = intraorth_valid_embedding
                    f_noncommon = f_valid - (f_valid * f_s).sum(
                        dim=-1, keepdim=True) * f_s
                    f_noncommon = F.normalize(f_noncommon, dim=-1, eps=1e-6)
                    matched_noncommon = domain_residual[assigned_domains[valid]]
                    class_means = []
                    for domain_id in assigned_domains[valid].unique().tolist():
                        class_mask = assigned_domains[valid] == int(domain_id)
                        class_means.append((f_noncommon[class_mask] *
                                            matched_noncommon[class_mask]).sum(-1).mean())
                    loss_intraorth = torch.stack(class_means).pow(2).mean()
                    class_count = len(class_means)
                elif self.dosl_intraorth_mode == 'residual_pca1':
                    # Robust low-rank residual removal: correlated fine-class
                    # variation is represented by its first principal axis,
                    # rather than the full five-dimensional residual span.
                    # This preserves directions shared with vehicle and
                    # directions unrelated to the dominant subtype change.
                    residual_center = domain_residual - domain_residual.mean(
                        dim=0, keepdim=True)
                    _, _, vh = torch.linalg.svd(residual_center, full_matrices=False)
                    pca_axis = F.normalize(vh[0], dim=0, eps=1e-6)
                    f_valid = intraorth_valid_embedding
                    f_noncommon = f_valid - (f_valid * f_s).sum(
                        dim=-1, keepdim=True) * f_s
                    f_noncommon = F.normalize(f_noncommon, dim=-1, eps=1e-6)
                    projection = (f_noncommon * pca_axis).sum(dim=-1)
                    loss_intraorth = projection.pow(2).mean()
                    class_count = 1
                elif self.dosl_intraorth_mode == 'residual_crosscov':
                    # Decorrelation rather than absolute suppression.  Remove
                    # vehicle-common content from visual and text embeddings,
                    # center both sets over the current positive batch, and
                    # minimize their cross-covariance.  This learns a visual
                    # feature whose subtype residual is statistically
                    # independent of the labelled fine-class residual while
                    # preserving the vehicle-common mean and useful geometry.
                    f_valid = intraorth_valid_embedding
                    f_noncommon = f_valid - (f_valid * f_s).sum(
                        dim=-1, keepdim=True) * f_s
                    f_noncommon = F.normalize(f_noncommon, dim=-1, eps=1e-6)
                    r_valid = domain_residual[assigned_domains[valid]]
                    v_centered = f_noncommon - f_noncommon.mean(dim=0, keepdim=True)
                    r_centered = r_valid - r_valid.mean(dim=0, keepdim=True)
                    cross_cov = v_centered.t().matmul(r_centered) / max(
                        int(v_centered.size(0)), 1)
                    loss_intraorth = cross_cov.pow(2).mean()
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'spatial_lowfrequency':
                    # Isolate large-scale target appearance before applying
                    # IntraOrth.  The factual ROI embedding and its high-frequency
                    # edges/details never enter this objective, so wheels,
                    # windows and localization cues remain available to the
                    # detector.  The fixed [1,2,1] Gaussian kernel is a
                    # parameter-free scale-space definition, not a tuned
                    # hyperparameter.
                    if (pos_roi_feature_map is None or
                            pos_roi_feature_map.dim() != 4):
                        loss_intraorth = f_common.sum() * 0.0
                        class_count = 0
                    else:
                        feature_map = pos_roi_feature_map[valid].float()
                        channels = int(feature_map.size(1))
                        kernel_1d = feature_map.new_tensor([1., 2., 1.]) / 4.
                        kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
                        kernel = kernel_2d.view(1, 1, 3, 3).repeat(
                            channels, 1, 1, 1)
                        low_frequency = F.conv2d(
                            feature_map, kernel, padding=1, groups=channels)
                        low_x = low_frequency.flatten(1)
                        for fc in self.shared_fcs:
                            low_x = self.relu(F.linear(
                                low_x, fc.weight.detach(),
                                None if fc.bias is None else fc.bias.detach()))
                        low_embedding = F.linear(
                            low_x, self.fc_cls.weight.detach(),
                            None if self.fc_cls.bias is None else
                            self.fc_cls.bias.detach())
                        low_embedding = F.normalize(low_embedding, dim=-1,
                                                    eps=1e-6)
                        matched_residual_low = domain_residual[
                            assigned_domains[valid]]
                        projection = (low_embedding *
                                      matched_residual_low).sum(dim=-1)
                        class_terms = []
                        for domain_id in assigned_domains[valid].unique(
                                sorted=True).tolist():
                            class_mask = assigned_domains[valid] == int(domain_id)
                            class_terms.append(projection[class_mask].pow(2).mean())
                        loss_intraorth = torch.stack(class_terms).mean()
                        losses['intraorth_lowfrequency_projection_abs'] = (
                            projection.abs().mean().detach())
                        losses['intraorth_lowfrequency_embedding_norm'] = (
                            low_embedding.norm(dim=-1).mean().detach())
                        class_count = int(len(class_terms))
                elif self.dosl_intraorth_mode == 'class_balanced_cca':
                    # Class-balanced canonical-correlation IntraOrth.  Plain
                    # cross-covariance treats all 512x512 entries equally;
                    # its signal is therefore diluted by feature dimensions
                    # and by the dominant car group.  Here remove the
                    # vehicle axis, whiten visual and text residual
                    # coordinates using batch statistics, and penalize only
                    # the largest canonical correlation.  This is a
                    # dependency constraint, not an absolute projection:
                    # the common mean and within-class geometry remain free.
                    f_valid = intraorth_valid_embedding
                    f_noncommon = f_valid - (f_valid * f_s).sum(
                        dim=-1, keepdim=True) * f_s
                    group_ids = assigned_domains[valid]
                    present = group_ids.unique(sorted=True)
                    if present.numel() < 2:
                        loss_intraorth = f_common.sum() * 0.0
                        class_count = int(present.numel())
                    else:
                        # Inverse-frequency weights make each present GT
                        # group contribute one unit, independent of proposal
                        # multiplicity.  All statistics below are detached
                        # only where they define scale; the cross-correlation
                        # still carries the visual gradient.
                        counts = torch.stack([
                            (group_ids == int(group_id)).sum().float()
                            for group_id in present.tolist()])
                        row_weight = torch.stack([
                            1.0 / counts[present == int(group_id)].clamp_min(1.0)[0]
                            for group_id in group_ids.tolist()])
                        row_weight = row_weight / row_weight.sum().clamp_min(1e-6)
                        residual_rows = domain_residual[group_ids]
                        v_mean = (row_weight[:, None] * f_noncommon).sum(dim=0)
                        r_mean = (row_weight[:, None] * residual_rows).sum(dim=0)
                        v_centered = f_noncommon - v_mean
                        r_centered = residual_rows - r_mean
                        # Whiten the *complete* weighted covariance in its
                        # sample space.  Per-coordinate scaling is not a
                        # canonical correlation and can sum to O(D); the
                        # economy SVD below yields orthonormal whitened rows,
                        # making every canonical correlation bounded by one.
                        sqrt_weight = row_weight.sqrt()[:, None]
                        v_weighted = v_centered * sqrt_weight
                        r_weighted = r_centered * sqrt_weight
                        _, sv, vhv = torch.linalg.svd(
                            v_weighted, full_matrices=False)
                        _, sr, vhr = torch.linalg.svd(
                            r_weighted, full_matrices=False)
                        # Drop numerical null directions.  ``sqrt(eps)`` is
                        # a floating-point tolerance, not a model setting;
                        # retaining those directions would amplify roundoff
                        # and violate the [0,1] canonical-correlation bound.
                        eps_v = torch.finfo(v_weighted.dtype).eps ** 0.5
                        keep_v = sv > sv.max().clamp_min(1e-12) * eps_v
                        keep_r = sr > sr.max().clamp_min(1e-12) * eps_v
                        if keep_v.any() and keep_r.any():
                            v_white = (v_weighted @ vhv[keep_v].detach().t()) / sv[
                                keep_v].detach()
                            r_white = (r_weighted @ vhr[keep_r].detach().t()) / sr[
                                keep_r].detach()
                            cross = v_white.t().matmul(r_white)
                            # The maximum singular value is the strongest
                            # canonical correlation and is in [0,1].
                            canonical = torch.linalg.svdvals(cross)[0]
                            loss_intraorth = canonical.pow(2)
                        else:
                            canonical = f_common.sum() * 0.0
                            loss_intraorth = canonical
                        losses['intraorth_cca_max_correlation'] = canonical.detach()
                        losses['intraorth_cca_visual_var'] = v_weighted.pow(2).sum().sqrt().detach()
                        class_count = int(present.numel())
                elif self.dosl_intraorth_mode == 'counterfactual_interclass_style_delta':
                    # Counterfactual target-level style IntraOrth.  The earlier
                    # formulations penalized an *absolute* ROI embedding for
                    # containing its true fine-class residual.  That makes a
                    # vehicle detector discard shape and texture which are
                    # also needed for localization.  Here the ordinary RoI
                    # representation is never constrained directly.
                    #
                    # For each present fine group g, inject the leave-g-out
                    # channel mean/std of the *other* groups into its own
                    # proposal feature map.  Let delta be the semantic
                    # change produced solely by that cross-group style
                    # intervention.  IntraOrth makes delta orthogonal to the text
                    # contrast between g and its donor mixture.  Consequently
                    # a truck/bus/van appearance transfer is allowed to
                    # change low-level RoI statistics, but it cannot turn a
                    # vehicle semantic representation into a subtype cue.
                    #
                    # The semantic map (shared FCs and fc_cls) is frozen on
                    # this auxiliary route.  Thus the loss has no auxiliary
                    # projector to collapse and cannot rotate the detector
                    # head; its only trainable path is the proposal feature
                    # map and the fully-unfrozen visual backbone.
                    if (pos_roi_feature_map is None or
                            pos_roi_feature_map.dim() != 4):
                        loss_intraorth = f_common.sum() * 0.0
                        class_count = 0
                    else:
                        group_ids = assigned_domains[valid]
                        present = group_ids.unique(sorted=True)
                        if present.numel() < 2:
                            loss_intraorth = f_common.sum() * 0.0
                            class_count = int(present.numel())
                        else:
                            feature_map = pos_roi_feature_map[valid]
                            style_mean = feature_map.mean(dim=(2, 3))
                            style_std = feature_map.var(
                                dim=(2, 3), unbiased=False).add(1e-6).sqrt()

                            # One balanced donor prototype per source group.
                            # Donor statistics are detached, so satisfying the
                            # loss cannot be achieved by moving all style
                            # groups together or by a coupled batch collapse.
                            group_mean = {
                                int(group_id): style_mean[group_ids == group_id].mean(
                                    dim=0).detach()
                                for group_id in present.tolist()
                            }
                            group_std = {
                                int(group_id): style_std[group_ids == group_id].mean(
                                    dim=0).detach()
                                for group_id in present.tolist()
                            }
                            group_residual = {
                                int(group_id): domain_residual[int(group_id)]
                                for group_id in present.tolist()
                            }
                            target_means, target_stds, contrasts = [], [], []
                            for group_id in group_ids.tolist():
                                others = [int(other_id) for other_id in present.tolist()
                                          if int(other_id) != int(group_id)]
                                donor_mean = torch.stack(
                                    [group_mean[other_id] for other_id in others]
                                ).mean(dim=0)
                                donor_std = torch.stack(
                                    [group_std[other_id] for other_id in others]
                                ).mean(dim=0)
                                donor_residual = torch.stack(
                                    [group_residual[other_id] for other_id in others]
                                ).mean(dim=0)
                                target_means.append(donor_mean)
                                target_stds.append(donor_std)
                                contrasts.append(F.normalize(
                                    donor_residual - group_residual[int(group_id)],
                                    dim=0, eps=1e-6))
                            donor_mean = torch.stack(target_means)
                            donor_std = torch.stack(target_stds).clamp_min(1e-6)
                            text_contrast = torch.stack(contrasts).detach()

                            normalized = ((feature_map - style_mean[:, :, None, None]) /
                                          style_std[:, :, None, None])
                            counterfactual = (normalized * donor_std[:, :, None, None] +
                                              donor_mean[:, :, None, None])
                            # ``loss_dosl`` is promoted to FP32 by MMDet's
                            # loss decorator while RoIAlign retains FP16
                            # activations.  The detached frozen weights are
                            # FP32, so make this auxiliary measurement FP32
                            # explicitly (the gradient is cast back through
                            # the original RoI feature path by autograd).
                            counterfactual_x = counterfactual.float().flatten(1)
                            # Frozen detector coordinates make the intervention
                            # measurable without allowing IntraOrth to solve itself
                            # by changing the classifier/MLP parameters.
                            for fc in self.shared_fcs:
                                counterfactual_x = self.relu(F.linear(
                                    counterfactual_x, fc.weight.detach(),
                                    None if fc.bias is None else fc.bias.detach()))
                            counterfactual_embedding = F.linear(
                                counterfactual_x, self.fc_cls.weight.detach(),
                                None if self.fc_cls.bias is None else
                                self.fc_cls.bias.detach())
                            counterfactual_embedding = F.normalize(
                                counterfactual_embedding, dim=-1, eps=1e-6)
                            # Detaching the factual observation is essential:
                            # the loss regulates response to the intervention,
                            # not the true subtype-bearing ROI feature itself.
                            semantic_delta = (counterfactual_embedding -
                                              f_common[valid].detach())
                            projection = (semantic_delta * text_contrast).sum(dim=-1)
                            class_terms = []
                            for group_id in present.tolist():
                                group_mask = group_ids == int(group_id)
                                class_terms.append(projection[group_mask].pow(2).mean())
                            loss_intraorth = torch.stack(class_terms).mean()
                            losses['intraorth_counterfactual_delta_norm'] = (
                                semantic_delta.norm(dim=-1).mean().detach())
                            losses['intraorth_counterfactual_projection_abs'] = (
                                projection.abs().mean().detach())
                            class_count = int(present.numel())
                elif self.dosl_intraorth_mode in ('residual_crosscorr',
                                             'inference_residual_max',
                                             'foreground_centered_crosscorr'):
                    # Scale-free residual decorrelation.  The earlier
                    # cross-covariance implementation averaged over all
                    # D^2 entries, making a 512-D covariance numerically
                    # negligible (and therefore unable to train).  Use the
                    # squared Frobenius covariance normalized by the two
                    # centered energies instead.  The denominator is a
                    # detached statistic: it calibrates representation
                    # scale but cannot be minimized by shrinking features.
                    # This remains a pure IntraOrth geometry change and leaves the
                    # vehicle mean and within-object detector variation
                    # untouched.
                    f_valid = intraorth_valid_embedding
                    if self.dosl_intraorth_mode == 'foreground_centered_crosscorr':
                        # Center each positive object against the mean of the
                        # same image's negative/background RoIs.  This makes
                        # IntraOrth act on object-vs-scene appearance rather than on
                        # absolute RoI coordinates, while the background
                        # prototype is detached so the regularizer cannot
                        # rewrite the detector's background representation.
                        if assigned_image_ids is not None and all_embeddings:
                            bg_centers = {}
                            for image_id, emb_all in enumerate(all_embeddings):
                                target_all = all_targets[image_id]
                                bg = emb_all[target_all == 1]
                                if bg.numel() > 0:
                                    bg_centers[image_id] = bg.mean(
                                        dim=0).detach()
                            if bg_centers:
                                centered_rows = []
                                for image_id, row in zip(
                                        assigned_image_ids[valid].tolist(),
                                        f_valid):
                                    center = bg_centers.get(int(image_id), None)
                                    centered_rows.append(
                                        row - center if center is not None else row)
                                f_valid = torch.stack(centered_rows)
                            else:
                                f_valid = f_valid[valid]
                        else:
                            f_valid = f_valid[valid]
                    else:
                        f_valid = f_valid[valid]
                    f_noncommon = f_valid - (f_valid * f_s).sum(
                        dim=-1, keepdim=True) * f_s
                    f_noncommon = F.normalize(f_noncommon, dim=-1, eps=1e-6)
                    r_valid = domain_residual[assigned_domains[valid]]
                    v_centered = f_noncommon - f_noncommon.mean(
                        dim=0, keepdim=True)
                    r_centered = r_valid - r_valid.mean(dim=0, keepdim=True)
                    n_obs = max(int(v_centered.size(0)), 1)
                    cross_cov = v_centered.t().matmul(r_centered) / n_obs
                    numerator = cross_cov.pow(2).sum()
                    v_energy = v_centered.pow(2).sum() / n_obs
                    r_energy = r_centered.pow(2).sum() / n_obs
                    denominator = (v_energy * r_energy).detach().clamp_min(1e-8)
                    loss_intraorth = numerator / denominator
                    losses['intraorth_crosscorr_numerator'] = numerator.detach()
                    losses['intraorth_crosscorr_denominator'] = denominator
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'raw_residual_classmean':
                    # Use the exact residual magnitude from
                    # r_k=t_k-proj_vehicle(t_k).  Near-synonym classes with a
                    # tiny residual are naturally downweighted; genuinely
                    # informative residuals (truck/bus) retain their signal.
                    raw_residual = dosl_text_anchors.get(
                        'domain_residual_raw', None)
                    if raw_residual is None:
                        raw_residual = domain_residual
                    matched_raw = raw_residual.to(f_common.device)[
                        assigned_domains[valid]]
                    class_means = []
                    for domain_id in assigned_domains[valid].unique().tolist():
                        class_mask = assigned_domains[valid] == int(domain_id)
                        class_means.append((intraorth_source[valid][class_mask] *
                                            matched_raw[class_mask]).sum(-1).mean())
                    loss_intraorth = torch.stack(class_means).pow(2).mean()
                    class_count = len(class_means)
                elif self.dosl_intraorth_mode == 'relative_energy_classmean':
                    # Globally calibrate the residual system without
                    # normalizing individual classes.  The subtraction
                    # r_k=t_k-proj_vehicle(t_k) and its *relative* energy
                    # are retained: car+suv can stay weak while truck/bus
                    # remain stronger.  Dividing all r_k by their common RMS
                    # merely gives the complete orthogonality objective a
                    # stable, meaningful scale, instead of silently making
                    # it orders of magnitude smaller than the detector loss.
                    raw_residual = dosl_text_anchors.get(
                        'domain_residual_raw', None)
                    if raw_residual is None:
                        raw_residual = domain_residual
                    raw_residual = raw_residual.to(f_common.device)
                    residual_rms = raw_residual.pow(2).sum(dim=-1).mean().sqrt()
                    calibrated_residual = raw_residual / residual_rms.clamp_min(1e-6)
                    matched_calibrated = calibrated_residual[
                        assigned_domains[valid]]
                    class_means = []
                    for domain_id in assigned_domains[valid].unique().tolist():
                        class_mask = assigned_domains[valid] == int(domain_id)
                        class_means.append((intraorth_source[valid][class_mask] *
                                            matched_calibrated[class_mask]).sum(-1).mean())
                    loss_intraorth = torch.stack(class_means).pow(2).mean()
                    losses['intraorth_residual_rms'] = residual_rms.detach()
                    class_count = len(class_means)
                elif (self.dosl_intraorth_mode == 'relative_energy_proposal_centered'
                      and assigned_instances is not None):
                    # Keep each object's semantic centre fully available to
                    # the detector.  After vehicle subtraction, IntraOrth acts only
                    # on proposal-to-proposal fluctuations around that GT
                    # instance, where background leakage and ROI sampling
                    # noise live.  Residuals are globally RMS calibrated (not
                    # individually normalized), preserving the relative
                    # car/van/truck/bus nuisance strength.
                    raw_residual = dosl_text_anchors.get(
                        'domain_residual_raw', None)
                    if raw_residual is None:
                        raw_residual = domain_residual
                    raw_residual = raw_residual.to(f_common.device)
                    residual_rms = raw_residual.pow(2).sum(dim=-1).mean().sqrt()
                    matched_calibrated = (raw_residual /
                                          residual_rms.clamp_min(1e-6))[
                        assigned_domains[valid]]
                    loss_intraorth, instance_count, delta_norm, delta_rms = (
                        self._proposal_delta_intraorth_loss(
                            intraorth_source[valid], matched_calibrated,
                            assigned_instances[valid]))
                    losses['intraorth_residual_rms'] = residual_rms.detach()
                    losses['intraorth_instance_count'] = torch.tensor(
                        float(instance_count), device=con_embedding.device)
                    losses['intraorth_delta_norm'] = delta_norm
                    losses['intraorth_delta_rms'] = delta_rms
                    class_count = int(assigned_domains[valid].unique().numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_visualprototype_proposal_delta_relative_square'
                      and assigned_instances is not None and
                      assigned_quality is not None):
                    # Estimate the detached visual vehicle direction from the
                    # cleanest RoI of each GT object, balanced over the
                    # coarse groups. Preserve each object's semantic centre;
                    # only its proposal-to-proposal variation is constrained
                    # after common vehicle content is removed.
                    instance_ids = assigned_instances[valid]
                    f_valid = con_embedding[valid]
                    q_valid = assigned_quality[valid]
                    values, domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        domains.append(assigned_domains[valid][best])
                    f_instance = F.normalize(torch.stack(values), dim=-1,
                                             eps=1e-6)
                    y_instance = torch.stack(domains)
                    group_means = []
                    for domain_id in y_instance.unique(sorted=True).tolist():
                        group_means.append(F.normalize(
                            f_instance[y_instance == int(domain_id)].mean(0),
                            dim=0, eps=1e-6))
                    visual_common = F.normalize(
                        torch.stack(group_means).mean(0), dim=0,
                        eps=1e-6).detach()
                    visual_residual = f_valid - (
                        f_valid * visual_common.unsqueeze(0)).sum(
                            dim=-1, keepdim=True) * visual_common.unsqueeze(0)
                    raw_residual = dosl_text_anchors.get(
                        'domain_residual_raw', domain_residual).to(f_common.device)
                    residual_rms = raw_residual.pow(2).sum(
                        dim=-1).mean().sqrt().clamp_min(1e-6)
                    matched_calibrated = (raw_residual / residual_rms)[
                        assigned_domains[valid]]
                    loss_intraorth, instance_count, delta_norm, delta_rms = (
                        self._proposal_delta_intraorth_loss(
                            visual_residual, matched_calibrated, instance_ids))
                    losses['intraorth_instance_count'] = torch.tensor(
                        float(instance_count), device=con_embedding.device)
                    losses['intraorth_delta_norm'] = delta_norm
                    losses['intraorth_delta_rms'] = delta_rms
                    losses['intraorth_visual_residual_norm'] = visual_residual.norm(
                        dim=-1).mean().detach()
                    losses['intraorth_visual_common_text_sim'] = (
                        visual_common * f_s).sum(dim=-1).mean().detach()
                    losses['intraorth_residual_rms'] = residual_rms.detach()
                    class_count = int(y_instance.unique().numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_visualprototype_proposal_delta_rms_relative_square'
                      and assigned_instances is not None and
                      assigned_quality is not None):
                    # Centre-preserving proposal IntraOrth with one detached global
                    # delta RMS: a representation-scale correction, not a
                    # loss-weight change.
                    instance_ids = assigned_instances[valid]
                    f_valid = con_embedding[valid]
                    q_valid = assigned_quality[valid]
                    values, domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        domains.append(assigned_domains[valid][best])
                    f_instance = F.normalize(torch.stack(values), dim=-1,
                                             eps=1e-6)
                    y_instance = torch.stack(domains)
                    group_means = []
                    for domain_id in y_instance.unique(sorted=True).tolist():
                        group_means.append(F.normalize(
                            f_instance[y_instance == int(domain_id)].mean(0),
                            dim=0, eps=1e-6))
                    visual_common = F.normalize(torch.stack(group_means).mean(0),
                                                dim=0, eps=1e-6).detach()
                    visual_residual = f_valid - (
                        f_valid * visual_common.unsqueeze(0)).sum(
                            dim=-1, keepdim=True) * visual_common.unsqueeze(0)
                    raw_residual = dosl_text_anchors.get(
                        'domain_residual_raw', domain_residual).to(f_common.device)
                    residual_rms = raw_residual.pow(2).sum(
                        dim=-1).mean().sqrt().clamp_min(1e-6)
                    matched_calibrated = (raw_residual / residual_rms)[
                        assigned_domains[valid]]
                    loss_intraorth, instance_count, delta_norm, delta_rms = (
                        self._proposal_delta_intraorth_loss(
                            visual_residual, matched_calibrated, instance_ids,
                            normalize_global_delta=True))
                    losses['intraorth_instance_count'] = torch.tensor(
                        float(instance_count), device=con_embedding.device)
                    losses['intraorth_delta_norm'] = delta_norm
                    losses['intraorth_delta_rms'] = delta_rms
                    losses['intraorth_visual_residual_norm'] = visual_residual.norm(
                        dim=-1).mean().detach()
                    losses['intraorth_visual_common_text_sim'] = (
                        visual_common * f_s).sum(dim=-1).mean().detach()
                    losses['intraorth_residual_rms'] = residual_rms.detach()
                    class_count = int(y_instance.unique().numel())
                elif (self.dosl_intraorth_mode ==
                      'relative_energy_proposal_centered_rms'
                      and assigned_instances is not None):
                    # Same object-centred IntraOrth geometry, but calibrate the
                    # *whole batch* of proposal deltas by one detached RMS.
                    # This is a representation-scale correction, not an IntraOrth
                    # weight sweep: each object's relative delta magnitude
                    # and every text residual's relative magnitude remain
                    # intact, while the meaningful variation constraint is
                    # no longer numerically eclipsed by the detector loss.
                    raw_residual = dosl_text_anchors.get(
                        'domain_residual_raw', None)
                    if raw_residual is None:
                        raw_residual = domain_residual
                    raw_residual = raw_residual.to(f_common.device)
                    residual_rms = raw_residual.pow(2).sum(dim=-1).mean().sqrt()
                    matched_calibrated = (raw_residual /
                                          residual_rms.clamp_min(1e-6))[
                        assigned_domains[valid]]
                    loss_intraorth, instance_count, delta_norm, delta_rms = (
                        self._proposal_delta_intraorth_loss(
                            intraorth_source[valid], matched_calibrated,
                            assigned_instances[valid],
                            normalize_global_delta=True))
                    losses['intraorth_residual_rms'] = residual_rms.detach()
                    losses['intraorth_instance_count'] = torch.tensor(
                        float(instance_count), device=con_embedding.device)
                    losses['intraorth_delta_norm'] = delta_norm
                    losses['intraorth_delta_rms'] = delta_rms
                    class_count = int(assigned_domains[valid].unique().numel())
                elif (self.dosl_intraorth_mode == 'instance_group_crosscov' and
                      assigned_instances is not None):
                    # Instance-level group-invariance.  Rather than forcing
                    # every RoI's absolute projection to zero, pool positives
                    # belonging to the same GT object, subtract vehicle-common
                    # content, and make the residual-subspace scores
                    # statistically independent of the coarse group label.
                    # This is the subtract-and-orthogonalize principle at the
                    # level relevant to unseen-vehicle generalisation:
                    # no group identity should be linearly recoverable from
                    # the object representation, while its vehicle centre and
                    # RoI localisation variations remain available.
                    instance_ids = assigned_instances[valid]
                    f_valid = intraorth_source[valid]
                    instance_values, instance_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        instance_values.append(f_valid[mask].mean(dim=0))
                        instance_domains.append(
                            assigned_domains[valid][mask][0])
                    f_instance = F.normalize(torch.stack(instance_values),
                                             dim=-1, eps=1e-6)
                    y_instance = torch.stack(instance_domains)
                    f_noncommon = f_instance - (
                        f_instance * f_s).sum(dim=-1, keepdim=True) * f_s
                    raw_residual = dosl_text_anchors.get(
                        'domain_residual_raw', None)
                    if raw_residual is None:
                        raw_residual = domain_residual
                    raw_residual = raw_residual.to(f_common.device)
                    residual_rms = raw_residual.pow(2).sum(dim=-1).mean().sqrt()
                    basis = raw_residual / residual_rms.clamp_min(1e-6)
                    scores = f_noncommon @ basis.t()
                    present = torch.unique(y_instance, sorted=True)
                    # At least two groups are required to define group
                    # invariance.  Standardizing both sides turns covariance
                    # into a bounded correlation objective without a new
                    # weighting hyperparameter.
                    if present.numel() > 1 and f_instance.size(0) > 1:
                        y = F.one_hot(y_instance, num_classes=basis.size(0)).to(
                            scores.dtype)[:, present]
                        score_centered = scores - scores.mean(0, keepdim=True)
                        label_centered = y - y.mean(0, keepdim=True)
                        score_white = score_centered / score_centered.pow(2).mean(
                            0, keepdim=True).add(1e-6).sqrt()
                        label_white = label_centered / label_centered.pow(2).mean(
                            0, keepdim=True).add(1e-6).sqrt()
                        cross = score_white.t().matmul(label_white) / max(
                            int(f_instance.size(0)), 1)
                        loss_intraorth = cross.pow(2).mean()
                    else:
                        loss_intraorth = f_instance.sum() * 0.0
                    losses['intraorth_instance_count'] = torch.tensor(
                        float(f_instance.size(0)), device=con_embedding.device)
                    losses['intraorth_residual_rms'] = residual_rms.detach()
                    class_count = int(present.numel())
                elif (self.dosl_intraorth_mode in (
                      'instance_topquality_visualnegative_onesided_margin',
                      'instance_topquality_visualnegative_fixedaxis_hinge',
                      'instance_topquality_visualnegative_endpoint_smoothconflict_margin',
                      'instance_topquality_visualnegative_endpoint_conflictonly_margin',
                      'instance_topquality_frozenvisualaxis_margin',
                      'instance_topquality_frozenvisualaxis_balancedqueue_margin',
                      'instance_topquality_frozenvisualaxis_proto_margin',
                      'instance_topquality_frozenvisualaxis_proto_global_margin',
                      'instance_topquality_frozenvisualaxis_ot_margin',
                      'instance_topquality_frozenvisualaxis_ot_invvar_margin',
                      'instance_topquality_frozenvisualaxis_onesided_margin',
                      'instance_topquality_frozenvisualaxis_teachergraph_margin',
                      'instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin',
                      'instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin_reliable',
                      'instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin_plus_counterfactual',
                      self._LOSO_QUERYPCGRAD_MODE,
                      self._LOSO_QUERY_ACCEPT_MODE,
                      self._GROUPWISE_CONE_MODE,
                      'instance_topquality_fixedbias_endpoint_conflictonly_margin',
                      'instance_topquality_groupbalanced_conflictonly_margin',
                      'instance_topquality_groupbalanced_endpoint_conflictonly_margin',
                      'instance_topquality_groupbalanced_endpoint_smoothconflict_margin') and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Local conflict-only margin IntraOrth.  Keep exactly the
                    # validated top-quality mutual-nearest graph and its
                    # group-balanced reduction, but route each pair's IntraOrth
                    # gradient through the detector-task tangent.  A
                    # conflicting component is removed; an aligned IntraOrth
                    # component is retained.  This is deliberately more
                    # conservative than projecting the whole auxiliary branch.
                    instance_ids = assigned_instances[valid]
                    f_valid = (f_intraorth_common[valid]
                        if self.dosl_intraorth_variant ==
                        'balancedqueue_var_adapter' else
                        self._frozen_margin_intraorth_features(
                        f_common, f_intraorth_common)[valid]
                        if self.dosl_intraorth_mode in (
                        'instance_topquality_frozenvisualaxis_margin',
                        'instance_topquality_frozenvisualaxis_balancedqueue_margin',
                        'instance_topquality_frozenvisualaxis_proto_margin',
                        'instance_topquality_frozenvisualaxis_proto_global_margin')
                        else f_common[valid])
                    teacher_valid = (
                        teacher_common[valid]
                        if teacher_common is not None and
                        teacher_common.size(0) == f_common.size(0) else None)
                    q_valid = assigned_quality[valid]
                    d_valid = assigned_domains[valid]
                    det_valid = (detector_gradient[valid]
                                 if detector_gradient is not None else
                                 torch.zeros_like(f_valid))
                    valid_indices = torch.nonzero(
                        valid, as_tuple=False).squeeze(-1)
                    values, teacher_values, object_qualities = [], [], []
                    object_domains, object_det, object_pos_indices = [], [], []
                    object_member_indices = []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        object_qualities.append(q_valid[best])
                        if teacher_valid is not None:
                            teacher_values.append(teacher_valid[best])
                        object_member_indices.append(idx)
                        object_domains.append(d_valid[best])
                        object_pos_indices.append(valid_indices[best])
                        object_det.append(det_valid[best].detach())
                    object_features = F.normalize(torch.stack(values), dim=-1,
                                                  eps=1e-6)
                    teacher_object_features = (
                        F.normalize(torch.stack(teacher_values), dim=-1,
                                    eps=1e-6)
                        if len(teacher_values) == len(values) else None)
                    object_domains = torch.stack(object_domains)
                    object_pos_indices = torch.stack(object_pos_indices)
                    object_det = torch.stack(object_det)
                    object_qualities = torch.stack(object_qualities)
                    present = object_domains.unique(sorted=True)
                    nearpair_proto_enabled = (
                        self.dosl_intraorth_use_class_prototypes and
                        self.dosl_intraorth_mode ==
                        'instance_topquality_frozenvisualaxis_margin')
                    nearpair_current_count = int(object_features.size(0))
                    nearpair_current_proto = {}
                    if nearpair_proto_enabled:
                        # Compute the current batch's one-vote mean before
                        # reading history.  It is written only after mining,
                        # so a sample cannot match its own new prototype.
                        for group_id in object_domains.unique(
                                sorted=True).tolist():
                            group_mask = object_domains == int(group_id)
                            nearpair_current_proto[int(group_id)] = F.normalize(
                                object_features[group_mask].mean(0), dim=0,
                                eps=1e-6).detach()
                        history_features, history_domains = [], []
                        for group_id in range(int(
                                self.intraorth_nearpair_proto_count.numel())):
                            if self.intraorth_nearpair_proto_count[group_id] > 0:
                                history = (self.intraorth_nearpair_proto_sum[group_id] /
                                           self.intraorth_nearpair_proto_count[
                                               group_id].clamp_min(1e-6))
                                history_features.append(F.normalize(
                                    history, dim=0, eps=1e-6).detach())
                                history_domains.append(group_id)
                        if history_features:
                            history_features = torch.stack(history_features)
                            history_domains = torch.as_tensor(
                                history_domains, device=object_features.device,
                                dtype=object_domains.dtype)
                            object_features = torch.cat((
                                object_features, history_features), dim=0)
                            object_domains = torch.cat((
                                object_domains, history_domains), dim=0)
                            object_pos_indices = torch.cat((
                                object_pos_indices,
                                object_pos_indices.new_zeros(
                                    history_features.size(0))))
                            object_det = torch.cat((
                                object_det,
                                object_det.new_zeros(history_features.shape)), dim=0)
                            object_qualities = torch.cat((
                                object_qualities,
                                object_qualities.new_zeros(
                                    history_features.size(0))), dim=0)
                            present = object_domains.unique(sorted=True)
                            losses['intraorth_nearpair_proto_candidates'] = f_common.new_tensor(
                                float(history_features.size(0))).detach()
                        else:
                            losses['intraorth_nearpair_proto_candidates'] = f_common.new_zeros(
                                ()).detach()
                    balance_current_count = None
                    balance_current_features = None
                    if self.dosl_intraorth_mode == (
                            'instance_topquality_frozenvisualaxis_balancedqueue_margin'):
                        # Keep only a bounded, high-quality set from this
                        # batch.  Rare domains can then contribute through
                        # their detached FIFO history when absent locally.
                        selected = []
                        for group_id in present.tolist():
                            group_idx = torch.nonzero(
                                object_domains == int(group_id),
                                as_tuple=False).squeeze(-1)
                            keep = min(
                                int(group_idx.numel()),
                                self.dosl_intraorth_balance_current_per_domain)
                            top = object_qualities[group_idx].topk(
                                keep, largest=True, sorted=True).indices
                            selected.append(group_idx[top])
                        selected = torch.cat(selected) if selected else \
                            torch.empty(0, dtype=torch.long,
                                        device=object_features.device)
                        object_features = object_features[selected]
                        object_domains = object_domains[selected]
                        object_pos_indices = object_pos_indices[selected]
                        object_det = object_det[selected]
                        object_qualities = object_qualities[selected]
                        if teacher_object_features is not None:
                            teacher_object_features = teacher_object_features[selected]
                        object_member_indices = [
                            object_member_indices[int(i)] for i in selected.tolist()]
                        balance_current_count = int(object_features.size(0))
                        balance_current_features = object_features
                        current_groups = object_domains.unique(sorted=True)
                        current_group_ids = set(current_groups.tolist())
                        queue_features, queue_domains = [], []
                        support_group_count = 0
                        queue_counts = self.intraorth_balance_queue_count.detach().cpu().tolist()
                        available = [
                            group_id for group_id in range(
                                int(self.intraorth_balance_queue_count.numel()))
                            if group_id not in current_group_ids and
                            queue_counts[group_id] >=
                            self.dosl_intraorth_balance_min_support]
                        if self.dosl_intraorth_balance_equal_quota:
                            if available:
                                start = int(
                                    self.intraorth_balance_global_support_cursor.item()
                                ) % len(available)
                                take = min(
                                    self.dosl_intraorth_balance_support_domains,
                                    len(available))
                                support_ids = [
                                    available[(start + offset) % len(available)]
                                    for offset in range(take)]
                                self.intraorth_balance_global_support_cursor.add_(take)
                            else:
                                support_ids = []
                            for support_group in support_ids:
                                count = int(queue_counts[support_group])
                                sample_count = min(
                                    self.dosl_intraorth_balance_current_per_domain,
                                    count)
                                capacity = int(self.intraorth_balance_queue.size(1))
                                if count == capacity:
                                    oldest = int(
                                        self.intraorth_balance_queue_cursor[
                                            support_group].item())
                                    offsets = torch.div(
                                        torch.arange(sample_count,
                                                     device=object_features.device)
                                        * count,
                                        sample_count,
                                        rounding_mode='floor')
                                    indices = (offsets + oldest) % capacity
                                else:
                                    indices = torch.div(
                                        torch.arange(sample_count,
                                                     device=object_features.device)
                                        * count,
                                        sample_count,
                                        rounding_mode='floor')
                                queue_features.append(
                                    self.intraorth_balance_queue[
                                        support_group].index_select(
                                            0, indices).detach().clone())
                                queue_domains.append(torch.full(
                                    (sample_count,), support_group,
                                    dtype=object_domains.dtype,
                                    device=object_domains.device))
                            support_group_count = len(support_ids)
                        else:
                            support_cursors = (
                                self.intraorth_balance_support_cursor.detach()
                                .cpu().tolist())
                            for source_group_tensor in current_groups:
                                source_group = int(source_group_tensor.item())
                                if not available:
                                    continue
                                start = support_cursors[source_group] % len(available)
                                take = min(
                                    self.dosl_intraorth_balance_support_domains,
                                    len(available))
                                support_ids = [
                                    available[(start + offset) % len(available)]
                                    for offset in range(take)]
                                self.intraorth_balance_support_cursor[
                                    source_group].add_(take)
                                support_group_count += len(support_ids)
                                for support_group in support_ids:
                                    count = int(queue_counts[support_group])
                                    queue_features.append(
                                        self.intraorth_balance_queue[
                                            support_group, :count]
                                        .detach().clone())
                                    queue_domains.append(torch.full(
                                        (count,), support_group,
                                        dtype=object_domains.dtype,
                                        device=object_domains.device))
                        if queue_features:
                            cached_features = torch.cat(queue_features, dim=0)
                            cached_domains = torch.cat(queue_domains, dim=0)
                            object_features = torch.cat(
                                (object_features, cached_features), dim=0)
                            object_domains = torch.cat(
                                (object_domains, cached_domains), dim=0)
                            object_pos_indices = torch.cat((
                                object_pos_indices,
                                object_pos_indices.new_zeros(cached_features.size(0))))
                            object_det = torch.cat((
                                object_det,
                                object_det.new_zeros(cached_features.shape)), dim=0)
                        present = object_domains.unique(sorted=True)
                        with torch.no_grad():
                            capacity = int(self.intraorth_balance_queue.size(1))
                            for group_id in current_groups.tolist():
                                group_mask = object_domains[:balance_current_count] == int(group_id)
                                incoming = balance_current_features[group_mask].detach()
                                if not incoming.numel():
                                    continue
                                incoming = F.normalize(incoming, dim=-1, eps=1e-6)
                                count = int(self.intraorth_balance_queue_count[group_id].item())
                                cursor = int(self.intraorth_balance_queue_cursor[group_id].item())
                                for feature in incoming:
                                    self.intraorth_balance_queue[group_id, cursor].copy_(feature)
                                    cursor = (cursor + 1) % capacity
                                    count = min(count + 1, capacity)
                                self.intraorth_balance_queue_count[group_id] = count
                                self.intraorth_balance_queue_cursor[group_id] = cursor
                        losses['intraorth_queue_current_objects'] = f_common.new_tensor(
                            float(balance_current_count)).detach()
                        losses['intraorth_queue_support_groups'] = f_common.new_tensor(
                            float(support_group_count)).detach()
                        losses['intraorth_queue_support_objects'] = f_common.new_tensor(
                            float(sum(x.size(0) for x in queue_features))).detach()
                    if self.dosl_intraorth_mode in (
                            self._LOSO_QUERYPCGRAD_MODE,
                            self._LOSO_QUERY_ACCEPT_MODE):
                        present_group_count = int(present.numel())
                        query_index = int(self.pareto_query_cursor.item()) % \
                            max(present_group_count, 1)
                        query_group = present[query_index]
                        with torch.no_grad():
                            self.pareto_query_cursor.add_(1)
                        self._pareto_query_group = query_group.detach()

                        support_mask = _loso_support_mask(
                            object_domains, query_group)
                        object_features = object_features[support_mask]
                        object_domains = object_domains[support_mask]
                        object_pos_indices = object_pos_indices[support_mask]
                        object_det = object_det[support_mask]
                        present = object_domains.unique(sorted=True)

                        losses['pareto_query_group'] = query_group.to(
                            dtype=f_common.dtype).detach()
                        losses['pareto_query_count'] = (
                            d_valid == query_group).sum().to(
                                dtype=f_common.dtype).detach()
                        losses['pareto_present_group_count'] = f_common.new_tensor(
                            float(present_group_count)).detach()
                        losses['pareto_support_group_count'] = f_common.new_tensor(
                            float(present.numel())).detach()
                    if (self.dosl_intraorth_mode ==
                            'instance_topquality_fixedbias_endpoint_conflictonly_margin'):
                        # Build the fixed basis from visual group centres,
                        # after removing the two directions that determine
                        # the detector's vehicle/background decision.  This
                        # call only accumulates state until all groups have
                        # support; once ready, the basis is immutable.
                        generic = F.normalize(
                            dosl_text_anchors['generic'].to(
                                object_features.device), dim=0, eps=1e-6)
                        background = F.normalize(
                            dosl_text_anchors['background'].to(
                                object_features.device), dim=0, eps=1e-6)
                        task_plane = torch.linalg.qr(
                            torch.stack((generic, background), dim=1),
                            mode='reduced').Q.detach()
                        self._update_fixed_bias_basis(
                            object_features, object_domains, task_plane,
                            int(domain_residual.size(0)))
                        losses['intraorth_fixed_bias_ready'] = (
                            self.fixed_bias_basis_ready.to(
                                dtype=f_common.dtype).detach())
                        losses['intraorth_fixed_bias_rank'] = (
                            self.fixed_bias_basis_rank.to(
                                dtype=f_common.dtype).detach())
                    ot_edge_weights = None
                    ot_edge_group_ids = None
                    proto_left = proto_right = torch.empty(
                        0, dtype=torch.long, device=object_features.device)
                    if (object_features.size(0) > 1 and present.numel() > 1 and
                            self.dosl_intraorth_mode in (
                                'instance_topquality_frozenvisualaxis_ot_margin',
                                'instance_topquality_frozenvisualaxis_ot_invvar_margin')):
                        edge_left, edge_right, edge_weights, edge_groups = [], [], [], []
                        group_ids = present.tolist()
                        group_pair_id = 0
                        for left_group_pos, left_group in enumerate(group_ids):
                            left_group_idx = torch.nonzero(
                                object_domains == int(left_group),
                                as_tuple=False).squeeze(-1)
                            for right_group in group_ids[left_group_pos + 1:]:
                                right_group_idx = torch.nonzero(
                                    object_domains == int(right_group),
                                    as_tuple=False).squeeze(-1)
                                cost = 1.0 - object_features[
                                    left_group_idx] @ object_features[
                                        right_group_idx].t()
                                coupling = _detached_uniform_transport(cost)
                                grid_left = left_group_idx[:, None].expand_as(
                                    coupling).reshape(-1)
                                grid_right = right_group_idx[None, :].expand_as(
                                    coupling).reshape(-1)
                                edge_left.append(grid_left)
                                edge_right.append(grid_right)
                                edge_weights.append(coupling.reshape(-1))
                                edge_groups.append(torch.full(
                                    (coupling.numel(),), group_pair_id,
                                    device=object_features.device,
                                    dtype=torch.long))
                                group_pair_id += 1
                        if edge_left:
                            left = torch.cat(edge_left)
                            right = torch.cat(edge_right)
                            ot_edge_weights = torch.cat(edge_weights).to(
                                object_features.dtype)
                            ot_edge_group_ids = torch.cat(edge_groups)
                        else:
                            left = right = torch.empty(
                                0, dtype=torch.long, device=f_common.device)
                    elif object_features.size(0) > 1 and present.numel() > 1:
                        if self.dosl_intraorth_mode == (
                                'instance_topquality_frozenvisualaxis_balancedqueue_margin'):
                            current_count = int(balance_current_count or 0)
                            current_features = object_features[:current_count]
                            current_domains = object_domains[:current_count]
                            to_all = current_features @ object_features.t()
                            to_all = to_all.masked_fill(
                                current_domains[:, None] == object_domains[None, :],
                                -float('inf'))
                            nearest_all = to_all.argmax(dim=1)
                            all_to_current = object_features @ current_features.t()
                            all_to_current = all_to_current.masked_fill(
                                object_domains[:, None] == current_domains[None, :],
                                -float('inf'))
                            nearest_current = all_to_current.argmax(dim=1)
                            current_index = torch.arange(
                                current_count, device=object_features.device)
                            target_index = nearest_all
                            mutual = nearest_current[target_index] == current_index
                            unique_edge = ((target_index >= current_count) |
                                           (current_index < target_index))
                            keep_edge = mutual & unique_edge
                            left = current_index[keep_edge]
                            right = target_index[keep_edge]
                            losses['intraorth_queue_mutual_pairs'] = f_common.new_tensor(
                                float(left.numel())).detach()
                        else:
                            if nearpair_proto_enabled:
                                # Keep the validated baseline graph on the
                                # current objects only.  Historical class
                                # prototypes are mined in a separate graph
                                # below, so they cannot steal a current-
                                # current nearest neighbour.
                                current_count = nearpair_current_count
                                current_features = object_features[:current_count]
                                current_domains = object_domains[:current_count]
                                current_similarity = current_features @ current_features.t()
                                current_cross_group = (
                                    current_domains[:, None] !=
                                    current_domains[None, :])
                                current_similarity = current_similarity.masked_fill(
                                    ~current_cross_group, -float('inf'))
                                nearest_current = current_similarity.argmax(dim=1)
                                current_index = torch.arange(
                                    current_count, device=object_features.device)
                                current_has_target = current_cross_group.any(dim=1)
                                current_mutual = (
                                    current_has_target &
                                    current_has_target[nearest_current] &
                                    (nearest_current[nearest_current] == current_index) &
                                    (nearest_current != current_index))
                                left = current_index[
                                    current_mutual &
                                    (current_index < nearest_current)]
                                right = nearest_current[left]

                                # Add only independent current-to-history-
                                # prototype edges. A prototype chooses its
                                # nearest current object from another class,
                                # and the edge is kept only when that current
                                # object also chose this prototype.
                                prototype_count = object_features.size(0) - current_count
                                if prototype_count > 0 and current_count > 0:
                                    prototype_features = object_features[current_count:]
                                    prototype_domains = object_domains[current_count:]
                                    current_to_proto_cross = (
                                        current_domains[:, None] !=
                                        prototype_domains[None, :])
                                    proto_similarity = current_features @ prototype_features.t()
                                    proto_similarity = proto_similarity.masked_fill(
                                        ~current_to_proto_cross, -float('inf'))
                                    proto_has_target = current_to_proto_cross.any(dim=1)
                                    nearest_proto = proto_similarity.argmax(dim=1)

                                    proto_to_current_cross = (
                                        prototype_domains[:, None] !=
                                        current_domains[None, :])
                                    proto_to_current = prototype_features @ current_features.t()
                                    proto_to_current = proto_to_current.masked_fill(
                                        ~proto_to_current_cross, -float('inf'))
                                    proto_has_current = proto_to_current_cross.any(dim=1)
                                    nearest_current_for_proto = proto_to_current.argmax(dim=1)
                                    current_proto_mutual = (
                                        proto_has_target &
                                        proto_has_current[nearest_proto] &
                                        (nearest_current_for_proto[nearest_proto] == current_index))
                                    proto_left = current_index[current_proto_mutual]
                                    proto_right = current_count + nearest_proto[current_proto_mutual]
                                losses['intraorth_nearpair_current_pairs'] = f_common.new_tensor(
                                    float(left.numel())).detach()
                                losses['intraorth_nearpair_proto_pairs'] = f_common.new_tensor(
                                    float(proto_left.numel())).detach()
                            else:
                                use_teacher_graph = (
                                    self.dosl_intraorth_mode ==
                                    'instance_topquality_frozenvisualaxis_teachergraph_margin' and
                                    teacher_object_features is not None)
                                graph_features = (teacher_object_features
                                                  if use_teacher_graph else
                                                  object_features)
                                similarity = graph_features @ graph_features.t()
                                cross_group = object_domains[:, None] != object_domains[None, :]
                                if self.dosl_intraorth_finepair_subsuper_mean:
                                    from .finepair_reduction import finepair_mask
                                    cross_group = finepair_mask(object_domains)
                                similarity = similarity.masked_fill(~cross_group,
                                                                    -float('inf'))
                                nearest = similarity.argmax(dim=1)
                                object_index = torch.arange(object_features.size(0),
                                                            device=object_features.device)
                                has_target = cross_group.any(dim=1)
                                mutual = (has_target & has_target[nearest] &
                                          (nearest[nearest] == object_index) &
                                          (nearest != object_index))
                                left = object_index[mutual & (object_index < nearest)]
                                right = nearest[left]
                        if (self.dosl_intraorth_mode ==
                                'instance_topquality_frozenvisualaxis_teachergraph_margin'):
                            losses['intraorth_teacher_graph_active'] = (
                                f_common.new_tensor(float(use_teacher_graph)).detach())
                            losses['intraorth_teacher_graph_similarity'] = (
                                (teacher_object_features[left] *
                                 teacher_object_features[right]).sum(dim=-1).mean().detach()
                                if use_teacher_graph and left.numel() > 0 else
                                f_common.new_zeros(()).detach())
                        if (self.dosl_intraorth_mode ==
                                'instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin_reliable' and
                                left.numel() > 0):
                            # Batch-derived reliability filter; no extra
                            # tuned threshold. IntraOrth is unchanged for retained
                            # mutual-nearest pairs.
                            quality_cut = q_valid.median()
                            keep_reliable = ((q_valid[left] >= quality_cut) &
                                             (q_valid[right] >= quality_cut))
                            losses['intraorth_reliable_pair_keep_rate'] = (
                                keep_reliable.float().mean().detach())
                            left = left[keep_reliable]
                            right = right[keep_reliable]
                    else:
                        left = right = torch.empty(0, dtype=torch.long,
                                                    device=f_common.device)
                    if nearpair_proto_enabled:
                        losses['intraorth_nearpair_mutual_pairs'] = f_common.new_tensor(
                            float(left.numel() + proto_left.numel())).detach()
                        with torch.no_grad():
                            for group_id, prototype in nearpair_current_proto.items():
                                self.intraorth_nearpair_proto_sum[group_id].add_(
                                    prototype)
                                self.intraorth_nearpair_proto_count[group_id].add_(1.0)
                        losses['intraorth_nearpair_proto_classes'] = f_common.new_tensor(
                            float(len(nearpair_current_proto))).detach()
                        losses['intraorth_nearpair_proto_history'] = (
                            (self.intraorth_nearpair_proto_count > 0).sum()
                            .to(dtype=f_common.dtype).detach())
                    if self.dosl_intraorth_mode in (
                            self._LOSO_QUERYPCGRAD_MODE,
                            self._LOSO_QUERY_ACCEPT_MODE):
                        losses['pareto_support_pair_count'] = f_common.new_tensor(
                            float(left.numel())).detach()
                        losses['pareto_zero_intraorth_batch'] = f_common.new_tensor(
                            float(left.numel() == 0)).detach()
                    if (left.numel() > 0 or self.dosl_intraorth_mode in (
                            'instance_topquality_frozenvisualaxis_proto_margin',
                            'instance_topquality_frozenvisualaxis_proto_global_margin')):
                        if (self.dosl_intraorth_mode in (
                                'instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin',
                                'instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin_reliable',
                                'instance_topquality_frozenvisualaxis_margin',
                                'instance_topquality_frozenvisualaxis_balancedqueue_margin',
                                'instance_topquality_frozenvisualaxis_proto_margin',
                                'instance_topquality_frozenvisualaxis_proto_global_margin',
                                'instance_topquality_frozenvisualaxis_teachergraph_margin',
                                'instance_topquality_frozenvisualaxis_ot_margin',
                                'instance_topquality_frozenvisualaxis_ot_invvar_margin',
                                'instance_topquality_frozenvisualaxis_onesided_margin',
                                'instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin_plus_counterfactual',
                                self._LOSO_QUERYPCGRAD_MODE,
                                self._LOSO_QUERY_ACCEPT_MODE,
                                self._GROUPWISE_CONE_MODE)):
                            task_axis = F.normalize(
                                self.frozen_visual_task_axis.to(
                                    object_features.device),
                                dim=0, eps=1e-6)
                            pos_proto = F.normalize(
                                self.frozen_visual_pos_proto.to(
                                    object_features.device),
                                dim=0, eps=1e-6)
                            neg_proto = F.normalize(
                                self.frozen_visual_neg_proto.to(
                                    object_features.device),
                                dim=0, eps=1e-6)
                            losses['intraorth_frozen_visual_axis_norm'] = (
                                self.frozen_visual_task_axis.norm().detach())
                            losses['intraorth_frozen_visual_pos_neg_cos'] = (
                                (pos_proto * neg_proto).sum().detach())
                            if self.dosl_intraorth_mode in (
                                    'instance_topquality_frozenvisualaxis_margin',
                                    'instance_topquality_frozenvisualaxis_balancedqueue_margin',
                                    'instance_topquality_frozenvisualaxis_proto_margin',
                                    'instance_topquality_frozenvisualaxis_proto_global_margin'):
                                task_axis = F.normalize(
                                    self.frozen_visual_task_axis.to(
                                        object_features.device), dim=0, eps=1e-6)
                        elif self.dosl_intraorth_mode == (
                                'instance_topquality_fixedbias_endpoint_conflictonly_margin'):
                            # Pair mining still follows the vehicle detector
                            # margin.  The actual IntraOrth axes are the fixed
                            # bias-subspace columns constructed below.
                            generic = F.normalize(
                                dosl_text_anchors['generic'].to(
                                    object_features.device), dim=0, eps=1e-6)
                            background = F.normalize(
                                dosl_text_anchors['background'].to(
                                    object_features.device), dim=0, eps=1e-6)
                            task_axis = generic - background
                            losses['intraorth_fixed_bias_ready'] = (
                                self.fixed_bias_basis_ready.to(
                                    dtype=f_common.dtype).detach())
                            losses['intraorth_fixed_bias_rank'] = (
                                self.fixed_bias_basis_rank.to(
                                    dtype=f_common.dtype).detach())
                        elif self.dosl_intraorth_mode in (
                                'instance_topquality_visualnegative_onesided_margin',
                                'instance_topquality_visualnegative_fixedaxis_hinge',
                                'instance_topquality_visualnegative_endpoint_smoothconflict_margin',
                                'instance_topquality_visualnegative_endpoint_conflictonly_margin'):
                            # Data-derived detector axis: one vote per present
                            # positive fine group, contrasted with a detached
                            # EMA of sampled negative RoIs.  The prototypes
                            # are detached so IntraOrth cannot move its own target.
                            pos_groups = [object_features[
                                object_domains == int(group_id)].mean(0)
                                for group_id in object_domains.unique(sorted=True).tolist()]
                            pos_proto = F.normalize(torch.stack(pos_groups).mean(0),
                                                    dim=0, eps=1e-6)
                            negative_chunks = []
                            selected_negative_count = 0
                            for image_index, (emb, target) in enumerate(
                                    zip(all_embeddings, all_targets)):
                                neg_mask = target.to(emb.device) == 1
                                if neg_mask.any():
                                    neg_features = F.normalize(
                                        emb[neg_mask].float(), dim=-1,
                                        eps=1e-6)
                                    # Keep the more background-like half of
                                    # negative RoIs.  This removes ambiguous
                                    # near-object proposals from the negative
                                    # prototype without introducing a tuned
                                    # threshold.
                                    score = (all_negative_scores[image_index]
                                             if image_index < len(all_negative_scores)
                                             else None)
                                    if score is not None and score.numel() == neg_mask.numel():
                                        neg_score = score[neg_mask]
                                        cutoff = neg_score.detach().median()
                                        keep = neg_score >= cutoff
                                        if keep.any():
                                            neg_features = neg_features[keep]
                                    selected_negative_count += int(neg_features.size(0))
                                    negative_chunks.append(neg_features.mean(0))
                            if negative_chunks:
                                neg_current = F.normalize(
                                    torch.stack(negative_chunks).mean(0),
                                    dim=0, eps=1e-6)
                                with torch.no_grad():
                                    momentum = 0.90
                                    if (self.dosl_intraorth_mode ==
                                            'instance_topquality_visualnegative_fixedaxis_hinge'):
                                        # The new mode uses a cumulative,
                                        # one-vote mean rather than an EMA.  A
                                        # slowly moving reference is essential
                                        # because the IntraOrth axis itself is used
                                        # as a target for the detector.
                                        count = self.visual_negative_proto_count.item()
                                        if count <= 0:
                                            self.visual_negative_proto.copy_(
                                                neg_current.detach())
                                        else:
                                            self.visual_negative_proto.add_(
                                                (neg_current.detach() -
                                                 self.visual_negative_proto) /
                                                float(count + 1.0))
                                    elif self.visual_negative_proto_count.item() <= 0:
                                        self.visual_negative_proto.copy_(neg_current.detach())
                                    else:
                                        self.visual_negative_proto.mul_(momentum).add_(
                                            neg_current.detach(), alpha=1.0 - momentum)
                                    self.visual_negative_proto_count.add_(1.0)
                            if self.visual_negative_proto_count.item() > 0:
                                neg_proto = F.normalize(self.visual_negative_proto,
                                                        dim=0, eps=1e-6)
                            elif negative_chunks:
                                neg_proto = F.normalize(torch.stack(negative_chunks).mean(0),
                                                        dim=0, eps=1e-6)
                            else:
                                neg_proto = pos_proto.detach()
                            visual_delta = pos_proto.detach() - neg_proto.detach()
                            if (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualnegative_fixedaxis_hinge'):
                                # Accumulate one detached visual support vote
                                # per batch.  The resulting axis is bounded and
                                # cannot rotate with a single unstable batch.
                                with torch.no_grad():
                                    self.intraorth_visual_proto_sum.add_(visual_delta)
                                    self.intraorth_visual_proto_count.add_(1.0)
                                task_axis = F.normalize(
                                    self.intraorth_visual_proto_sum /
                                    self.intraorth_visual_proto_count.clamp_min(1.0),
                                    dim=0, eps=1e-6)
                                losses['intraorth_visual_axis_ref_count'] = (
                                    self.intraorth_visual_proto_count.detach())
                            else:
                                task_axis = None
                            # The one-sided variant deliberately retains the
                            # natural norm of the visual separation.  When
                            # positive and negative RoIs are nearly identical,
                            # IntraOrth should become weak rather than amplify a
                            # noisy normalized direction.
                            if task_axis is None:
                                task_axis = (visual_delta if self.dosl_intraorth_mode ==
                                             'instance_topquality_visualnegative_onesided_margin'
                                             else F.normalize(visual_delta, dim=0, eps=1e-6))
                            losses['intraorth_visual_axis_norm'] = visual_delta.norm().detach()
                            losses['intraorth_visual_pos_neg_cos'] = (
                                (pos_proto * neg_proto).sum().detach())
                            losses['intraorth_visual_negative_count'] = (
                                self.visual_negative_proto_count.detach())
                            losses['intraorth_visual_negative_selected'] = object_features.new_tensor(
                                float(selected_negative_count)).detach()
                        else:
                            generic = F.normalize(dosl_text_anchors['generic'].to(
                                object_features.device), dim=0, eps=1e-6)
                            background = F.normalize(dosl_text_anchors['background'].to(
                                object_features.device), dim=0, eps=1e-6)
                            task_axis = generic - background
                        margin = (object_features * task_axis).sum(dim=-1)
                        if nearpair_proto_enabled:
                            # Prototypes alter only the candidate graph.  Keep
                            # the baseline margin-scale calibration on the
                            # current trainable objects, so adding history
                            # cannot change the IntraOrth normalization side path.
                            margin_for_scale = margin[:nearpair_current_count]
                        else:
                            margin_for_scale = (
                                torch.cat((margin[left], margin[right]))
                                if (balance_current_count is not None and
                                    left.numel() > 0) else
                                margin[:balance_current_count]
                                if balance_current_count is not None else margin)
                        margin_rms = (margin_for_scale - margin_for_scale.mean()).square().mean().sqrt()
                        if (self.dosl_intraorth_mode ==
                                'instance_topquality_frozenvisualaxis_ot_invvar_margin' and
                                ot_edge_weights is not None):
                            object_margin_var = []
                            for member_idx in object_member_indices:
                                member_feature = F.normalize(
                                    f_valid[member_idx], dim=-1, eps=1e-6)
                                member_margin = member_feature @ task_axis
                                object_margin_var.append(
                                    member_margin.var(unbiased=False).detach())
                            object_margin_var = torch.stack(object_margin_var)
                            reliability = 1.0 / (
                                object_margin_var[left] +
                                object_margin_var[right] + 1e-4)
                            ot_edge_weights = ot_edge_weights * reliability
                            # Restore one total vote per group-pair after
                            # inverse-variance reweighting.
                            for group_pair_id in ot_edge_group_ids.unique().tolist():
                                group_pair_mask = (
                                    ot_edge_group_ids == int(group_pair_id))
                                ot_edge_weights[group_pair_mask] = (
                                    ot_edge_weights[group_pair_mask] /
                                    ot_edge_weights[group_pair_mask].sum().clamp_min(1e-12))
                            losses['intraorth_invvar_mean'] = reliability.mean().detach()
                        if ot_edge_weights is not None:
                            losses['intraorth_ot_edge_count'] = margin.new_tensor(
                                float(ot_edge_weights.numel())).detach()
                            losses['intraorth_ot_effective_edges'] = (
                                ot_edge_weights.sum().square() /
                                ot_edge_weights.square().sum().clamp_min(1e-12)
                            ).detach()
                        # Calibrate the denominator from a short, deterministic
                        # prefix of training batches.  The decay is derived
                        # from the requested window, so K=1 preserves the
                        # historical first-batch behavior and K>1 provides an
                        # approximately K-batch EMA.  Once the prefix is
                        # complete, freeze the reference to avoid a feedback
                        # loop in which IntraOrth shrinks its own denominator.
                        calibration_batches = max(
                            int(self.dosl_margin_scale_calibration_batches), 1)
                        updates = int(self.intraorth_support_margin_scale_updates.item())
                        # Only a batch with an actual mutual-nearest IntraOrth pair
                        # is eligible to calibrate the denominator.  Batches
                        # with one group (or no valid pair) must not consume
                        # the calibration budget or alter the scale.
                        if self.dosl_legacy_firstvalid:
                            self._legacy_firstvalid_margin_scale(margin_rms)
                        elif (not hasattr(self, 'frozen_visual_class_scales') and
                                self.dosl_lambda_intraorth != 0.0 and
                                left.numel() > 0 and
                                not self._offline_margin_scale_calibrating and
                                updates < calibration_batches):
                            with torch.no_grad():
                                current_scale = margin_rms.detach().clamp_min(1e-3)
                                if updates == 0:
                                    self.intraorth_support_margin_scale.copy_(current_scale)
                                else:
                                    decay = (calibration_batches - 1.0) / float(
                                        calibration_batches)
                                    self.intraorth_support_margin_scale.mul_(decay).add_(
                                        current_scale, alpha=1.0 - decay)
                                self.intraorth_support_margin_scale_updates.add_(1)
                                if updates + 1 >= calibration_batches:
                                    self.intraorth_support_margin_scale_ready.fill_(True)
                        losses['intraorth_support_margin_scale'] = (
                            self.intraorth_support_margin_scale.detach())
                        losses['intraorth_support_margin_scale_updates'] = (
                            self.intraorth_support_margin_scale_updates.to(
                                dtype=f_common.dtype).detach())
                        losses['intraorth_support_margin_scale_ready'] = (
                            self.intraorth_support_margin_scale_ready.to(
                                dtype=f_common.dtype).detach())
                        if self.dosl_legacy_firstvalid:
                            losses['intraorth_legacy_firstvalid_active'] = (
                                f_common.new_ones(()).detach())
                        pair_features = object_features[left] - object_features[right]
                        pair_detector = object_det[left] - object_det[right]
                        # Calibrate only on batches with a real IntraOrth pair.  The
                        # scale is the centred margin RMS used by the proven
                        # IntraOrth normalization, not the much smaller mutual-pair
                        # discrepancy (which would amplify gradients).
                        if self._offline_margin_scale_calibrating and left.numel() > 0:
                            self._offline_margin_scale_values.append(
                                margin_rms.detach())
                        # Keep the fixed visual axis unit-normalized, but use
                        # the same frozen support scale as the former margin
                        # mode.  This makes the 0.1 margin a relative margin
                        # (ten percent of observed vehicle support), rather
                        # than an impossible absolute cosine gap when the
                        # data-derived axis has a small projection range.
                        axis_for_margin = task_axis
                        if (self.dosl_intraorth_mode ==
                                'instance_topquality_visualnegative_fixedaxis_hinge'):
                            axis_for_margin = task_axis / self.intraorth_support_margin_scale.detach().clamp_min(1e-3)
                        class_axes = getattr(self, 'frozen_visual_class_axes', None)
                        if self.dosl_intraorth_finepair_subsuper_mean and class_axes is not None:
                            from .finepair_reduction import superclass_ids
                            pair_major = superclass_ids(object_domains[left])
                            assert bool((pair_major >= 0).all())
                            pair_axis = F.normalize(
                                class_axes.to(object_features.device)[pair_major],
                                dim=-1, eps=1e-6)
                        else:
                            pair_axis = axis_for_margin.unsqueeze(0).expand_as(pair_features)
                        if hasattr(self, 'frozen_visual_class_scales'):
                            for c in range(3):
                                cmask = pair_major == c
                                delta = (pair_features[cmask] * pair_axis[cmask]).sum(-1)
                                losses[f'intraorth_class{c}_pairs'] = f_common.new_tensor(float(cmask.sum())).detach()
                                losses[f'intraorth_class{c}_projection_delta'] = delta.abs().mean().detach() if delta.numel() else f_common.new_zeros(())
                                losses[f'intraorth_class{c}_pair_raw'] = (delta / self.frozen_visual_class_scales[c]).square().mean().detach() if delta.numel() else f_common.new_zeros(())
                        pair_losses = []
                        pair_loss_domains = []
                        protected_pair_flags = []
                        skipped_pair_flags = []
                        if self.dosl_intraorth_mode == (
                                'instance_topquality_frozenvisualaxis_balancedqueue_margin'):
                            pair_groups = sorted({
                                tuple(sorted((int(object_domains[l].item()),
                                              int(object_domains[r].item()))))
                                for l, r in zip(left.tolist(), right.tolist())})
                        else:
                            pair_groups = object_domains.unique(sorted=True).tolist()
                        for group_id in pair_groups:
                            if (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualnegative_fixedaxis_hinge'):
                                # Each mined pair receives exactly one vote,
                                # assigned by its left endpoint.  The older
                                # endpoint modes intentionally use the union
                                # mask below for backward compatibility.
                                pair_mask = (object_domains[left] == int(group_id))
                            elif (self.dosl_intraorth_mode ==
                                  'instance_topquality_frozenvisualaxis_balancedqueue_margin'):
                                left_domains = object_domains[left]
                                right_domains = object_domains[right]
                                pair_mask = (
                                    ((left_domains == group_id[0]) &
                                     (right_domains == group_id[1])) |
                                    ((left_domains == group_id[1]) &
                                     (right_domains == group_id[0])))
                            else:
                                pair_mask = ((object_domains[left] == int(group_id)) |
                                             (object_domains[right] == int(group_id)))
                            if pair_mask.any():
                                if self.dosl_intraorth_mode in (
                                        'instance_topquality_frozenvisualaxis_ot_margin',
                                        'instance_topquality_frozenvisualaxis_ot_invvar_margin'):
                                    pair_projection = (
                                        pair_features[pair_mask] *
                                        pair_axis[pair_mask] /
                                        self.intraorth_support_margin_scale.detach().clamp_min(1e-3)
                                    ).sum(dim=-1)
                                    local_weight = ot_edge_weights[pair_mask]
                                    pair_losses.append(
                                        (local_weight * pair_projection.square()).sum() /
                                        local_weight.sum().clamp_min(1e-12))
                                    continue
                                if self.dosl_intraorth_mode == (
                                        'instance_topquality_frozenvisualaxis_onesided_margin'):
                                    pair_left = left[pair_mask]
                                    pair_right = right[pair_mask]
                                    choose_left = margin[pair_left] <= margin[pair_right]
                                    low = torch.where(
                                        choose_left.unsqueeze(-1),
                                        object_features[pair_left],
                                        object_features[pair_right])
                                    high = torch.where(
                                        choose_left.unsqueeze(-1),
                                        object_features[pair_right],
                                        object_features[pair_left])
                                    normalized_axis = (
                                        pair_axis[pair_mask] /
                                        self.intraorth_support_margin_scale.detach().clamp_min(1e-3))
                                    pair_losses.append(
                                        (((high.detach() - low) * normalized_axis)
                                         .sum(dim=-1).square().mean()))
                                    continue
                                if self.dosl_intraorth_mode in (
                                        'instance_topquality_frozenvisualaxis_margin',
                                        'instance_topquality_frozenvisualaxis_balancedqueue_margin',
                                        'instance_topquality_frozenvisualaxis_proto_margin',
                                        'instance_topquality_frozenvisualaxis_proto_global_margin',
                                        'instance_topquality_frozenvisualaxis_teachergraph_margin',
                                        self._GROUPWISE_CONE_MODE):
                                    # Keep the frozen visual axis, top-quality
                                    # pair graph and margin scale, while
                                    # removing only endpoint conflict handling.
                                    if hasattr(self, 'frozen_visual_class_scales'):
                                        pair_scale = self.frozen_visual_class_scales[pair_major[pair_mask]].detach().unsqueeze(-1)
                                    else:
                                        pair_scale = self.intraorth_support_margin_scale.detach().clamp_min(1e-3)
                                    pair_projection = (
                                        pair_features[pair_mask] * pair_axis[pair_mask] / pair_scale
                                    ).sum(dim=-1)
                                    pair_losses.append(pair_projection.square().mean())
                                    pair_loss_domains.append(int(group_id))
                                    continue
                                if (self.dosl_intraorth_mode ==
                                        self._LOSO_QUERY_ACCEPT_MODE):
                                    # Keep the exact reference forward IntraOrth;
                                    # a dedicated hook later accepts or drops
                                    # its whole gradient using the held-out
                                    # query group's real detector gradient.
                                    pair_projection = (
                                        pair_features[pair_mask] *
                                        pair_axis[pair_mask] /
                                        self.intraorth_support_margin_scale.detach().clamp_min(1e-3)
                                    ).sum(dim=-1)
                                    pair_losses.append(pair_projection.square().mean())
                                    continue
                                if (self.dosl_intraorth_mode ==
                                        'instance_topquality_fixedbias_endpoint_conflictonly_margin'):
                                    # The pair graph is mined in the
                                    # vehicle/background margin, but the
                                    # endpoint IntraOrth is evaluated independently
                                    # along each fixed bias-basis column.  The
                                    # custom backward removes only the local
                                    # component that conflicts with detector
                                    # classification, exactly as in the
                                    # validated endpoint-conflict mode.
                                    if bool(self.fixed_bias_basis_ready.item()):
                                        rank = int(self.fixed_bias_basis_rank.item())
                                        basis = self.fixed_bias_basis[:, :rank].to(
                                            object_features.device,
                                            dtype=object_features.dtype)
                                        pair_left = left[pair_mask]
                                        pair_right = right[pair_mask]
                                        for basis_id in range(rank):
                                            basis_axis = basis[:, basis_id].unsqueeze(0).expand(
                                                pair_left.numel(), -1)
                                            pair_losses.append(
                                                _EndpointConflictOnlyMarginIntraOrth.apply(
                                                    object_features[pair_left],
                                                    object_features[pair_right],
                                                    basis_axis,
                                                    object_det[pair_left],
                                                    object_det[pair_right]))
                                    continue
                                if (self.dosl_intraorth_mode in (
                                        'instance_topquality_visualnegative_onesided_margin',
                                        'instance_topquality_visualnegative_fixedaxis_hinge',
                                        'instance_topquality_visualnegative_endpoint_smoothconflict_margin',
                                        'instance_topquality_visualnegative_endpoint_conflictonly_margin',
                                        'instance_topquality_frozenvisualaxis_margin',
                                        'instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin',
                                        'instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin_reliable',
                                        'instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin_plus_counterfactual',
                                        self._LOSO_QUERYPCGRAD_MODE,
                                        'instance_topquality_groupbalanced_endpoint_conflictonly_margin',
                                        'instance_topquality_groupbalanced_endpoint_smoothconflict_margin')):
                                    # Project each endpoint independently;
                                    # differencing detector gradients can
                                    # cancel and conceal a genuine local
                                    # conflict.
                                    if self.dosl_intraorth_mode == (
                                            'instance_topquality_visualnegative_onesided_margin'):
                                        # Only the weaker endpoint is updated;
                                        # the stronger endpoint is detached as
                                        # a target, preventing known-class AP
                                        # loss while transferring its margin.
                                        pair_left = left[pair_mask]
                                        pair_right = right[pair_mask]
                                        choose_left = margin[pair_left] <= margin[pair_right]
                                        low = torch.where(choose_left.unsqueeze(-1),
                                                          object_features[pair_left],
                                                          object_features[pair_right])
                                        high = torch.where(choose_left.unsqueeze(-1),
                                                           object_features[pair_right],
                                                           object_features[pair_left])
                                        det_low = torch.where(choose_left.unsqueeze(-1),
                                                              object_det[pair_left],
                                                              object_det[pair_right])
                                        pair_losses.append(_OneSidedSmoothMarginIntraOrth.apply(
                                            low, high,
                                            pair_axis[pair_mask] /
                                            self.intraorth_support_margin_scale.detach().clamp_min(1e-3),
                                            det_low))
                                    elif (self.dosl_intraorth_mode ==
                                          'instance_topquality_visualnegative_fixedaxis_hinge'):
                                        pair_left = left[pair_mask]
                                        pair_right = right[pair_mask]
                                        choose_left = margin[pair_left] <= margin[pair_right]
                                        low = torch.where(choose_left.unsqueeze(-1),
                                                          object_features[pair_left],
                                                          object_features[pair_right])
                                        high = torch.where(choose_left.unsqueeze(-1),
                                                           object_features[pair_right],
                                                           object_features[pair_left])
                                        det_low = torch.where(choose_left.unsqueeze(-1),
                                                              object_det[pair_left],
                                                              object_det[pair_right])
                                        low_object = torch.where(
                                            choose_left, pair_left, pair_right)
                                        low_pos = object_pos_indices[low_object]
                                        protected_low = protected_by_pos[low_pos]
                                        floor_violated_low = (
                                            floor_violated_by_pos[low_pos])
                                        teacher_direction = -f_s.unsqueeze(0).expand_as(low)
                                        protected_pair_flags.append(protected_low)
                                        skipped_pair_flags.append(
                                            protected_low & floor_violated_low)
                                        pair_losses.append(
                                            _ProtectedOneSidedHingeMarginIntraOrth.apply(
                                                low, high,
                                                pair_axis[pair_mask], det_low,
                                                low.new_tensor(float(
                                                    self.dosl_intraorth_margin)),
                                                protected_low,
                                                floor_violated_low,
                                                teacher_direction))
                                    elif not self.dosl_intraorth_local_gradient_protection:
                                        # Ablate only the endpoint gradient projection:
                                        # preserve pair mining, normalization, forward
                                        # objective and group-balanced reduction.
                                        pair_delta = (
                                            object_features[left][pair_mask] -
                                            object_features[right][pair_mask])
                                        scaled_axis = (
                                            pair_axis[pair_mask] /
                                            self.intraorth_support_margin_scale.detach().clamp_min(1e-3))
                                        pair_losses.append(
                                            (pair_delta * scaled_axis).sum(dim=-1).square().mean())
                                    else:
                                        conflict_fn = (
                                            _EndpointSmoothConflictMarginIntraOrth
                                            if self.dosl_intraorth_mode.endswith(
                                                'endpoint_smoothconflict_margin')
                                            else _EndpointConflictOnlyMarginIntraOrth)
                                        pair_losses.append(conflict_fn.apply(
                                            object_features[left][pair_mask],
                                            object_features[right][pair_mask],
                                            pair_axis[pair_mask] /
                                            self.intraorth_support_margin_scale.detach().clamp_min(1e-3),
                                            object_det[left][pair_mask],
                                            object_det[right][pair_mask]))
                                else:
                                    # _ConflictOnlyIntraOrth returns the same
                                    # forward squared projection but removes
                                    # only locally opposing gradients.
                                    pair_losses.append(_ConflictOnlyIntraOrth.apply(
                                        pair_features[pair_mask],
                                        pair_axis[pair_mask] /
                                        self.intraorth_support_margin_scale.detach().clamp_min(1e-3),
                                        pair_detector[pair_mask]))
                        if protected_pair_flags:
                            protected_flags = torch.cat(protected_pair_flags)
                            skipped_flags = torch.cat(skipped_pair_flags)
                            losses['intraorth_protected_low_rate'] = (
                                protected_flags.float().mean().detach())
                            losses['intraorth_floor_skip_rate'] = (
                                skipped_flags.float().mean().detach())
                            losses['intraorth_floor_skip_count'] = (
                                skipped_flags.sum().detach().float())
                        loss_intraorth = (torch.stack(pair_losses).mean()
                                    if pair_losses else
                                    f_common.sum() * 0.0)
                        if self.dosl_intraorth_finepair_subsuper_mean:
                            from .finepair_reduction import superclass_mean
                            loss_intraorth = superclass_mean(
                                pair_losses, pair_loss_domains, f_common.sum() * 0.0)
                        if nearpair_proto_enabled:
                            # The baseline current-current loss is complete
                            # before this block. Add the independent
                            # current-to-prototype loss with its own bounded
                            # coefficient; prototype edges never change the
                            # baseline pair reduction above.
                            baseline_loss_intraorth = loss_intraorth
                            proto_loss = f_common.sum() * 0.0
                            if proto_left.numel() > 0:
                                proto_projection = (
                                    (object_features[proto_left] -
                                     object_features[proto_right]) *
                                    task_axis.unsqueeze(0) /
                                    self.intraorth_support_margin_scale.detach().clamp_min(1e-3)
                                ).sum(dim=-1)
                                proto_group_terms = []
                                for group_id in object_domains[torch.cat(
                                        (proto_left, proto_right))].unique(
                                            sorted=True).tolist():
                                    endpoint_mask = (
                                        (object_domains[proto_left] == int(group_id)) |
                                        (object_domains[proto_right] == int(group_id)))
                                    if endpoint_mask.any():
                                        proto_group_terms.append(
                                            proto_projection[endpoint_mask].square().mean())
                                if proto_group_terms:
                                    proto_loss = torch.stack(proto_group_terms).mean()
                                    # Bound the auxiliary term relative to the
                                    # baseline IntraOrth magnitude. For small
                                    # prototype errors this is the configured
                                    # linear weight; for stale/noisy history
                                    # the contribution saturates instead of
                                    # overwhelming the detector constraint.
                                    baseline_scale = baseline_loss_intraorth.detach().clamp_min(
                                        1e-6)
                                    proto_component = (
                                        self.dosl_intraorth_proto_weight * baseline_scale *
                                        torch.tanh(proto_loss / baseline_scale))
                                    loss_intraorth = loss_intraorth + proto_component
                                else:
                                    proto_component = f_common.sum() * 0.0
                            else:
                                proto_component = f_common.sum() * 0.0
                            losses['intraorth_nearpair_baseline_raw'] = baseline_loss_intraorth.detach()
                            losses['intraorth_nearpair_proto_raw'] = proto_loss.detach()
                            losses['intraorth_nearpair_proto_weighted_raw'] = (
                                proto_component.detach())
                        if (self.dosl_intraorth_mode ==
                                'instance_topquality_frozenvisualaxis_balancedqueue_margin'):
                            losses['intraorth_queue_mutual_pairs'] = f_common.new_tensor(
                                float(left.numel())).detach()

                        if (self.dosl_intraorth_mode ==
                                'instance_topquality_frozenvisualaxis_proto_margin'):
                            # InterSep-style class prototypes supplement the
                            # within-batch IntraOrth graph.  Each source fine class
                            # gets one detached endpoint from another class;
                            # source classes are reduced equally.
                            current_proto = {}
                            for group_id in object_domains.unique(
                                    sorted=True).tolist():
                                mask = object_domains == int(group_id)
                                current_proto[int(group_id)] = F.normalize(
                                    object_features[mask].mean(0), dim=0,
                                    eps=1e-6).detach()
                            proto_features, proto_ids = [], []
                            for group_id in range(int(self.intraorth_group_proto_count.numel())):
                                if self.intraorth_group_proto_count[group_id] > 0:
                                    p = self.intraorth_group_proto_sum[group_id] / self.intraorth_group_proto_count[group_id].clamp_min(1e-6)
                                    p = F.normalize(p, dim=0, eps=1e-6).detach()
                                    proto_features.append(p)
                                    proto_ids.append(group_id)
                                elif group_id in current_proto:
                                    proto_features.append(current_proto[group_id])
                                    proto_ids.append(group_id)
                            if proto_features and len(proto_features) > 1:
                                proto_features = torch.stack(proto_features)
                                proto_ids = torch.as_tensor(
                                    proto_ids, device=object_features.device,
                                    dtype=torch.long)
                                similarity = object_features @ proto_features.t()
                                allowed = (object_domains[:, None] !=
                                           proto_ids[None, :])
                                masked = similarity.masked_fill(
                                    ~allowed, -float('inf'))
                                has_target = allowed.any(dim=1)
                                nearest = masked.argmax(dim=1)
                                valid_source = has_target
                                if valid_source.any():
                                    target = proto_features[nearest].detach()
                                    proto_projection = (
                                        (object_features - target) *
                                        task_axis.unsqueeze(0) /
                                        self.intraorth_support_margin_scale.detach().clamp_min(1e-3)
                                    ).sum(dim=-1)
                                    proto_terms = {}
                                    for source_id in object_domains[valid_source].unique(
                                            sorted=True).tolist():
                                        source_mask = valid_source & (
                                            object_domains == int(source_id))
                                        proto_terms[int(source_id)] = (
                                            proto_projection[source_mask].square().mean())
                                    if proto_terms:
                                        proto_loss = torch.stack(
                                            list(proto_terms.values())).mean()
                                        loss_intraorth = loss_intraorth + (
                                            self.dosl_intraorth_proto_weight * proto_loss)
                                        losses['intraorth_proto_loss'] = proto_loss.detach()
                                        losses['intraorth_proto_group_count'] = (
                                            proto_features.new_tensor(
                                                float(len(proto_terms))).detach())
                                        losses['intraorth_proto_memory_count'] = (
                                            (self.intraorth_group_proto_count > 0).sum()
                                            .to(dtype=proto_features.dtype).detach())
                            with torch.no_grad():
                                # One update per fine class per batch, matching
                                # InterSep's class-balanced EMA update semantics.
                                for group_id, p in current_proto.items():
                                    count = self.intraorth_group_proto_count[group_id]
                                    if count <= 0:
                                        self.intraorth_group_proto_sum[group_id].copy_(p)
                                    else:
                                        self.intraorth_group_proto_sum[group_id].mul_(0.9).add_(
                                            p, alpha=0.1)
                                    self.intraorth_group_proto_count[group_id].fill_(1.0)

                        if (self.dosl_intraorth_mode ==
                                'instance_topquality_frozenvisualaxis_proto_global_margin'):
                            # Maintain a true per-instance cumulative mean for
                            # each fine class. Unlike the legacy EMA mode above,
                            # frequent batch appearances do not get an arbitrary
                            # fixed-size vote and rare classes do not have a
                            # rapidly moving target.
                            current_proto = {}
                            for group_id in object_domains.unique(
                                    sorted=True).tolist():
                                mask = object_domains == int(group_id)
                                current_proto[int(group_id)] = F.normalize(
                                    object_features[mask].mean(0), dim=0,
                                    eps=1e-6).detach()

                            proto_schedule = 0.0
                            proto_iter = int(getattr(
                                self, 'dosl_intraorth_proto_iter', 0))
                            if proto_iter >= self.dosl_intraorth_proto_start_iter:
                                if self.dosl_intraorth_proto_ramp_iters <= 0:
                                    proto_schedule = 1.0
                                else:
                                    proto_schedule = min(
                                        (proto_iter - self.dosl_intraorth_proto_start_iter + 1) /
                                        float(self.dosl_intraorth_proto_ramp_iters), 1.0)

                            proto_loss = object_features.sum() * 0.0
                            proto_endpoint_count = 0
                            proto_source_group_count = 0
                            if left.numel() > 0 and proto_schedule > 0.0:
                                # Restrict prototype guidance to the exact
                                # mutual-nearest cross-fine-class edges used by
                                # IntraOrth. Each endpoint targets the global mean of
                                # its paired endpoint's fine class.
                                proto_by_group = {}
                                for group_id in range(
                                        int(self.intraorth_group_proto_count.numel())):
                                    count = self.intraorth_group_proto_count[group_id]
                                    if count > 0:
                                        mean = (self.intraorth_group_proto_sum[group_id] /
                                                count.clamp_min(1.0))
                                        proto_by_group[group_id] = F.normalize(
                                            mean, dim=0, eps=1e-6).detach()
                                    elif group_id in current_proto:
                                        proto_by_group[group_id] = current_proto[group_id]

                                endpoint_indices = torch.cat((left, right), dim=0)
                                opposite_groups = torch.cat((
                                    object_domains[right], object_domains[left]), dim=0)
                                source_groups = object_domains[endpoint_indices]
                                usable = torch.as_tensor(
                                    [int(group.item()) in proto_by_group
                                     for group in opposite_groups],
                                    device=object_features.device,
                                    dtype=torch.bool)
                                if usable.any():
                                    endpoint_indices = endpoint_indices[usable]
                                    source_groups = source_groups[usable]
                                    opposite_groups = opposite_groups[usable]
                                    targets = torch.stack([
                                        proto_by_group[int(group.item())]
                                        for group in opposite_groups])
                                    endpoint_projection = (
                                        (object_features[endpoint_indices] - targets) *
                                        task_axis.unsqueeze(0) /
                                        self.intraorth_support_margin_scale.detach().clamp_min(1e-3)
                                    ).sum(dim=-1)
                                    group_terms = []
                                    for group_id in source_groups.unique(
                                            sorted=True).tolist():
                                        group_terms.append(endpoint_projection[
                                            source_groups == int(group_id)].square().mean())
                                    if group_terms:
                                        proto_loss = torch.stack(group_terms).mean()
                                        proto_source_group_count = len(group_terms)
                                        proto_endpoint_count = int(usable.sum())
                                        loss_intraorth = loss_intraorth + (
                                            self.dosl_intraorth_proto_weight *
                                            proto_schedule * proto_loss)

                            # Accumulate every selected top-quality object,
                            # including during the IntraOrth-only warm-up, so the
                            # delayed prototype term starts from broad support.
                            with torch.no_grad():
                                for group_id in object_domains.unique(
                                        sorted=True).tolist():
                                    group_id = int(group_id)
                                    mask = object_domains == group_id
                                    self.intraorth_group_proto_sum[group_id].add_(
                                        object_features[mask].detach().sum(0))
                                    self.intraorth_group_proto_count[group_id].add_(
                                        float(mask.sum()))

                            losses['intraorth_proto_loss'] = proto_loss.detach()
                            losses['intraorth_proto_schedule'] = f_common.new_tensor(
                                proto_schedule).detach()
                            losses['intraorth_proto_active_pairs'] = f_common.new_tensor(
                                float(proto_endpoint_count)).detach()
                            losses['intraorth_proto_source_groups'] = f_common.new_tensor(
                                float(proto_source_group_count)).detach()
                            losses['intraorth_proto_memory_groups'] = (
                                (self.intraorth_group_proto_count > 0).sum()
                                .to(dtype=f_common.dtype).detach())
                            losses['intraorth_proto_weighted_raw'] = (
                                proto_loss.detach() * self.dosl_intraorth_proto_weight *
                                proto_schedule)

                        if (self.dosl_intraorth_mode ==
                                'instance_topquality_frozenvisualaxis_endpoint_conflictonly_margin_plus_counterfactual'):
                            # Add the detector-native counterfactual term to
                            # the validated frozen-visual-axis endpoint IntraOrth.
                            # The endpoint graph above remains unchanged; this
                            # second term uses the same one-top-quality-RoI
                            # object set and the GT-matched text residual.  It
                            # is one-sided: only removal-induced vehicle /
                            # background margin drops receive gradients.
                            raw = dosl_text_anchors.get(
                                'domain_residual_raw', domain_residual).to(
                                    object_features.device).detach()
                            matched = F.normalize(raw[object_domains], dim=-1,
                                                  eps=1e-6)
                            projection = (object_features * matched).sum(
                                dim=-1, keepdim=True)
                            counterfactual = F.normalize(
                                object_features - projection * matched,
                                dim=-1, eps=1e-6)
                            generic = F.normalize(
                                dosl_text_anchors['generic'].to(
                                    object_features.device), dim=0, eps=1e-6)
                            background = F.normalize(
                                dosl_text_anchors['background'].to(
                                    object_features.device), dim=0, eps=1e-6)
                            task_axis_cf = F.normalize(
                                generic - background, dim=0, eps=1e-6)
                            factual_margin = (object_features *
                                              task_axis_cf).sum(dim=-1)
                            counterfactual_margin = (
                                counterfactual * task_axis_cf).sum(dim=-1)
                            margin_drop = (factual_margin.detach() -
                                           counterfactual_margin)
                            violation = F.relu(margin_drop)
                            cf_group_terms = []
                            for group_id in object_domains.unique(
                                    sorted=True).tolist():
                                group_mask = object_domains == int(group_id)
                                if group_mask.any():
                                    cf_group_terms.append(
                                        violation[group_mask].mean())
                            cf_loss = (torch.stack(cf_group_terms).mean()
                                       if cf_group_terms else
                                       object_features.sum() * 0.0)
                            # Both terms use the existing IntraOrth coefficient;
                            # no additional combination hyperparameter is
                            # introduced.  This is intentionally additive to
                            # test whether scheme 2 complements IntraOrth-only.
                            loss_intraorth = loss_intraorth + cf_loss
                            losses['intraorth_cf_margin_drop'] = (
                                margin_drop.mean().detach())
                            losses['intraorth_cf_violation_rate'] = (
                                (margin_drop > 0).float().mean().detach())
                            losses['intraorth_cf_projection_abs'] = (
                                projection.abs().mean().detach())
                            losses['intraorth_cf_instance_count'] = f_common.new_tensor(
                                float(object_features.size(0)))
                            losses['intraorth_cf_group_count'] = f_common.new_tensor(
                                float(object_domains.unique().numel()))
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            float(left.numel()), device=f_common.device)
                        if left.numel() > 0:
                            pair_delta = margin[left] - margin[right]
                            losses['intraorth_conflict_pair_grad_cos'] = (
                                (pair_features * pair_detector).sum(dim=-1) /
                                 (pair_features.norm(dim=-1) *
                                  pair_detector.norm(dim=-1)).clamp_min(1e-6)).mean().detach()
                            losses['intraorth_support_margin_delta'] = pair_delta.abs().mean().detach()
                            losses['intraorth_support_margin_rms'] = margin_rms.detach()
                            losses['intraorth_support_similarity'] = (
                                (object_features[left] * object_features[right]).sum(
                                    dim=-1).mean().detach())
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    if self.dosl_intraorth_finepair_subsuper_mean:
                        from .finepair_reduction import superclass_ids
                        pair_majors = superclass_ids(object_domains)
                        cross_pairs = (pair_majors[left] != pair_majors[right]).sum()
                        unknown_pairs = ((pair_majors[left] < 0) | (pair_majors[right] < 0)).sum()
                        assert int(cross_pairs) == 0 and int(unknown_pairs) == 0
                        active_domains = object_domains[torch.cat((left, right))].unique()
                        losses['intraorth_finepair_count'] = f_common.new_tensor(float(left.numel()))
                        losses['intraorth_finepair_cross_super_count'] = cross_pairs.detach().float()
                        losses['intraorth_finepair_unknown_count'] = unknown_pairs.detach().float()
                        losses['intraorth_unknown_pair_count'] = ((object_domains[left] >= 92) | (object_domains[right] >= 92)).sum().detach().float()
                        losses['intraorth_finepair_active_subclasses'] = f_common.new_tensor(float(active_domains.numel()))
                        losses['intraorth_finepair_active_superclasses'] = f_common.new_tensor(
                            float(superclass_ids(active_domains).unique().numel()))
                    class_count = int(present.numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_groupbalanced_tasknull_residualcontrast' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Apply residual-contrast IntraOrth only in the nullspace of
                    # the vehicle/background task axis. This retains the
                    # validated object selection, mutual-nearest mining and
                    # group-balanced reduction while preventing IntraOrth from
                    # directly changing the detector margin.
                    instance_ids = assigned_instances[valid]
                    f_valid = f_common[valid]
                    q_valid = assigned_quality[valid]
                    d_valid = assigned_domains[valid]
                    values, object_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        object_domains.append(d_valid[best])
                    if len(values) > 1:
                        object_features = F.normalize(torch.stack(values), dim=-1,
                                                      eps=1e-6)
                        object_domains = torch.stack(object_domains)
                        present = object_domains.unique(sorted=True)
                    else:
                        object_features = f_common.new_zeros((0, f_common.size(1)))
                        object_domains = torch.empty(0, dtype=torch.long,
                                                      device=f_common.device)
                        present = object_domains
                    if object_features.size(0) > 1 and present.numel() > 1:
                        similarity = object_features @ object_features.t()
                        cross_group = object_domains[:, None] != object_domains[None, :]
                        similarity = similarity.masked_fill(~cross_group,
                                                            -float('inf'))
                        nearest = similarity.argmax(dim=1)
                        object_index = torch.arange(object_features.size(0),
                                                    device=object_features.device)
                        mutual = ((nearest[nearest] == object_index) &
                                   (nearest != object_index))
                        left = object_index[mutual & (object_index < nearest)]
                        right = nearest[left]
                    else:
                        left = right = torch.empty(0, dtype=torch.long,
                                                    device=f_common.device)
                    if left.numel() > 0:
                        generic = F.normalize(dosl_text_anchors['generic'].to(
                            object_features.device), dim=0, eps=1e-6)
                        background = F.normalize(dosl_text_anchors['background'].to(
                            object_features.device), dim=0, eps=1e-6)
                        task_axis = F.normalize(generic - background, dim=0,
                                                 eps=1e-6)
                        visual_null = object_features - (
                            object_features * task_axis.unsqueeze(0)).sum(
                                dim=-1, keepdim=True) * task_axis.unsqueeze(0)
                        visual_delta = visual_null[left] - visual_null[right]
                        raw = dosl_text_anchors.get(
                            'domain_residual_raw', domain_residual).to(
                                object_features.device)
                        text_delta = (raw[object_domains[left]] -
                                      raw[object_domains[right]])
                        text_null = text_delta - (
                            text_delta * task_axis.unsqueeze(0)).sum(
                                dim=-1, keepdim=True) * task_axis.unsqueeze(0)
                        text_norm = text_null.norm(dim=-1).clamp_min(1e-6)
                        text_direction = text_null / text_norm.unsqueeze(-1)
                        raw_scale = raw.norm(dim=-1).mean().detach().clamp_min(1e-6)
                        projection = (visual_delta * text_direction).sum(dim=-1)
                        projection = projection * (text_norm / raw_scale).detach()
                        pair_loss = projection.square()
                        group_values = {}
                        for pair_id in range(int(left.numel())):
                            for endpoint in (left[pair_id], right[pair_id]):
                                group = int(object_domains[endpoint])
                                group_values.setdefault(group, []).append(
                                    pair_loss[pair_id])
                        loss_intraorth = torch.stack([
                            torch.stack(vals).mean()
                            for vals in group_values.values()]).mean()
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            float(left.numel()), device=f_common.device)
                        losses['intraorth_tasknull_projection_abs'] = projection.abs().mean().detach()
                        losses['intraorth_tasknull_projection_rms'] = projection.square().mean().sqrt().detach()
                        losses['intraorth_tasknull_text_norm'] = text_norm.mean().detach()
                        losses['intraorth_support_similarity'] = (
                            (object_features[left] * object_features[right]).sum(
                                dim=-1).mean().detach())
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    class_count = int(present.numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_groupbalanced_softgraph_margin' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Soft graph margin IntraOrth.  Replace the brittle discrete
                    # mutual-nearest edge set with a fully differentiable
                    # (in the target construction) cross-group neighbourhood.
                    # Each clean object receives one target equal to the
                    # similarity-weighted margin of objects from other groups;
                    # group means are still reduced with equal votes.
                    instance_ids = assigned_instances[valid]
                    f_valid = (f_intraorth_common[valid]
                               if self.dosl_feature_pcgrad else f_common[valid])
                    q_valid = assigned_quality[valid]
                    d_valid = assigned_domains[valid]
                    values, object_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        object_domains.append(d_valid[best])
                    object_features = F.normalize(torch.stack(values), dim=-1,
                                                  eps=1e-6)
                    object_domains = torch.stack(object_domains)
                    present = object_domains.unique(sorted=True)
                    if object_features.size(0) > 1 and present.numel() > 1:
                        generic = F.normalize(dosl_text_anchors['generic'].to(
                            object_features.device), dim=0, eps=1e-6)
                        background = F.normalize(dosl_text_anchors['background'].to(
                            object_features.device), dim=0, eps=1e-6)
                        margin = (object_features * (generic - background)).sum(dim=-1)
                        margin_rms = (margin - margin.mean()).square().mean().sqrt()
                        if not bool(self.intraorth_support_margin_scale_ready.item()):
                            with torch.no_grad():
                                self.intraorth_support_margin_scale.copy_(
                                    margin_rms.detach().clamp_min(1e-3))
                                self.intraorth_support_margin_scale_ready.fill_(True)
                        cross_group = object_domains[:, None] != object_domains[None, :]
                        weights = object_features @ object_features.t()
                        # Cosine similarities are nonnegative for the learned
                        # vehicle embedding neighbourhood; clipping avoids a
                        # dissimilar object becoming an anti-teacher.
                        weights = weights.clamp_min(0.0).square() * cross_group
                        row_mass = weights.sum(dim=1)
                        active = row_mass > 1e-6
                        if active.any():
                            target = (weights @ margin.detach()) / row_mass.clamp_min(1e-6)
                            normalized = (margin - target) / self.intraorth_support_margin_scale.detach().clamp_min(1e-3)
                            object_loss = normalized.square()
                            group_values = {}
                            for i in torch.nonzero(active, as_tuple=False).squeeze(-1).tolist():
                                group_values.setdefault(int(object_domains[i]), []).append(
                                    object_loss[i])
                            loss_intraorth = torch.stack([
                                torch.stack(vals).mean()
                                for vals in group_values.values()]).mean()
                            losses['intraorth_softgraph_active_fraction'] = active.float().mean().detach()
                            losses['intraorth_softgraph_weight_mean'] = weights[active].sum(dim=1).div(
                                row_mass[active].clamp_min(1e-6)).mean().detach()
                            losses['intraorth_support_pair_count'] = active.float().sum().detach()
                            losses['intraorth_support_margin_delta'] = normalized.abs().mean().detach()
                            losses['intraorth_support_margin_rms'] = margin_rms.detach()
                            losses['intraorth_support_similarity'] = (
                                (weights[active] * (object_features @ object_features.t())[active]).sum() /
                                weights[active].sum().clamp_min(1e-6)).detach()
                        else:
                            loss_intraorth = object_features.sum() * 0.0
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                0.0, device=f_common.device)
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    class_count = int(present.numel())
                elif self.dosl_intraorth_mode in (
                        'instance_topquality_groupbalanced_margin',
                        'instance_topquality_groupbalanced_robust_margin',
                        'instance_topquality_groupbalanced_crossimage_margin',
                        'instance_topquality_groupbalanced_floor_margin') and \
                      assigned_instances is not None and assigned_quality is not None:
                    # Detection-safe, class-balanced IntraOrth.  One highest-IoU
                    # RoI is selected per GT object, so proposal multiplicity
                    # cannot define the target.  Mutual nearest neighbours
                    # from different fine groups provide empirical evidence
                    # that two objects share vehicle appearance.  IntraOrth then
                    # equalises only their vehicle-vs-background cosine
                    # margin; the full visual embedding and all shape/scale
                    # residuals remain unconstrained.
                    instance_ids = assigned_instances[valid]
                    f_valid = (f_intraorth_common[valid]
                               if self.dosl_feature_pcgrad else f_common[valid])
                    q_valid = assigned_quality[valid]
                    d_valid = assigned_domains[valid]
                    values, object_domains, object_images = [], [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        object_domains.append(d_valid[best])
                        if assigned_image_ids is not None:
                            object_images.append(assigned_image_ids[valid][best])
                    object_features = F.normalize(torch.stack(values), dim=-1,
                                                  eps=1e-6)
                    object_domains = torch.stack(object_domains)
                    object_images = (torch.stack(object_images)
                                     if object_images else None)
                    if object_features.size(0) > 1 and object_domains.unique().numel() > 1:
                        similarity = object_features @ object_features.t()
                        cross_group = object_domains[:, None] != object_domains[None, :]
                        if (self.dosl_intraorth_mode ==
                                'instance_topquality_groupbalanced_crossimage_margin' and
                                object_images is not None):
                            cross_group = cross_group & (
                                object_images[:, None] != object_images[None, :])
                        similarity = similarity.masked_fill(~cross_group,
                                                            -float('inf'))
                        nearest = similarity.argmax(dim=1)
                        object_index = torch.arange(object_features.size(0),
                                                    device=object_features.device)
                        has_target = cross_group.any(dim=1)
                        mutual = (has_target & has_target[nearest] &
                                  (nearest[nearest] == object_index) &
                                   (nearest != object_index))
                        left = object_index[mutual & (object_index < nearest)]
                        right = nearest[left]
                        task_text = torch.stack((
                            F.normalize(dosl_text_anchors['generic'].to(
                                object_features.device), dim=0, eps=1e-6),
                            F.normalize(dosl_text_anchors['background'].to(
                                object_features.device), dim=0, eps=1e-6)))
                        margin = ((object_features @ task_text[0]) -
                                  (object_features @ task_text[1]))
                        if left.numel() > 0:
                            margin_rms = (margin - margin.mean()).square().mean().sqrt()
                            if not bool(self.intraorth_support_margin_scale_ready.item()):
                                # The first valid batch defines the natural
                                # scale.  It is detached state, not a tuned
                                # margin or coefficient, and remains fixed so
                                # the configured lambda has a stable meaning.
                                with torch.no_grad():
                                    self.intraorth_support_margin_scale.copy_(
                                        margin_rms.detach().clamp_min(1e-3))
                                    self.intraorth_support_margin_scale_ready.fill_(True)
                            normalized_delta = ((margin[left] - margin[right]) /
                                                self.intraorth_support_margin_scale.detach().clamp_min(1e-3))
                            if (self.dosl_intraorth_mode ==
                                    'instance_topquality_groupbalanced_floor_margin'):
                                # One-sided floor: retain the high-margin
                                # endpoint as a detached teacher and lift only
                                # a weaker endpoint toward the detached batch
                                # centre (never pull a reliable vehicle down).
                                low = torch.minimum(margin[left], margin[right])
                                high = torch.maximum(margin[left], margin[right]).detach()
                                floor = margin.mean().detach()
                                target = torch.minimum(high, floor)
                                deficit = F.relu(target - low)
                                pair_loss = (deficit /
                                             self.intraorth_support_margin_scale.detach().clamp_min(1e-3)).square()
                                losses['intraorth_floor_active_fraction'] = (
                                    (deficit > 0).float().mean().detach())
                            elif (self.dosl_intraorth_mode ==
                                    'instance_topquality_groupbalanced_robust_margin'):
                                # Bounded robust penalty: retain the local
                                # quadratic signal near agreement, while
                                # preventing a few atypical pairs from
                                # dominating the vehicle detector gradient.
                                pair_loss = normalized_delta.square() / (
                                    1.0 + normalized_delta.square())
                                losses['intraorth_robust_pair_penalty'] = pair_loss.mean().detach()
                            else:
                                pair_loss = normalized_delta.square()
                            # A group-balanced reduction: each active group
                            # receives one vote regardless of object count or
                            # number of mutual pairs.
                            group_values = {}
                            for pair_id in range(int(left.numel())):
                                if (self.dosl_intraorth_mode ==
                                        'instance_topquality_groupbalanced_floor_margin'):
                                    endpoint = (left[pair_id] if margin[left[pair_id]] <=
                                                margin[right[pair_id]] else right[pair_id])
                                    endpoints = (endpoint,)
                                else:
                                    endpoints = (left[pair_id], right[pair_id])
                                for endpoint in endpoints:
                                    group = int(object_domains[endpoint])
                                    group_values.setdefault(group, []).append(
                                        pair_loss[pair_id])
                            if len(group_values) > 1:
                                loss_intraorth = torch.stack([
                                    torch.stack(values).mean()
                                    for values in group_values.values()]).mean()
                            else:
                                loss_intraorth = pair_loss.mean()
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                float(left.numel()), device=f_common.device)
                            losses['intraorth_support_margin_delta'] = (
                                (margin[left] - margin[right]).abs().mean().detach())
                            losses['intraorth_support_margin_rms'] = margin_rms.detach()
                            losses['intraorth_support_similarity'] = (
                                (object_features[left] * object_features[right]).sum(
                                    dim=-1).mean().detach())
                        else:
                            loss_intraorth = object_features.sum() * 0.0
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                0.0, device=f_common.device)
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    class_count = int(object_domains.unique().numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_groupbalanced_margin_variance' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Group-mean margin IntraOrth.  Pair mining is unnecessary and
                    # brittle when a batch contains only a few groups: every
                    # GT object first contributes one quality-weighted centre,
                    # then each present group contributes exactly one margin
                    # vote.  Equalising group means retains within-group
                    # appearance variation and only removes a systematic
                    # class-dependent shift in the vehicle/background score.
                    instance_ids = assigned_instances[valid]
                    f_valid = f_common[valid]
                    q_valid = assigned_quality[valid].clamp_min(1e-3)
                    d_valid = assigned_domains[valid]
                    values, object_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        # The best-IoU proposal is used as the semantic centre;
                        # this exactly matches the established top-quality
                        # selection and changes only the reduction geometry.
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        object_domains.append(d_valid[best])
                    if values:
                        object_features = F.normalize(torch.stack(values), dim=-1,
                                                      eps=1e-6)
                        object_domains = torch.stack(object_domains)
                        task_text = torch.stack((
                            F.normalize(dosl_text_anchors['generic'].to(
                                object_features.device), dim=0, eps=1e-6),
                            F.normalize(dosl_text_anchors['background'].to(
                                object_features.device), dim=0, eps=1e-6)))
                        margin = ((object_features @ task_text[0]) -
                                  (object_features @ task_text[1]))
                        present = object_domains.unique(sorted=True)
                        if present.numel() > 1:
                            group_means = torch.stack([
                                margin[object_domains == int(group_id)].mean()
                                for group_id in present.tolist()])
                            margin_rms = (margin - margin.mean()).square().mean().sqrt()
                            if not bool(self.intraorth_support_margin_scale_ready.item()):
                                with torch.no_grad():
                                    self.intraorth_support_margin_scale.copy_(
                                        margin_rms.detach().clamp_min(1e-3))
                                    self.intraorth_support_margin_scale_ready.fill_(True)
                            # Stop-gradient on the centre keeps the common
                            # vehicle margin intact; only between-group shifts
                            # receive IntraOrth gradient.
                            shared = group_means.mean().detach()
                            loss_intraorth = ((group_means - shared) /
                                        self.intraorth_support_margin_scale.detach().clamp_min(1e-3)).square().mean()
                            losses['intraorth_group_margin_group_count'] = torch.tensor(
                                float(present.numel()), device=f_common.device)
                            losses['intraorth_group_margin_object_count'] = torch.tensor(
                                float(object_features.size(0)), device=f_common.device)
                            losses['intraorth_group_margin_spread'] = (
                                (group_means - shared).abs().mean().detach())
                            losses['intraorth_group_margin_rms'] = margin_rms.detach()
                            losses['intraorth_group_margin_abs'] = group_means.abs().mean().detach()
                            class_count = int(present.numel())
                        else:
                            loss_intraorth = object_features.sum() * 0.0
                            class_count = int(present.numel())
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        class_count = 0
                elif (self.dosl_intraorth_mode ==
                      'instance_group_centroid_leaveout' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Object-level group-balanced residual decorrelation.
                    # Image-group sampling does not make proposal-level
                    # observations comparable: one object can contribute many
                    # partial RoIs and a batch may contain no useful
                    # cross-group pair.  First reduce all positive proposals
                    # belonging to one GT to a single quality-weighted object
                    # centre.  Then give every present group exactly one vote.
                    #
                    # For group g, ``r_-g`` is the mean text residual of all
                    # *other* groups.  Penalising the between-group change of
                    # the visual projection onto r_-g (rather than forcing the
                    # projection itself to zero) preserves residual content
                    # shared by vehicles and only removes group-dependent
                    # leakage.  Thus the loss is a true label-conditioned
                    # IntraOrth signal, but it does not erase the GT group's own
                    # shape/detail direction.
                    instance_ids = assigned_instances[valid]
                    f_valid = f_common[valid]
                    q_valid = assigned_quality[valid].clamp_min(1e-3)
                    d_valid = assigned_domains[valid]
                    object_values, object_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        weights = q_valid[mask].pow(2)
                        pooled = (f_valid[mask] * weights.unsqueeze(-1)).sum(0) / \
                            weights.sum().clamp_min(1e-6)
                        object_values.append(F.normalize(pooled, dim=0, eps=1e-6))
                        # All proposals assigned to one GT have the same
                        # grouped fine label; use the first one explicitly.
                        object_domains.append(d_valid[mask][0])
                    if len(object_values) > 0:
                        f_obj = torch.stack(object_values)
                        y_obj = torch.stack(object_domains)
                        present = y_obj.unique(sorted=True)
                    else:
                        f_obj = f_common.new_zeros((0, f_common.size(1)))
                        y_obj = torch.empty(0, dtype=torch.long,
                                            device=f_common.device)
                        present = y_obj
                    if present.numel() > 1:
                        raw = dosl_text_anchors.get(
                            'domain_residual_raw', domain_residual).to(
                                f_common.device)
                        # Use the exact subtract-vehicle construction, while
                        # retaining each residual's natural semantic magnitude.
                        raw = raw - (raw * f_s.unsqueeze(0)).sum(
                            dim=-1, keepdim=True) * f_s.unsqueeze(0)
                        raw_rms = raw.pow(2).sum(dim=-1).mean().sqrt().detach()
                        raw = raw / raw_rms.clamp_min(1e-6)
                        f_perp = f_obj - (f_obj * f_s.unsqueeze(0)).sum(
                            dim=-1, keepdim=True) * f_s.unsqueeze(0)
                        # Do not renormalize f_perp: its energy measures how
                        # much non-vehicle detail remains after CON.
                        projections = []
                        active_groups = []
                        for group_id in present.tolist():
                            group_mask = y_obj == int(group_id)
                            own = f_perp[group_mask].mean(dim=0)
                            other_mask = present != int(group_id)
                            leaveout = raw[present[other_mask]].mean(dim=0)
                            leaveout = F.normalize(leaveout, dim=0, eps=1e-6)
                            projections.append((own * leaveout).sum())
                            active_groups.append(int(group_id))
                        projections = torch.stack(projections)
                        # A detached mean retains a residual component shared
                        # by all vehicle groups; only group-dependent offsets
                        # receive gradient.  Equal group weighting prevents a
                        # frequent class or many proposals from dominating.
                        shared_projection = projections.mean().detach()
                        loss_intraorth = (projections - shared_projection).pow(2).mean()
                        losses['intraorth_group_object_count'] = torch.tensor(
                            float(f_obj.size(0)), device=f_common.device)
                        losses['intraorth_group_count'] = torch.tensor(
                            float(len(active_groups)), device=f_common.device)
                        losses['intraorth_group_projection_spread'] = (
                            (projections - shared_projection).abs().mean().detach())
                        losses['intraorth_group_projection_abs'] = (
                            projections.abs().mean().detach())
                        losses['intraorth_group_residual_rms'] = raw_rms
                        class_count = int(present.numel())
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        losses['intraorth_group_object_count'] = torch.tensor(
                            float(f_obj.size(0)), device=f_common.device)
                        losses['intraorth_group_count'] = torch.tensor(
                            float(present.numel()), device=f_common.device)
                        class_count = int(present.numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_groupbalanced_partial_margin' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Partialled-out margin IntraOrth.  A raw margin-equality loss
                    # can suppress legitimate fine-class appearance because
                    # it treats every cross-group score difference as bias.
                    # Here the text-residual contrast is first used as a
                    # nuisance regressor.  Only the residual of
                    #
                    #   delta_margin ~ beta * delta_text_residual
                    #
                    # is equalised.  Thus a score difference explainable by
                    # the known fine-class semantic direction is retained,
                    # while unexplained group-dependent detector bias is
                    # removed.  beta is the detached least-squares estimate
                    # from the current mutual pair set, so no extra tuning
                    # coefficient or scale hyperparameter is introduced.
                    instance_ids = assigned_instances[valid]
                    f_valid = f_common[valid]
                    q_valid = assigned_quality[valid]
                    d_valid = assigned_domains[valid]
                    values, object_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        object_domains.append(d_valid[best])
                    object_features = F.normalize(torch.stack(values), dim=-1,
                                                  eps=1e-6)
                    object_domains = torch.stack(object_domains)
                    present = object_domains.unique(sorted=True)
                    if object_features.size(0) > 1 and present.numel() > 1:
                        similarity = object_features @ object_features.t()
                        cross_group = object_domains[:, None] != object_domains[None, :]
                        similarity = similarity.masked_fill(~cross_group,
                                                            -float('inf'))
                        nearest = similarity.argmax(dim=1)
                        object_index = torch.arange(object_features.size(0),
                                                    device=object_features.device)
                        mutual = ((nearest[nearest] == object_index) &
                                  (nearest != object_index))
                        left = object_index[mutual & (object_index < nearest)]
                        right = nearest[left]
                        if left.numel() > 0:
                            generic = F.normalize(
                                dosl_text_anchors['generic'].to(
                                    object_features.device), dim=0, eps=1e-6)
                            background = F.normalize(
                                dosl_text_anchors['background'].to(
                                    object_features.device), dim=0, eps=1e-6)
                            task_axis = generic - background
                            margin = (object_features * task_axis).sum(dim=-1)
                            delta_margin = margin[left] - margin[right]
                            raw = dosl_text_anchors.get(
                                'domain_residual_raw', domain_residual).to(
                                    object_features.device)
                            residual_delta = (raw[object_domains[left]] -
                                              raw[object_domains[right]])
                            residual_delta = F.normalize(residual_delta, dim=-1,
                                                         eps=1e-6)
                            visual_delta = object_features[left] - object_features[right]
                            delta_text = (visual_delta * residual_delta).sum(dim=-1)
                            # Regress the detector margin difference on the
                            # textual residual contrast.  Detaching beta makes
                            # the target a statistic, not a shortcut that can
                            # be manipulated by the visual representation.
                            beta = (delta_margin * delta_text).sum() / (
                                delta_text.square().sum().clamp_min(1e-6))
                            beta = beta.detach()
                            unexplained = delta_margin - beta * delta_text
                            margin_rms = (margin - margin.mean()).square().mean().sqrt()
                            if not bool(self.intraorth_support_margin_scale_ready.item()):
                                with torch.no_grad():
                                    self.intraorth_support_margin_scale.copy_(
                                        margin_rms.detach().clamp_min(1e-3))
                                    self.intraorth_support_margin_scale_ready.fill_(True)
                            pair_loss = (unexplained /
                                         self.intraorth_support_margin_scale.detach().clamp_min(1e-3)).square()
                            group_values = {}
                            for pair_id in range(int(left.numel())):
                                for endpoint in (left[pair_id], right[pair_id]):
                                    group = int(object_domains[endpoint])
                                    group_values.setdefault(group, []).append(
                                        pair_loss[pair_id])
                            if len(group_values) > 1:
                                loss_intraorth = torch.stack([
                                    torch.stack(vals).mean()
                                    for vals in group_values.values()]).mean()
                            else:
                                loss_intraorth = pair_loss.mean()
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                float(left.numel()), device=f_common.device)
                            losses['intraorth_partial_margin_abs'] = (
                                unexplained.abs().mean().detach())
                            losses['intraorth_partial_margin_beta'] = beta
                            losses['intraorth_partial_margin_rms'] = margin_rms.detach()
                            losses['intraorth_support_similarity'] = (
                                (object_features[left] * object_features[right]).sum(
                                    dim=-1).mean().detach())
                        else:
                            loss_intraorth = object_features.sum() * 0.0
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                0.0, device=f_common.device)
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    class_count = int(present.numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_groupbalanced_uncertainty_margin' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Uncertainty-weighted margin IntraOrth.  Keep the validated
                    # mutual-nearest margin target, but weight a pair by its
                    # detached uncertainty under the frozen known-subtype
                    # text anchors.  Ambiguous, weakly supported objects are
                    # the closest training proxy for an unseen vehicle and
                    # receive more commonality calibration; high-confidence
                    # known objects preserve their learned margin.  Weights
                    # are normalized to unit mean and group reduction remains
                    # class-balanced, so no coefficient or threshold changes.
                    instance_ids = assigned_instances[valid]
                    f_valid = f_common[valid]
                    q_valid = assigned_quality[valid]
                    d_valid = assigned_domains[valid]
                    values, object_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        object_domains.append(d_valid[best])
                    object_features = F.normalize(torch.stack(values), dim=-1,
                                                  eps=1e-6)
                    object_domains = torch.stack(object_domains)
                    present = object_domains.unique(sorted=True)
                    if object_features.size(0) > 1 and present.numel() > 1:
                        similarity = object_features @ object_features.t()
                        cross_group = object_domains[:, None] != object_domains[None, :]
                        similarity = similarity.masked_fill(~cross_group,
                                                            -float('inf'))
                        nearest = similarity.argmax(dim=1)
                        object_index = torch.arange(object_features.size(0),
                                                    device=object_features.device)
                        mutual = ((nearest[nearest] == object_index) &
                                  (nearest != object_index))
                        left = object_index[mutual & (object_index < nearest)]
                        right = nearest[left]
                        if left.numel() > 0:
                            task_text = torch.stack((
                                F.normalize(dosl_text_anchors['generic'].to(
                                    object_features.device), dim=0, eps=1e-6),
                                F.normalize(dosl_text_anchors['background'].to(
                                    object_features.device), dim=0, eps=1e-6)))
                            margin = ((object_features @ task_text[0]) -
                                      (object_features @ task_text[1]))
                            margin_rms = (margin - margin.mean()).square().mean().sqrt()
                            if not bool(self.intraorth_support_margin_scale_ready.item()):
                                with torch.no_grad():
                                    self.intraorth_support_margin_scale.copy_(
                                        margin_rms.detach().clamp_min(1e-3))
                                    self.intraorth_support_margin_scale_ready.fill_(True)
                            pair_loss = ((margin[left] - margin[right]) /
                                         self.intraorth_support_margin_scale.detach().clamp_min(1e-3)).square()
                            domain_text = F.normalize(
                                dosl_text_anchors['domain'].to(
                                    object_features.device), dim=-1, eps=1e-6)
                            subtype_prob = F.softmax(
                                object_features @ domain_text.t() /
                                max(self.ood_temperature, 1e-6), dim=-1)
                            uncertainty = 1.0 - subtype_prob.max(dim=-1).values
                            pair_uncertainty = 0.5 * (uncertainty[left] +
                                                      uncertainty[right])
                            pair_uncertainty = pair_uncertainty / pair_uncertainty.mean().clamp_min(1e-6)
                            weighted_loss = pair_uncertainty.detach() * pair_loss
                            group_values = {}
                            for pair_id in range(int(left.numel())):
                                for endpoint in (left[pair_id], right[pair_id]):
                                    group = int(object_domains[endpoint])
                                    group_values.setdefault(group, []).append(
                                        weighted_loss[pair_id])
                            if len(group_values) > 1:
                                loss_intraorth = torch.stack([
                                    torch.stack(vals).mean()
                                    for vals in group_values.values()]).mean()
                            else:
                                loss_intraorth = weighted_loss.mean()
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                float(left.numel()), device=f_common.device)
                            losses['intraorth_uncertainty_pair_mean'] = pair_uncertainty.mean().detach()
                            losses['intraorth_uncertainty_object_mean'] = uncertainty.mean().detach()
                            losses['intraorth_support_margin_delta'] = (
                                (margin[left] - margin[right]).abs().mean().detach())
                            losses['intraorth_support_margin_rms'] = margin_rms.detach()
                            losses['intraorth_support_similarity'] = (
                                (object_features[left] * object_features[right]).sum(
                                    dim=-1).mean().detach())
                        else:
                            loss_intraorth = object_features.sum() * 0.0
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                0.0, device=f_common.device)
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    class_count = int(present.numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_groupbalanced_onesided_margin' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # One-sided functional IntraOrth.  Equalising both endpoints
                    # can lower an already reliable known vehicle.  Preserve
                    # the stronger member of each mutual pair and lift only
                    # the weaker vehicle/background margin to that detached
                    # reference.  Group balancing and all pair mining remain
                    # identical to the validated mutual-nearest estimator.
                    instance_ids = assigned_instances[valid]
                    f_valid = f_common[valid]
                    q_valid = assigned_quality[valid]
                    d_valid = assigned_domains[valid]
                    values, object_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        object_domains.append(d_valid[best])
                    object_features = F.normalize(torch.stack(values), dim=-1,
                                                  eps=1e-6)
                    object_domains = torch.stack(object_domains)
                    present = object_domains.unique(sorted=True)
                    if object_features.size(0) > 1 and present.numel() > 1:
                        similarity = object_features @ object_features.t()
                        cross_group = object_domains[:, None] != object_domains[None, :]
                        similarity = similarity.masked_fill(~cross_group,
                                                            -float('inf'))
                        nearest = similarity.argmax(dim=1)
                        object_index = torch.arange(object_features.size(0),
                                                    device=object_features.device)
                        mutual = ((nearest[nearest] == object_index) &
                                  (nearest != object_index))
                        left = object_index[mutual & (object_index < nearest)]
                        right = nearest[left]
                        if left.numel() > 0:
                            task_text = torch.stack((
                                F.normalize(dosl_text_anchors['generic'].to(
                                    object_features.device), dim=0, eps=1e-6),
                                F.normalize(dosl_text_anchors['background'].to(
                                    object_features.device), dim=0, eps=1e-6)))
                            margin = ((object_features @ task_text[0]) -
                                      (object_features @ task_text[1]))
                            low = torch.minimum(margin[left], margin[right])
                            high = torch.maximum(margin[left], margin[right]).detach()
                            margin_rms = (margin - margin.mean()).square().mean().sqrt()
                            if not bool(self.intraorth_support_margin_scale_ready.item()):
                                with torch.no_grad():
                                    self.intraorth_support_margin_scale.copy_(
                                        margin_rms.detach().clamp_min(1e-3))
                                    self.intraorth_support_margin_scale_ready.fill_(True)
                            pair_loss = ((F.relu(high - low) /
                                          self.intraorth_support_margin_scale.detach().clamp_min(1e-3)).square())
                            group_values = {}
                            for pair_id in range(int(left.numel())):
                                # Attribute the update to the endpoint that
                                # is actually weak; the stronger endpoint is
                                # a detached teacher and receives no loss.
                                endpoint = (left[pair_id] if margin[left[pair_id]] <
                                            margin[right[pair_id]] else right[pair_id])
                                group = int(object_domains[endpoint])
                                group_values.setdefault(group, []).append(pair_loss[pair_id])
                            if group_values:
                                loss_intraorth = torch.stack([
                                    torch.stack(vals).mean()
                                    for vals in group_values.values()]).mean()
                            else:
                                loss_intraorth = pair_loss.mean()
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                float(left.numel()), device=f_common.device)
                            losses['intraorth_onesided_gap_abs'] = (high - low).mean().detach()
                            losses['intraorth_support_margin_delta'] = (
                                (margin[left] - margin[right]).abs().mean().detach())
                            losses['intraorth_support_margin_rms'] = margin_rms.detach()
                            losses['intraorth_support_similarity'] = (
                                (object_features[left] * object_features[right]).sum(
                                    dim=-1).mean().detach())
                        else:
                            loss_intraorth = object_features.sum() * 0.0
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                0.0, device=f_common.device)
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    class_count = int(present.numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_groupbalanced_hybridminer_margin' and
                      assigned_instances is not None and
                      assigned_quality is not None and
                      pos_shared_embedding is not None):
                    # Hybrid miner.  Pure semantic mining collapses toward
                    # nearly identical 512-D embeddings after IntraOrth updates;
                    # pure shared-RoI mining admits visually unrelated
                    # objects.  Average the two cosine geometries for the
                    # neighbour decision.  The loss itself remains exactly
                    # the validated semantic vehicle/background margin IntraOrth.
                    instance_ids = assigned_instances[valid]
                    f_valid = f_common[valid]
                    mining_valid = F.normalize(pos_shared_embedding[valid],
                                               dim=-1, eps=1e-6)
                    q_valid = assigned_quality[valid]
                    d_valid = assigned_domains[valid]
                    values, miner_values, object_domains = [], [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        miner_values.append(mining_valid[best])
                        object_domains.append(d_valid[best])
                    object_features = F.normalize(torch.stack(values), dim=-1,
                                                  eps=1e-6)
                    mining_features = F.normalize(torch.stack(miner_values),
                                                   dim=-1, eps=1e-6)
                    object_domains = torch.stack(object_domains)
                    present = object_domains.unique(sorted=True)
                    if object_features.size(0) > 1 and present.numel() > 1:
                        semantic_similarity = object_features @ object_features.t()
                        shared_similarity = mining_features @ mining_features.t()
                        similarity = 0.5 * (semantic_similarity + shared_similarity)
                        cross_group = object_domains[:, None] != object_domains[None, :]
                        similarity = similarity.masked_fill(~cross_group,
                                                            -float('inf'))
                        nearest = similarity.argmax(dim=1)
                        object_index = torch.arange(object_features.size(0),
                                                    device=object_features.device)
                        mutual = ((nearest[nearest] == object_index) &
                                  (nearest != object_index))
                        left = object_index[mutual & (object_index < nearest)]
                        right = nearest[left]
                        if left.numel() > 0:
                            task_text = torch.stack((
                                F.normalize(dosl_text_anchors['generic'].to(
                                    object_features.device), dim=0, eps=1e-6),
                                F.normalize(dosl_text_anchors['background'].to(
                                    object_features.device), dim=0, eps=1e-6)))
                            margin = ((object_features @ task_text[0]) -
                                      (object_features @ task_text[1]))
                            margin_rms = (margin - margin.mean()).square().mean().sqrt()
                            if not bool(self.intraorth_support_margin_scale_ready.item()):
                                with torch.no_grad():
                                    self.intraorth_support_margin_scale.copy_(
                                        margin_rms.detach().clamp_min(1e-3))
                                    self.intraorth_support_margin_scale_ready.fill_(True)
                            pair_loss = ((margin[left] - margin[right]) /
                                         self.intraorth_support_margin_scale.detach().clamp_min(1e-3)).square()
                            group_values = {}
                            for pair_id in range(int(left.numel())):
                                for endpoint in (left[pair_id], right[pair_id]):
                                    group = int(object_domains[endpoint])
                                    group_values.setdefault(group, []).append(
                                        pair_loss[pair_id])
                            if len(group_values) > 1:
                                loss_intraorth = torch.stack([
                                    torch.stack(vals).mean()
                                    for vals in group_values.values()]).mean()
                            else:
                                loss_intraorth = pair_loss.mean()
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                float(left.numel()), device=f_common.device)
                            losses['intraorth_support_margin_delta'] = (
                                (margin[left] - margin[right]).abs().mean().detach())
                            losses['intraorth_support_margin_rms'] = margin_rms.detach()
                            losses['intraorth_support_similarity'] = (
                                (object_features[left] * object_features[right]).sum(
                                    dim=-1).mean().detach())
                            losses['intraorth_hybrid_miner_similarity'] = (
                                similarity[left, right].mean().detach())
                        else:
                            loss_intraorth = object_features.sum() * 0.0
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                0.0, device=f_common.device)
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    class_count = int(present.numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_groupbalanced_sharedminer_margin' and
                      assigned_instances is not None and
                      assigned_quality is not None and
                      pos_shared_embedding is not None):
                    # Keep the validated vehicle-margin estimator intact,
                    # but mine cross-group neighbours in the pre-classifier
                    # shared RoI space.  The old miner used the very 512-D
                    # semantic embedding updated by IntraOrth, so it increasingly
                    # selected pairs that IntraOrth had already collapsed.  Shared
                    # 1024-D features retain visual shape/texture geometry
                    # while the actual loss still acts on the original
                    # detector embedding; this changes only which examples
                    # provide cross-group commonality evidence.
                    instance_ids = assigned_instances[valid]
                    f_valid = f_common[valid]
                    mining_valid = F.normalize(pos_shared_embedding[valid],
                                               dim=-1, eps=1e-6)
                    q_valid = assigned_quality[valid]
                    d_valid = assigned_domains[valid]
                    values, miner_values, object_domains = [], [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        miner_values.append(mining_valid[best])
                        object_domains.append(d_valid[best])
                    object_features = F.normalize(torch.stack(values), dim=-1,
                                                  eps=1e-6)
                    mining_features = F.normalize(torch.stack(miner_values),
                                                   dim=-1, eps=1e-6)
                    object_domains = torch.stack(object_domains)
                    present = object_domains.unique(sorted=True)
                    if object_features.size(0) > 1 and present.numel() > 1:
                        similarity = mining_features @ mining_features.t()
                        cross_group = object_domains[:, None] != object_domains[None, :]
                        similarity = similarity.masked_fill(~cross_group,
                                                            -float('inf'))
                        nearest = similarity.argmax(dim=1)
                        object_index = torch.arange(object_features.size(0),
                                                    device=object_features.device)
                        mutual = ((nearest[nearest] == object_index) &
                                  (nearest != object_index))
                        left = object_index[mutual & (object_index < nearest)]
                        right = nearest[left]
                        if left.numel() > 0:
                            task_text = torch.stack((
                                F.normalize(dosl_text_anchors['generic'].to(
                                    object_features.device), dim=0, eps=1e-6),
                                F.normalize(dosl_text_anchors['background'].to(
                                    object_features.device), dim=0, eps=1e-6)))
                            margin = ((object_features @ task_text[0]) -
                                      (object_features @ task_text[1]))
                            margin_rms = (margin - margin.mean()).square().mean().sqrt()
                            if not bool(self.intraorth_support_margin_scale_ready.item()):
                                with torch.no_grad():
                                    self.intraorth_support_margin_scale.copy_(
                                        margin_rms.detach().clamp_min(1e-3))
                                    self.intraorth_support_margin_scale_ready.fill_(True)
                            pair_loss = ((margin[left] - margin[right]) /
                                         self.intraorth_support_margin_scale.detach().clamp_min(1e-3)).square()
                            group_values = {}
                            for pair_id in range(int(left.numel())):
                                for endpoint in (left[pair_id], right[pair_id]):
                                    group = int(object_domains[endpoint])
                                    group_values.setdefault(group, []).append(
                                        pair_loss[pair_id])
                            if len(group_values) > 1:
                                loss_intraorth = torch.stack([
                                    torch.stack(vals).mean()
                                    for vals in group_values.values()]).mean()
                            else:
                                loss_intraorth = pair_loss.mean()
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                float(left.numel()), device=f_common.device)
                            losses['intraorth_support_margin_delta'] = (
                                (margin[left] - margin[right]).abs().mean().detach())
                            losses['intraorth_support_margin_rms'] = margin_rms.detach()
                            losses['intraorth_support_similarity'] = (
                                (object_features[left] * object_features[right]).sum(
                                    dim=-1).mean().detach())
                            losses['intraorth_shared_miner_similarity'] = (
                                (mining_features[left] * mining_features[right]).sum(
                                    dim=-1).mean().detach())
                        else:
                            loss_intraorth = object_features.sum() * 0.0
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                0.0, device=f_common.device)
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    class_count = int(present.numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_groupbalanced_signed_gate_margin' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Signed-gated margin IntraOrth.  A cross-group margin gap is
                    # constrained only when its sign agrees with the
                    # corresponding fine-class text-residual contrast.  Such
                    # a gap is evidence of subtype leakage; an opposite-sign
                    # gap is left untouched because it may encode genuine
                    # vehicle shape/appearance.  The gate is detached, and
                    # all mining, top-quality selection, scale and group
                    # reduction remain identical to the validated IntraOrth mode.
                    instance_ids = assigned_instances[valid]
                    f_valid = f_common[valid]
                    q_valid = assigned_quality[valid]
                    d_valid = assigned_domains[valid]
                    values, object_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        object_domains.append(d_valid[best])
                    object_features = F.normalize(torch.stack(values), dim=-1,
                                                  eps=1e-6)
                    object_domains = torch.stack(object_domains)
                    present = object_domains.unique(sorted=True)
                    if object_features.size(0) > 1 and present.numel() > 1:
                        similarity = object_features @ object_features.t()
                        cross_group = object_domains[:, None] != object_domains[None, :]
                        similarity = similarity.masked_fill(~cross_group,
                                                            -float('inf'))
                        nearest = similarity.argmax(dim=1)
                        object_index = torch.arange(object_features.size(0),
                                                    device=object_features.device)
                        mutual = ((nearest[nearest] == object_index) &
                                  (nearest != object_index))
                        left = object_index[mutual & (object_index < nearest)]
                        right = nearest[left]
                        if left.numel() > 0:
                            generic = F.normalize(
                                dosl_text_anchors['generic'].to(
                                    object_features.device), dim=0, eps=1e-6)
                            background = F.normalize(
                                dosl_text_anchors['background'].to(
                                    object_features.device), dim=0, eps=1e-6)
                            margin = (object_features *
                                      (generic - background)).sum(dim=-1)
                            pair_delta = margin[left] - margin[right]
                            raw = dosl_text_anchors.get(
                                'domain_residual_raw', domain_residual).to(
                                    object_features.device)
                            residual_delta = (raw[object_domains[left]] -
                                              raw[object_domains[right]])
                            residual_delta = F.normalize(residual_delta, dim=-1,
                                                         eps=1e-6)
                            text_delta_score = ((object_features[left] -
                                                 object_features[right]) *
                                                residual_delta).sum(dim=-1)
                            aligned = (pair_delta * text_delta_score > 0).detach()
                            margin_rms = (margin - margin.mean()).square().mean().sqrt()
                            if not bool(self.intraorth_support_margin_scale_ready.item()):
                                with torch.no_grad():
                                    self.intraorth_support_margin_scale.copy_(
                                        margin_rms.detach().clamp_min(1e-3))
                                    self.intraorth_support_margin_scale_ready.fill_(True)
                            pair_loss = (pair_delta /
                                         self.intraorth_support_margin_scale.detach().clamp_min(1e-3)).square()
                            pair_loss = pair_loss * aligned.to(pair_loss.dtype)
                            group_values = {}
                            for pair_id in range(int(left.numel())):
                                for endpoint in (left[pair_id], right[pair_id]):
                                    group = int(object_domains[endpoint])
                                    group_values.setdefault(group, []).append(
                                        pair_loss[pair_id])
                            if len(group_values) > 1:
                                loss_intraorth = torch.stack([
                                    torch.stack(vals).mean()
                                    for vals in group_values.values()]).mean()
                            else:
                                loss_intraorth = pair_loss.mean()
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                float(left.numel()), device=f_common.device)
                            losses['intraorth_signed_gate_fraction'] = aligned.float().mean().detach()
                            losses['intraorth_support_margin_delta'] = (
                                pair_delta.abs().mean().detach())
                            losses['intraorth_support_margin_rms'] = margin_rms.detach()
                            losses['intraorth_support_similarity'] = (
                                (object_features[left] * object_features[right]).sum(
                                    dim=-1).mean().detach())
                        else:
                            loss_intraorth = object_features.sum() * 0.0
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                0.0, device=f_common.device)
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    class_count = int(present.numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_groupbalanced_hard_margin' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Hardness-weighted variant of the validated mutual
                    # nearest margin IntraOrth.  The geometry and group-balanced
                    # reduction are unchanged; only the detached weight of
                    # each pair is changed.  A pair with low vehicle versus
                    # background margin is more likely to be a weak/OOD
                    # vehicle, so it receives more calibration signal than
                    # an already easy positive.  No threshold or temperature
                    # is introduced: weights are normalized inverse sigmoid
                    # margins and cannot alter the configured IntraOrth coefficient.
                    instance_ids = assigned_instances[valid]
                    f_valid = f_common[valid]
                    q_valid = assigned_quality[valid]
                    d_valid = assigned_domains[valid]
                    values, object_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        object_domains.append(d_valid[best])
                    object_features = F.normalize(torch.stack(values), dim=-1,
                                                  eps=1e-6)
                    object_domains = torch.stack(object_domains)
                    present = object_domains.unique(sorted=True)
                    if object_features.size(0) > 1 and present.numel() > 1:
                        similarity = object_features @ object_features.t()
                        cross_group = object_domains[:, None] != object_domains[None, :]
                        similarity = similarity.masked_fill(~cross_group,
                                                            -float('inf'))
                        nearest = similarity.argmax(dim=1)
                        object_index = torch.arange(object_features.size(0),
                                                    device=object_features.device)
                        mutual = ((nearest[nearest] == object_index) &
                                  (nearest != object_index))
                        left = object_index[mutual & (object_index < nearest)]
                        right = nearest[left]
                        if left.numel() > 0:
                            generic = F.normalize(
                                dosl_text_anchors['generic'].to(
                                    object_features.device), dim=0, eps=1e-6)
                            background = F.normalize(
                                dosl_text_anchors['background'].to(
                                    object_features.device), dim=0, eps=1e-6)
                            margin = (object_features *
                                      (generic - background)).sum(dim=-1)
                            margin_rms = (margin - margin.mean()).square().mean().sqrt()
                            if not bool(self.intraorth_support_margin_scale_ready.item()):
                                with torch.no_grad():
                                    self.intraorth_support_margin_scale.copy_(
                                        margin_rms.detach().clamp_min(1e-3))
                                    self.intraorth_support_margin_scale_ready.fill_(True)
                            pair_delta = margin[left] - margin[right]
                            pair_loss = (pair_delta /
                                         self.intraorth_support_margin_scale.detach().clamp_min(1e-3)).square()
                            # Lower-margin pairs receive larger detached
                            # weights.  Centering by the pair mean keeps the
                            # expected IntraOrth magnitude unchanged per batch.
                            pair_margin = 0.5 * (margin[left] + margin[right])
                            hardness = (1.0 - torch.sigmoid(pair_margin)).detach()
                            hardness = hardness / hardness.mean().clamp_min(1e-6)
                            weighted_loss = hardness * pair_loss
                            group_values = {}
                            for pair_id in range(int(left.numel())):
                                for endpoint in (left[pair_id], right[pair_id]):
                                    group = int(object_domains[endpoint])
                                    group_values.setdefault(group, []).append(
                                        weighted_loss[pair_id])
                            if len(group_values) > 1:
                                loss_intraorth = torch.stack([
                                    torch.stack(vals).mean()
                                    for vals in group_values.values()]).mean()
                            else:
                                loss_intraorth = weighted_loss.mean()
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                float(left.numel()), device=f_common.device)
                            losses['intraorth_hard_margin_mean'] = pair_margin.mean().detach()
                            losses['intraorth_hardness_mean'] = hardness.mean().detach()
                            losses['intraorth_support_margin_delta'] = (
                                pair_delta.abs().mean().detach())
                            losses['intraorth_support_margin_rms'] = margin_rms.detach()
                            losses['intraorth_support_similarity'] = (
                                (object_features[left] * object_features[right]).sum(
                                    dim=-1).mean().detach())
                        else:
                            loss_intraorth = object_features.sum() * 0.0
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                0.0, device=f_common.device)
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    class_count = int(present.numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_groupbalanced_residualcontrast' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Pairwise residual-contrast IntraOrth.  The established
                    # mutual-nearest mining is retained, but the target is
                    # changed from equalising the vehicle/background score
                    # to removing only the component of a cross-group visual
                    # difference that lies in the corresponding text
                    # residual contrast.  In symbols, for a pair (i,j) with
                    # GT groups (k,l):
                    #   ((f_i-f_j) dot (r_k-r_l))^2 = 0.
                    # This preserves the shared vehicle direction and the
                    # detector's absolute margin; only class-dependent
                    # movement that is explainable by the text taxonomy is
                    # suppressed.  One top-quality RoI per object and an
                    # equal group reduction make the estimate insensitive to
                    # proposal multiplicity and class frequency.
                    instance_ids = assigned_instances[valid]
                    f_valid = f_common[valid]
                    q_valid = assigned_quality[valid]
                    d_valid = assigned_domains[valid]
                    values, object_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        object_domains.append(d_valid[best])
                    object_features = F.normalize(torch.stack(values), dim=-1,
                                                  eps=1e-6)
                    object_domains = torch.stack(object_domains)
                    present = object_domains.unique(sorted=True)
                    if object_features.size(0) > 1 and present.numel() > 1:
                        similarity = object_features @ object_features.t()
                        cross_group = object_domains[:, None] != object_domains[None, :]
                        similarity = similarity.masked_fill(~cross_group,
                                                            -float('inf'))
                        nearest = similarity.argmax(dim=1)
                        object_index = torch.arange(object_features.size(0),
                                                    device=object_features.device)
                        mutual = ((nearest[nearest] == object_index) &
                                  (nearest != object_index))
                        left = object_index[mutual & (object_index < nearest)]
                        right = nearest[left]
                        if left.numel() > 0:
                            raw = dosl_text_anchors.get(
                                'domain_residual_raw', domain_residual).to(
                                    object_features.device)
                            # Keep the natural relative magnitude of the
                            # residuals, while making each pair direction
                            # unit length.  This prevents car/SUV's nearly
                            # synonymous text residual from being amplified.
                            residual = F.normalize(raw, dim=-1, eps=1e-6)
                            visual_delta = object_features[left] - object_features[right]
                            text_delta_raw = (raw[object_domains[left]] -
                                              raw[object_domains[right]])
                            text_delta = F.normalize(text_delta_raw, dim=-1,
                                                     eps=1e-6)
                            # Preserve the semantic strength of the raw
                            # contrast after unit-direction normalization.
                            # Near-synonymous groups therefore do not acquire
                            # an artificial large IntraOrth force.
                            raw_scale = raw.norm(dim=-1).mean().detach().clamp_min(1e-6)
                            contrast_strength = (text_delta_raw.norm(dim=-1) /
                                                 raw_scale).detach()
                            projection = ((visual_delta * text_delta).sum(dim=-1) *
                                          contrast_strength)
                            # Keep the native squared projection.  Unlike a
                            # batch-RMS denominator this cannot become an
                            # implicit, rapidly growing IntraOrth coefficient when
                            # the residual contrast is learned away.
                            proj_rms = projection.square().mean().sqrt().detach()
                            pair_loss = projection.square()
                            group_values = {}
                            for pair_id in range(int(left.numel())):
                                for endpoint in (left[pair_id], right[pair_id]):
                                    group = int(object_domains[endpoint])
                                    group_values.setdefault(group, []).append(
                                        pair_loss[pair_id])
                            if len(group_values) > 1:
                                loss_intraorth = torch.stack([
                                    torch.stack(vals).mean()
                                    for vals in group_values.values()]).mean()
                            else:
                                loss_intraorth = pair_loss.mean()
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                float(left.numel()), device=f_common.device)
                            losses['intraorth_residualcontrast_projection_abs'] = (
                                projection.abs().mean().detach())
                            losses['intraorth_residualcontrast_projection_rms'] = (
                                proj_rms.detach())
                            losses['intraorth_support_similarity'] = (
                                (object_features[left] * object_features[right]).sum(
                                    dim=-1).mean().detach())
                        else:
                            loss_intraorth = object_features.sum() * 0.0
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                0.0, device=f_common.device)
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    class_count = int(present.numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_groupbalanced_nn_margin' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Relax only the brittle mutual-nearest requirement of
                    # ``instance_topquality_groupbalanced_margin``.  Each
                    # clean GT object chooses its nearest object from a
                    # different fine group, so a useful object still gives a
                    # gradient even when its neighbour does not choose it
                    # back.  Source-group means are averaged equally; object
                    # or proposal multiplicity cannot dominate the loss.
                    instance_ids = assigned_instances[valid]
                    f_valid = f_common[valid]
                    q_valid = assigned_quality[valid]
                    d_valid = assigned_domains[valid]
                    values, object_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        # Keep the same one-clean-observation rule as the
                        # established mode so this is a pairing-only change.
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        object_domains.append(d_valid[best])
                    if len(values) > 1:
                        object_features = F.normalize(torch.stack(values), dim=-1,
                                                      eps=1e-6)
                        object_domains = torch.stack(object_domains)
                        cross_group = object_domains[:, None] != object_domains[None, :]
                        if cross_group.any():
                            similarity = object_features @ object_features.t()
                            similarity = similarity.masked_fill(~cross_group,
                                                                 -float('inf'))
                            object_index = torch.arange(
                                object_features.size(0), device=object_features.device)
                            nearest = similarity.argmax(dim=1)
                            source = object_index
                            target = nearest
                            task_text = torch.stack((
                                F.normalize(dosl_text_anchors['generic'].to(
                                    object_features.device), dim=0, eps=1e-6),
                                F.normalize(dosl_text_anchors['background'].to(
                                    object_features.device), dim=0, eps=1e-6)))
                            margin = ((object_features @ task_text[0]) -
                                      (object_features @ task_text[1]))
                            margin_rms = (margin - margin.mean()).square().mean().sqrt()
                            if not bool(self.intraorth_support_margin_scale_ready.item()):
                                with torch.no_grad():
                                    self.intraorth_support_margin_scale.copy_(
                                        margin_rms.detach().clamp_min(1e-3))
                                    self.intraorth_support_margin_scale_ready.fill_(True)
                            pair_loss = ((margin[source] - margin[target]) /
                                         self.intraorth_support_margin_scale.detach().clamp_min(1e-3)).square()
                            group_values = {}
                            for edge_id in range(int(source.numel())):
                                group = int(object_domains[source[edge_id]])
                                group_values.setdefault(group, []).append(pair_loss[edge_id])
                            loss_intraorth = torch.stack([
                                torch.stack(group_terms).mean()
                                for group_terms in group_values.values()]).mean()
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                float(source.numel()), device=f_common.device)
                            losses['intraorth_support_margin_delta'] = (
                                (margin[source] - margin[target]).abs().mean().detach())
                            losses['intraorth_support_margin_rms'] = margin_rms.detach()
                            losses['intraorth_support_similarity'] = (
                                (object_features[source] * object_features[target]).sum(
                                    dim=-1).mean().detach())
                            losses['intraorth_support_group_count'] = torch.tensor(
                                float(len(group_values)), device=f_common.device)
                        else:
                            loss_intraorth = object_features.sum() * 0.0
                            losses['intraorth_support_pair_count'] = torch.tensor(
                                0.0, device=f_common.device)
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                    class_count = int(object_domains.unique().numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_groupbalanced_memory_margin' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Cross-batch prototype IntraOrth.  Small batches contain only
                    # a few groups, so current-batch pair mining is sparse.
                    # Each clean GT object is matched to the nearest detached
                    # prototype from another observed group.  The prototype
                    # memory is updated only after constructing the loss.
                    instance_ids = assigned_instances[valid]
                    f_valid = f_common[valid]
                    q_valid = assigned_quality[valid]
                    d_valid = assigned_domains[valid]
                    values, object_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        object_domains.append(d_valid[best])
                    if len(values) > 1:
                        object_features = F.normalize(torch.stack(values), dim=-1,
                                                      eps=1e-6)
                        object_domains = torch.stack(object_domains)
                        present = object_domains.unique(sorted=True)
                        current_proto = {
                            int(g): F.normalize(
                                object_features[object_domains == int(g)].mean(0),
                                dim=0, eps=1e-6)
                            for g in present.tolist()}
                        proto_rows, proto_ids = [], []
                        for g in present.tolist():
                            g = int(g)
                            if self.intraorth_group_proto_count[g] > 0:
                                p = self.intraorth_group_proto_sum[g] / self.intraorth_group_proto_count[g].clamp_min(1.0)
                                p = F.normalize(p, dim=0, eps=1e-6)
                            else:
                                p = current_proto[g].detach()
                            proto_rows.append(p)
                            proto_ids.append(g)
                        proto_features = torch.stack(proto_rows).detach()
                        proto_ids = torch.as_tensor(proto_ids,
                                                    device=f_common.device,
                                                    dtype=torch.long)
                        task_text = torch.stack((
                            F.normalize(dosl_text_anchors['generic'].to(
                                object_features.device), dim=0, eps=1e-6),
                            F.normalize(dosl_text_anchors['background'].to(
                                object_features.device), dim=0, eps=1e-6)))
                        obj_margin = ((object_features @ task_text[0]) -
                                      (object_features @ task_text[1]))
                        proto_margin = ((proto_features @ task_text[0]) -
                                        (proto_features @ task_text[1])).detach()
                        sim = object_features @ proto_features.t()
                        allowed = object_domains[:, None] != proto_ids[None, :]
                        masked_sim = sim.masked_fill(~allowed, -float('inf'))
                        has_cross_target = allowed.any(dim=1)
                        nearest = masked_sim.argmax(dim=1)
                        target = proto_margin[nearest]
                        # A one-group batch has no cross-group evidence.
                        # Its loss contribution is exactly zero, rather than
                        # letting an all--inf row produce an invalid target.
                        target = torch.where(has_cross_target, target,
                                             obj_margin.detach())
                        margin_rms = (obj_margin - obj_margin.mean()).square().mean().sqrt()
                        if not bool(self.intraorth_support_margin_scale_ready.item()):
                            with torch.no_grad():
                                self.intraorth_support_margin_scale.copy_(
                                    margin_rms.detach().clamp_min(1e-3))
                                self.intraorth_support_margin_scale_ready.fill_(True)
                        selected_sim = masked_sim.gather(1, nearest[:, None]).squeeze(1)
                        # A historical prototype is only useful when it is
                        # visually compatible with the current object.  Use
                        # its detached positive cosine as a continuous
                        # confidence weight instead of a hand threshold.
                        compatibility = selected_sim.clamp_min(0.0).detach()
                        edge_loss = compatibility * ((obj_margin - target) /
                                     self.intraorth_support_margin_scale.detach().clamp_min(1e-3)).square()
                        group_values = {}
                        for i in range(int(object_features.size(0))):
                            group_values.setdefault(int(object_domains[i]), []).append(edge_loss[i])
                        loss_intraorth = torch.stack([
                            torch.stack(v).mean() for v in group_values.values()]).mean()
                        with torch.no_grad():
                            for g, p in current_proto.items():
                                self.intraorth_group_proto_sum[g].add_(p)
                                self.intraorth_group_proto_count[g].add_(1.0)
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            float(object_features.size(0)), device=f_common.device)
                        losses['intraorth_support_margin_delta'] = (
                            (obj_margin - target).abs().mean().detach())
                        losses['intraorth_support_margin_rms'] = margin_rms.detach()
                        selected_sim = masked_sim.gather(1, nearest[:, None]).squeeze(1)
                        losses['intraorth_support_similarity'] = (
                            selected_sim[has_cross_target].mean().detach()
                            if has_cross_target.any() else obj_margin.new_zeros(()))
                        losses['intraorth_support_memory_groups'] = (
                            (self.intraorth_group_proto_count > 0).sum().detach().float())
                        class_count = int(present.numel())
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        losses['intraorth_support_pair_count'] = torch.tensor(
                            0.0, device=f_common.device)
                        class_count = int(object_domains.unique().numel())
                elif (self.dosl_intraorth_mode in (
                      'class_deviation_residual_cov_topquality',
                      'class_deviation_residual_cov_natural') and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Class-deviation IntraOrth.  The objective is deliberately
                    # different from absolute matched orthogonality:
                    # estimate one clean (top-IoU) object embedding per GT,
                    # subtract the equally-weighted vehicle centre across
                    # the groups present in this batch, and constrain only
                    # the correlation between that *between-group visual
                    # deviation* and the corresponding between-group text
                    # residual.  The shared vehicle centre and all within-
                    # group/object variation are left untouched, so shape,
                    # contour and localisation evidence remain available.
                    instance_ids = assigned_instances[valid]
                    f_valid = intraorth_source[valid]
                    q_valid = assigned_quality[valid]
                    values, domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        domains.append(assigned_domains[valid][best])
                    if len(values) > 1:
                        f_instance = F.normalize(torch.stack(values), dim=-1,
                                                 eps=1e-6)
                        y_instance = torch.stack(domains)
                        present = y_instance.unique(sorted=True)
                        # A covariance needs at least two different groups;
                        # repeated objects from one group provide no
                        # evidence about a class-specific direction.
                        if present.numel() > 1:
                            class_visual, class_text = [], []
                            raw = dosl_text_anchors.get(
                                'domain_residual_raw', domain_residual).to(
                                    f_common.device)
                            for domain_id in present.tolist():
                                group = y_instance == int(domain_id)
                                class_visual.append(f_instance[group].mean(0))
                                class_text.append(raw[int(domain_id)])
                            class_visual = torch.stack(class_visual)
                            class_text = torch.stack(class_text)
                            visual_center = class_visual.mean(0, keepdim=True)
                            visual_dev = class_visual - visual_center.detach()
                            text_center = class_text.mean(0, keepdim=True)
                            text_dev = class_text - text_center
                            text_dev = F.normalize(text_dev, dim=-1, eps=1e-6)
                            # The original candidate normalized each tiny
                            # class deviation independently, which amplified
                            # noisy early estimates and made IntraOrth too strong.
                            # The natural variant retains the physical
                            # between-group magnitude; only the text residual
                            # is unit-normalized.  This keeps the shared and
                            # within-group structure from being magnified.
                            visual_scale = visual_dev.norm(dim=-1,
                                                            keepdim=True).detach()
                            if self.dosl_intraorth_mode != (
                                    'class_deviation_residual_cov_natural'):
                                visual_dev = visual_dev / visual_scale.clamp_min(1e-6)
                            projection = (visual_dev * text_dev).sum(dim=-1)
                            loss_intraorth = projection.pow(2).mean()
                            losses['intraorth_class_deviation_projection_abs'] = (
                                projection.abs().mean().detach())
                            losses['intraorth_class_deviation_visual_norm'] = (
                                visual_scale.mean().detach())
                            class_count = int(present.numel())
                        else:
                            loss_intraorth = f_instance.sum() * 0.0
                            class_count = int(present.numel())
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        class_count = len(values)
                elif (self.dosl_intraorth_mode ==
                      'instance_unique_residual_classmean' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Unique-residual IntraOrth.  A raw fine-class residual often
                    # overlaps the residuals of other vehicle groups; its
                    # shared part is precisely the transferable vehicle
                    # evidence that should be retained.  For each group k,
                    # remove the projection of r_k onto the span of all
                    # other group residuals, then penalize only the class
                    # mean projection of clean object centres on this unique
                    # direction.  Per-object variation and shared residual
                    # directions receive no IntraOrth gradient.
                    instance_ids = assigned_instances[valid]
                    f_valid = intraorth_source[valid]
                    q_valid = assigned_quality[valid]
                    values, domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        domains.append(assigned_domains[valid][best])
                    if values:
                        f_instance = torch.stack(values)
                        y_instance = torch.stack(domains)
                        raw = dosl_text_anchors.get(
                            'domain_residual_raw', domain_residual).to(
                                f_common.device)
                        unique_rows = []
                        for domain_id in range(raw.size(0)):
                            keep = torch.ones(raw.size(0), dtype=torch.bool,
                                               device=raw.device)
                            keep[domain_id] = False
                            others = raw[keep]
                            own = raw[domain_id]
                            if others.numel() == 0:
                                unique = own
                            else:
                                basis = torch.linalg.qr(
                                    others.t(), mode='reduced').Q
                                unique = own - (own @ basis) @ basis.t()
                            unique_rows.append(unique)
                        unique_rows = torch.stack(unique_rows)
                        unique_rms = unique_rows.pow(2).sum(dim=-1).mean().sqrt()
                        f_noncommon = f_instance - (
                            f_instance * f_s.unsqueeze(0)).sum(
                                dim=-1, keepdim=True) * f_s.unsqueeze(0)
                        projection = (f_noncommon * (
                            unique_rows[y_instance] /
                            unique_rms.detach().clamp_min(1e-6))).sum(dim=-1)
                        class_terms = []
                        for domain_id in y_instance.unique(sorted=True).tolist():
                            mask = y_instance == int(domain_id)
                            class_terms.append(projection[mask].mean().pow(2))
                        loss_intraorth = torch.stack(class_terms).mean()
                        losses['intraorth_unique_projection_abs'] = (
                            projection.abs().mean().detach())
                        losses['intraorth_unique_rms'] = unique_rms.detach()
                        losses['intraorth_instance_count'] = torch.tensor(
                            float(f_instance.size(0)), device=con_embedding.device)
                        class_count = int(len(class_terms))
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        class_count = 0
                elif self.dosl_intraorth_mode == 'all_residual_signed':
                    # DoSL Eq. (6): every positive image embedding is
                    # orthogonalized against the complete set of
                    # domain-oriented residuals.  The GT labels are still
                    # used to define the positive RoIs and diagnostics, but
                    # no single fine class dictates the residual direction.
                    # Keep the signed sum (no abs/square) exactly as in the
                    # paper; the vehicle consistency term supplies the
                    # semantic anchor.
                    all_projection = intraorth_source[valid] @ domain_residual.t()
                    loss_intraorth = all_projection.sum(dim=-1).mean()
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'all_residual_square':
                    # Non-negative, strict counterpart to the paper's
                    # all-residual signed objective.  Every positive RoI is
                    # made orthogonal to every domain residual independently:
                    # the unique minimum is zero projection, rather than
                    # anti-alignment with the sum of residual directions.
                    all_projection = intraorth_source[valid] @ domain_residual.t()
                    loss_intraorth = all_projection.pow(2).mean()
                    class_count = int(domain_residual.size(0))
                elif self.dosl_intraorth_mode == 'matched_residual_square':
                    # Apply strict orthogonality only to the residual that
                    # corresponds to each positive RoI's GT DoSL group.  A
                    # car/SUV positive therefore sees the ``car`` residual,
                    # while it is not unnecessarily repelled from van,
                    # truck, or bus directions.
                    loss_intraorth = matched_sim.pow(2).mean()
                    class_count = int(assigned_domains[valid].unique().numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_counterfactual_vehicle_invariance' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Counterfactual vehicle-invariance IntraOrth.  Remove the
                    # GT-matched fine-class residual from one highest-IoU ROI
                    # per object, but do not force the residual projection to
                    # zero.  Instead require the vehicle/background decision
                    # to remain unchanged.  The resulting gradient strengthens
                    # vehicle-common evidence while retaining useful residual
                    # geometry and texture for seen classes.
                    instance_ids = assigned_instances[valid]
                    f_valid = intraorth_source[valid]
                    q_valid = assigned_quality[valid]
                    values, domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        domains.append(assigned_domains[valid][best])
                    if values:
                        f_instance = F.normalize(torch.stack(values), dim=-1,
                                                 eps=1e-6)
                        y_instance = torch.stack(domains)
                        raw = dosl_text_anchors.get(
                            'domain_residual_raw', domain_residual).to(
                                f_common.device)
                        matched = F.normalize(raw[y_instance], dim=-1,
                                              eps=1e-6)
                        projection = (f_instance * matched).sum(dim=-1,
                                                                keepdim=True)
                        f_counterfactual = F.normalize(
                            f_instance - projection * matched, dim=-1,
                            eps=1e-6)
                        generic = F.normalize(
                            dosl_text_anchors['generic'].to(
                                f_instance.device), dim=0, eps=1e-6)
                        background = F.normalize(
                            dosl_text_anchors['background'].to(
                                f_instance.device), dim=0, eps=1e-6)
                        task_axis = generic - background
                        teacher_margin = (f_instance * task_axis).sum(dim=-1)
                        student_margin = (f_counterfactual *
                                          task_axis).sum(dim=-1)
                        # Only the counterfactual branch receives gradient;
                        # detached teacher values preserve the original
                        # detector's calibrated margin.
                        loss_intraorth = F.smooth_l1_loss(
                            student_margin, teacher_margin.detach(),
                            reduction='mean')
                        losses['intraorth_counterfactual_margin_abs'] = (
                            (student_margin - teacher_margin).abs().mean().detach())
                        losses['intraorth_counterfactual_projection_abs'] = (
                            projection.abs().mean().detach())
                        losses['intraorth_instance_count'] = torch.tensor(
                            float(f_instance.size(0)),
                            device=con_embedding.device)
                        class_count = int(y_instance.unique().numel())
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        class_count = 0
                elif (self.dosl_intraorth_mode ==
                      'instance_topquality_counterfactual_detector_margin' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Detector-native counterfactual IntraOrth.  The previous
                    # counterfactual variant matched the reflected/removal
                    # margin symmetrically, so an already stronger
                    # counterfactual could still receive a gradient that
                    # lowered a good known-class response.  Here the factual
                    # vehicle/background margin is a detached reference and
                    # only a *drop* after removing the GT residual is
                    # penalised.  Thus useful subtype geometry is retained
                    # whenever it helps the detector.
                    #
                    # One highest-IoU RoI is used per GT.  Group means are
                    # reduced before the final average, keeping the loss
                    # independent of proposal multiplicity and the observed
                    # car/van/truck/bus frequency.  The text residual is
                    # used only during training to select the labelled
                    # direction; no hidden test-class information is needed.
                    instance_ids = assigned_instances[valid]
                    f_valid = f_common[valid]
                    q_valid = assigned_quality[valid]
                    d_valid = assigned_domains[valid]
                    values, domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        if idx.numel() == 0:
                            continue
                        best = idx[q_valid[idx].argmax()]
                        values.append(f_valid[best])
                        domains.append(d_valid[best])
                    if values:
                        f_instance = F.normalize(torch.stack(values), dim=-1,
                                                 eps=1e-6)
                        y_instance = torch.stack(domains)
                        raw = dosl_text_anchors.get(
                            'domain_residual_raw', domain_residual).to(
                                f_instance.device).detach()
                        matched = F.normalize(raw[y_instance], dim=-1,
                                              eps=1e-6)
                        projection = (f_instance * matched).sum(dim=-1,
                                                                 keepdim=True)
                        # Remove only the matched residual component.  This
                        # is an observation for the auxiliary objective; the
                        # detector continues to consume the original feature.
                        f_counterfactual = F.normalize(
                            f_instance - projection * matched, dim=-1,
                            eps=1e-6)
                        generic = F.normalize(
                            dosl_text_anchors['generic'].to(
                                f_instance.device), dim=0, eps=1e-6)
                        background = F.normalize(
                            dosl_text_anchors['background'].to(
                                f_instance.device), dim=0, eps=1e-6)
                        task_axis = F.normalize(generic - background,
                                                dim=0, eps=1e-6)
                        factual_margin = (f_instance * task_axis).sum(dim=-1)
                        counterfactual_margin = (
                            f_counterfactual * task_axis).sum(dim=-1)
                        # A detached factual margin makes this a one-sided
                        # floor.  If the residual removal improves or leaves
                        # the vehicle margin unchanged, the IntraOrth term is zero.
                        margin_drop = (factual_margin.detach() -
                                       counterfactual_margin)
                        violation = F.relu(margin_drop)
                        group_terms = []
                        for group_id in y_instance.unique(sorted=True).tolist():
                            group_mask = y_instance == int(group_id)
                            if group_mask.any():
                                group_terms.append(violation[group_mask].mean())
                        loss_intraorth = (torch.stack(group_terms).mean()
                                    if group_terms else
                                    f_instance.sum() * 0.0)
                        losses['intraorth_cf_margin_drop'] = margin_drop.mean().detach()
                        losses['intraorth_cf_violation_rate'] = (
                            (margin_drop > 0).float().mean().detach())
                        losses['intraorth_cf_projection_abs'] = (
                            projection.abs().mean().detach())
                        losses['intraorth_cf_instance_count'] = f_common.new_tensor(
                            float(f_instance.size(0)))
                        losses['intraorth_cf_group_count'] = f_common.new_tensor(
                            float(y_instance.unique().numel()))
                        class_count = int(y_instance.unique().numel())
                    else:
                        loss_intraorth = f_common.sum() * 0.0
                        class_count = 0
                elif (self.dosl_intraorth_mode == 'instance_matched_residual_square'
                      and assigned_instances is not None):
                    # Each GT object has several positive proposals, many of
                    # which include partial object content or surrounding
                    # background.  Form one semantic object representation
                    # before imposing the matched residual constraint, so
                    # IntraOrth removes group-specific evidence from the object
                    # centre rather than forcing every localisation variant
                    # to be a complete vehicle embedding.
                    instance_ids = assigned_instances[valid]
                    f_valid = intraorth_source[valid]
                    instance_values, instance_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        instance_values.append(f_valid[mask].mean(dim=0))
                        instance_domains.append(
                            assigned_domains[valid][mask][0])
                    f_instance = F.normalize(torch.stack(instance_values),
                                             dim=-1, eps=1e-6)
                    y_instance = torch.stack(instance_domains)
                    instance_residual = domain_residual[y_instance]
                    projection = (f_instance * instance_residual).sum(dim=-1)
                    loss_intraorth = projection.pow(2).mean()
                    losses['intraorth_instance_count'] = torch.tensor(
                        float(f_instance.size(0)), device=con_embedding.device)
                    class_count = int(y_instance.unique().numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_matched_relative_square' and
                      assigned_instances is not None):
                    # Same object-level, GT-matched zero-projection geometry
                    # as above, but preserve the relative energy left after
                    # subtracting the vehicle text component.  Independently
                    # normalizing residuals turns a near-synonym (car/SUV)
                    # into a unit nuisance direction just as strong as truck
                    # or bus.  One global RMS fixes only the loss scale while
                    # retaining that semantic distinction.
                    instance_ids = assigned_instances[valid]
                    f_valid = intraorth_source[valid]
                    instance_values, instance_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        instance_values.append(f_valid[mask].mean(dim=0))
                        instance_domains.append(
                            assigned_domains[valid][mask][0])
                    f_instance = F.normalize(torch.stack(instance_values),
                                             dim=-1, eps=1e-6)
                    y_instance = torch.stack(instance_domains)
                    raw_residual = dosl_text_anchors.get(
                        'domain_residual_raw', domain_residual)
                    raw_residual = raw_residual.to(f_common.device)
                    residual_rms = raw_residual.pow(2).sum(
                        dim=-1).mean().sqrt().clamp_min(1e-6)
                    instance_residual = raw_residual[y_instance] / residual_rms
                    projection = (f_instance * instance_residual).sum(dim=-1)
                    loss_intraorth = projection.pow(2).mean()
                    losses['intraorth_instance_count'] = torch.tensor(
                        float(f_instance.size(0)), device=con_embedding.device)
                    losses['intraorth_residual_rms'] = residual_rms.detach()
                    class_count = int(y_instance.unique().numel())
                elif (self.dosl_intraorth_mode in (
                        'instance_topquality_relative_square',
                        'instance_topquality_projectedcommon_relative_square',
                        'instance_topquality_conintraorth_relative_square',
                        'instance_topquality_replaceddebiasedcon_relative_square',
                        'instance_topquality_visualresidual_relative_square',
                        'dmg_balanced_topquality',
                        'dmg_balanced_consistency',
                        'dmg_groupbalanced_con',
                        'instance_topquality_visualresidual_energy_relative_square',
                        'instance_topquality_visualprototype_relative_square',
                        'instance_topquality_visualprototype_running_relative_square',
                        'instance_topquality_visualprototype_running_projectedresidual_relative_square',
                        'instance_qualityweighted_visualprototype_running_relative_square',
                        'instance_topquality_visualprototype_running_transport_relative_square',
                        'instance_topquality_visualprototype_running_textplane_relative_square',
                        'instance_topquality_visualprototype_runningcurrent_relative_square',
                        'instance_topquality_visualprototype_runningcurrent_concentration_relative_square',
                        'instance_topquality_visualprototype_runningcurrent_bisector_relative_square',
                        'instance_topquality_visualprototype_runningcurrent_positive_relative_square',
                        'instance_topquality_visualprototype_runningcurrent_detachnorm_relative_square',
                        'instance_topquality_visualprototype_group_running_relative_square',
                        'instance_topquality_visualprototype_group_running_leaveoneout_relative_square',
                        'instance_topquality_visualprototype_pca_relative_square',
                        'instance_topquality_visualprototype_unique_relative_square',
                        'instance_topquality_visualprototype_conmatched_relative_square',
                        'instance_topquality_visualprototype_conmean_relative_square',
                        'instance_topquality_visualprototype_matchedpurified_relative_square',
                        'instance_topquality_visualprototype_nullspace_relative_square',
                        'instance_topquality_visualprototype_population_relative_square',
                        'instance_topquality_visualprototype_classmean_relative_square',
                        'instance_topquality_visualprototype_classmean_calibrated_relative_square',
                        'instance_topquality_visualprototype_leaveoneout_relative_square',
                        'instance_topquality_visualresidual_classmean_relative_square',
                        'instance_topquality_visualresidual_detachnorm_relative_square',
                        'instance_topquality_visualresidual_matchedonly_relative_square',
                        'instance_topquality_uncertain_matched_relative_square',
                        'instance_topquality_residual_consensus_relative_square',
                        'instance_topquality_counterfactual_vehicle_invariance',
                        'instance_topquality_proximal_relative',
                        'instance_topquality_groupbalanced_relative_square')
                      and assigned_instances is not None and
                      assigned_quality is not None):
                    # Use the best-localized positive RoI as each object's
                    # semantic centre, rather than averaging partial/context
                    # proposals.  No quality threshold is introduced.
                    instance_ids = assigned_instances[valid]
                    f_valid = intraorth_source[valid]
                    q_valid = assigned_quality[valid]
                    values, domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                        if (self.dosl_intraorth_mode ==
                                'instance_qualityweighted_visualprototype_running_relative_square'):
                            weights = q_valid[idx]
                            weights = weights / weights.sum().clamp_min(1e-6)
                            values.append((weights.unsqueeze(-1) *
                                           f_valid[idx]).sum(dim=0))
                            domains.append(assigned_domains[valid][idx[0]])
                        else:
                            best = idx[q_valid[idx].argmax()]
                            values.append(f_valid[best])
                            domains.append(assigned_domains[valid][best])
                    f_instance = F.normalize(torch.stack(values), dim=-1, eps=1e-6)
                    y_instance = torch.stack(domains)
                    raw = dosl_text_anchors.get('domain_residual_raw', domain_residual).to(f_common.device)
                    rms = raw.pow(2).sum(dim=-1).mean().sqrt().clamp_min(1e-6)
                    if self.dosl_intraorth_mode in (
                            'instance_topquality_visualresidual_relative_square',
                            'dmg_balanced_topquality',
                            'dmg_balanced_consistency',
                            'dmg_groupbalanced_con',
                            'instance_topquality_visualresidual_energy_relative_square',
                            'instance_topquality_residual_consensus_relative_square',
                            'instance_topquality_visualprototype_relative_square',
                            'instance_topquality_visualprototype_running_relative_square',
                            'instance_topquality_visualprototype_running_projectedresidual_relative_square',
                            'instance_qualityweighted_visualprototype_running_relative_square',
                            'instance_topquality_visualprototype_running_transport_relative_square',
                            'instance_topquality_visualprototype_running_textplane_relative_square',
                            'instance_topquality_visualprototype_runningcurrent_relative_square',
                            'instance_topquality_visualprototype_runningcurrent_concentration_relative_square',
                            'instance_topquality_visualprototype_runningcurrent_bisector_relative_square',
                            'instance_topquality_visualprototype_runningcurrent_positive_relative_square',
                            'instance_topquality_visualprototype_runningcurrent_detachnorm_relative_square',
                            'instance_topquality_visualprototype_group_running_relative_square',
                            'instance_topquality_visualprototype_group_running_leaveoneout_relative_square',
                            'instance_topquality_visualprototype_pca_relative_square',
                            'instance_topquality_visualprototype_unique_relative_square',
                            'instance_topquality_visualprototype_conmatched_relative_square',
                            'instance_topquality_visualprototype_conmean_relative_square',
                            'instance_topquality_visualprototype_matchedpurified_relative_square',
                            'instance_topquality_visualprototype_nullspace_relative_square',
                            'instance_topquality_visualprototype_population_relative_square',
                            'instance_topquality_visualprototype_classmean_relative_square',
                            'instance_topquality_visualprototype_classmean_calibrated_relative_square',
                            'instance_topquality_visualprototype_leaveoneout_relative_square',
                            'instance_topquality_visualresidual_classmean_relative_square',
                                'instance_topquality_visualresidual_detachnorm_relative_square',
                                'instance_topquality_visualresidual_matchedonly_relative_square',
                                'instance_topquality_uncertain_matched_relative_square'):
                        # Make the visual-side subtraction explicit before
                        # orthogonalization.  Although text residuals are
                        # already vehicle-orthogonal, normalizing this visual
                        # residual makes the IntraOrth geometry depend on the
                        # fine-detail component rather than the full vehicle
                        # feature norm.
                        if self.dosl_intraorth_mode in (
                                'instance_topquality_visualprototype_relative_square',
                                'instance_topquality_visualprototype_running_relative_square',
                                'instance_topquality_visualprototype_running_projectedresidual_relative_square',
                                'instance_qualityweighted_visualprototype_running_relative_square',
                                'instance_topquality_visualprototype_running_transport_relative_square',
                                'instance_topquality_visualprototype_running_textplane_relative_square',
                                'instance_topquality_visualprototype_runningcurrent_relative_square',
                                'instance_topquality_visualprototype_runningcurrent_concentration_relative_square',
                                'instance_topquality_visualprototype_runningcurrent_bisector_relative_square',
                                'instance_topquality_visualprototype_runningcurrent_positive_relative_square',
                                'instance_topquality_visualprototype_runningcurrent_detachnorm_relative_square',
                                'instance_topquality_visualprototype_group_running_relative_square',
                                'instance_topquality_visualprototype_group_running_leaveoneout_relative_square',
                                'instance_topquality_visualprototype_pca_relative_square',
                                'instance_topquality_visualprototype_unique_relative_square',
                                'instance_topquality_visualprototype_conmatched_relative_square',
                                'instance_topquality_visualprototype_conmean_relative_square',
                                'instance_topquality_visualprototype_matchedpurified_relative_square',
                                'instance_topquality_visualprototype_nullspace_relative_square',
                                'instance_topquality_visualprototype_population_relative_square',
                                'instance_topquality_visualprototype_classmean_relative_square',
                                'instance_topquality_visualprototype_classmean_calibrated_relative_square',
                                'instance_topquality_visualprototype_leaveoneout_relative_square'):
                            # The text projection is not yet a reliable
                            # visual common component early in one-epoch
                            # fine-tuning (its cosine can be nearly zero).
                            # Estimate that component directly from the
                            # best positive RoI of every *present coarse
                            # group*, balancing groups before averaging so
                            # cars cannot define the vehicle prototype alone.
                            # Detaching the prototype prevents the trivial
                            # solution in which all samples move the reference
                            # together.  The text side remains the original
                            # r_k=t_k-proj_vehicle(t_k) residual.
                            group_means = []
                            group_raw_means = []
                            for domain_id in y_instance.unique(sorted=True).tolist():
                                group_mean = f_instance[
                                    y_instance == int(domain_id)].mean(0)
                                group_raw_means.append(group_mean)
                                group_means.append(F.normalize(
                                    group_mean, dim=0, eps=1e-6))
                            group_prototypes = torch.stack(group_means)
                            if (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_pca_relative_square'):
                                # The unit group prototypes are observations
                                # of one latent vehicle direction plus
                                # group-specific deviations.  Their leading
                                # uncentred principal direction is a robust
                                # rank-one common estimator: unlike an
                                # arithmetic mean it does not let one
                                # atypical group rotate the subtraction axis
                                # linearly.  Rank one is intrinsic here, not
                                # an added hyperparameter.
                                _, _, vh = torch.linalg.svd(
                                    group_prototypes, full_matrices=False)
                                visual_common_vec = vh[0]
                                mean_direction = group_prototypes.mean(0)
                                sign = torch.where(
                                    (visual_common_vec * mean_direction).sum() < 0,
                                    visual_common_vec.new_tensor(-1.0),
                                    visual_common_vec.new_tensor(1.0))
                                visual_common = F.normalize(
                                    sign * visual_common_vec, dim=0,
                                    eps=1e-6).detach().unsqueeze(0).expand_as(
                                        f_instance)
                            elif (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_group_running_relative_square'):
                                # Accumulate each coarse group's visual centre
                                # independently, then give every observed
                                # group exactly one vote.  In contrast to a
                                # batch-wise running mean, a frequently
                                # occurring car group cannot become the
                                # definition of vehicle commonality merely by
                                # appearing more often in the loader.
                                present_ids = y_instance.unique(sorted=True)
                                with torch.no_grad():
                                    for proto_idx, domain_id in enumerate(
                                            present_ids.tolist()):
                                        self.intraorth_group_proto_sum[domain_id].add_(
                                            group_prototypes[proto_idx].detach())
                                        self.intraorth_group_proto_count[domain_id].add_(1.0)
                                    observed = self.intraorth_group_proto_count > 0
                                    running_groups = F.normalize(
                                        self.intraorth_group_proto_sum[observed] /
                                        self.intraorth_group_proto_count[observed].unsqueeze(-1),
                                        dim=-1, eps=1e-6)
                                    running_common = F.normalize(
                                        running_groups.mean(0), dim=0,
                                        eps=1e-6)
                                visual_common = running_common.unsqueeze(0).expand_as(
                                    f_instance)
                                losses['intraorth_visual_proto_count'] = (
                                    self.intraorth_group_proto_count.sum().detach())
                            elif (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_group_running_leaveoneout_relative_square'):
                                # For an object of group k, its own prototype
                                # must not define the component called
                                # ``vehicle common``: otherwise subtracting
                                # that component can hide exactly the k-th
                                # subtype leakage that GT-matched IntraOrth is
                                # supposed to remove.  Maintain the same
                                # unweighted, historical group centres as the
                                # group-running variant, but form p_{-k} from
                                # every observed group except k.  Current
                                # sibling-group observations are valid common
                                # evidence; the current k observation is not.
                                present_ids = y_instance.unique(sorted=True)
                                with torch.no_grad():
                                    for proto_idx, domain_id in enumerate(
                                            present_ids.tolist()):
                                        self.intraorth_group_proto_sum[domain_id].add_(
                                            group_prototypes[proto_idx].detach())
                                        self.intraorth_group_proto_count[domain_id].add_(1.0)
                                    observed = self.intraorth_group_proto_count > 0
                                    running_groups = F.normalize(
                                        self.intraorth_group_proto_sum[observed] /
                                        self.intraorth_group_proto_count[observed].unsqueeze(-1),
                                        dim=-1, eps=1e-6)
                                    observed_ids = torch.nonzero(
                                        observed, as_tuple=False).squeeze(-1)
                                    common_values = []
                                    for domain_id in y_instance.tolist():
                                        sibling_mask = observed_ids != int(domain_id)
                                        if sibling_mask.any():
                                            common_values.append(F.normalize(
                                                running_groups[sibling_mask].mean(0),
                                                dim=0, eps=1e-6))
                                        else:
                                            # A batch containing only the
                                            # first-ever group has no
                                            # cross-group evidence.  Retain a
                                            # finite detached fallback rather
                                            # than inventing a direction.
                                            common_values.append(F.normalize(
                                                running_groups.mean(0), dim=0,
                                                eps=1e-6))
                                visual_common = torch.stack(common_values).detach()
                                losses['intraorth_visual_proto_count'] = (
                                    self.intraorth_group_proto_count.sum().detach())
                            elif (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_runningcurrent_relative_square'):
                                # Same parameter-free cumulative estimator as
                                # the running variant, but include the current
                                # batch before using it.  This avoids a stale
                                # reference while the LoRA-adapted visual
                                # representation is changing during the sole
                                # fine-tuning epoch.
                                batch_common = F.normalize(
                                    group_prototypes.mean(0), dim=0,
                                    eps=1e-6).detach()
                                with torch.no_grad():
                                    self.intraorth_visual_proto_sum.add_(batch_common)
                                    self.intraorth_visual_proto_count.add_(1.0)
                                    running_common = F.normalize(
                                        self.intraorth_visual_proto_sum /
                                        self.intraorth_visual_proto_count,
                                        dim=0, eps=1e-6)
                                visual_common = running_common.unsqueeze(0).expand_as(
                                    f_instance)
                                losses['intraorth_visual_proto_count'] = (
                                    self.intraorth_visual_proto_count.detach())
                            elif (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_runningcurrent_concentration_relative_square'):
                                # Keep one vote per coarse group, while
                                # retaining the norm of each group's mean as
                                # its parameter-free concentration statistic.
                                # A group whose clean RoIs disagree strongly
                                # is a noisier estimator of vehicle-common
                                # content, so it should rotate the subtraction
                                # axis less than a coherent group.  The same
                                # cumulative, detached estimator is retained;
                                # no loss coefficient or temperature changes.
                                batch_common = F.normalize(
                                    torch.stack(group_raw_means).mean(0),
                                    dim=0, eps=1e-6).detach()
                                with torch.no_grad():
                                    self.intraorth_visual_proto_sum.add_(batch_common)
                                    self.intraorth_visual_proto_count.add_(1.0)
                                    running_common = F.normalize(
                                        self.intraorth_visual_proto_sum /
                                        self.intraorth_visual_proto_count,
                                        dim=0, eps=1e-6)
                                visual_common = running_common.unsqueeze(0).expand_as(
                                    f_instance)
                                losses['intraorth_visual_proto_count'] = (
                                    self.intraorth_visual_proto_count.detach())
                            elif (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_runningcurrent_bisector_relative_square'):
                                # The visual prototype and frozen vehicle text
                                # anchor describe the same common factor in
                                # different coordinates.  Use their
                                # normalized bisector as a parameter-free
                                # subtraction direction, then apply the
                                # unchanged GT-residual IntraOrth penalty.
                                batch_common = F.normalize(
                                    group_prototypes.mean(0), dim=0,
                                    eps=1e-6).detach()
                                with torch.no_grad():
                                    self.intraorth_visual_proto_sum.add_(batch_common)
                                    self.intraorth_visual_proto_count.add_(1.0)
                                    running_common = F.normalize(
                                        self.intraorth_visual_proto_sum /
                                        self.intraorth_visual_proto_count,
                                        dim=0, eps=1e-6)
                                visual_common = F.normalize(
                                    running_common + f_s, dim=0,
                                    eps=1e-6).unsqueeze(0).expand_as(f_instance)
                                losses['intraorth_visual_proto_count'] = (
                                    self.intraorth_visual_proto_count.detach())
                            elif (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_runningcurrent_positive_relative_square'):
                                # A negative projection would add the common
                                # prototype back.  Clamp only this coefficient
                                # to keep the operation a true subtraction;
                                # no threshold or loss weight is introduced.
                                batch_common = F.normalize(
                                    group_prototypes.mean(0), dim=0,
                                    eps=1e-6).detach()
                                with torch.no_grad():
                                    self.intraorth_visual_proto_sum.add_(batch_common)
                                    self.intraorth_visual_proto_count.add_(1.0)
                                    running_common = F.normalize(
                                        self.intraorth_visual_proto_sum /
                                        self.intraorth_visual_proto_count,
                                        dim=0, eps=1e-6)
                                visual_common = running_common.unsqueeze(0).expand_as(
                                    f_instance)
                                losses['intraorth_visual_proto_count'] = (
                                    self.intraorth_visual_proto_count.detach())
                            elif (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_runningcurrent_detachnorm_relative_square'):
                                # Running visual common prototype plus the
                                # detach-norm residual parameterization.  The
                                # denominator is treated as a diagnostic scale
                                # only, so small residuals are not converted
                                # into a different direction by backprop.
                                batch_common = F.normalize(
                                    group_prototypes.mean(0), dim=0,
                                    eps=1e-6).detach()
                                with torch.no_grad():
                                    self.intraorth_visual_proto_sum.add_(batch_common)
                                    self.intraorth_visual_proto_count.add_(1.0)
                                    running_common = F.normalize(
                                        self.intraorth_visual_proto_sum /
                                        self.intraorth_visual_proto_count,
                                        dim=0, eps=1e-6)
                                visual_common = running_common.unsqueeze(0).expand_as(
                                    f_instance)
                                losses['intraorth_visual_proto_count'] = (
                                    self.intraorth_visual_proto_count.detach())
                            elif (self.dosl_intraorth_mode in (
                                    'instance_topquality_visualprototype_running_relative_square',
                                    'instance_topquality_visualprototype_running_projectedresidual_relative_square',
                                    'instance_qualityweighted_visualprototype_running_relative_square')):
                                # Batch prototypes contain only the 2--4
                                # coarse groups present in that batch.  Their
                                # direction is therefore a noisy estimator of
                                # vehicle commonality.  Use the exact
                                # cumulative mean of prior balanced batch
                                # prototypes as a detached reference; this
                                # adds no tunable decay and cannot provide a
                                # gradient escape route.
                                batch_common = F.normalize(
                                    group_prototypes.mean(0), dim=0,
                                    eps=1e-6).detach()
                                with torch.no_grad():
                                    if self.intraorth_visual_proto_count.item() > 0:
                                        running_common = F.normalize(
                                            self.intraorth_visual_proto_sum /
                                            self.intraorth_visual_proto_count,
                                            dim=0, eps=1e-6)
                                    else:
                                        running_common = batch_common
                                    self.intraorth_visual_proto_sum.add_(batch_common)
                                    self.intraorth_visual_proto_count.add_(1.0)
                                visual_common = running_common.unsqueeze(0).expand_as(
                                    f_instance)
                                losses['intraorth_visual_proto_count'] = (
                                    self.intraorth_visual_proto_count.detach())
                            elif (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_running_transport_relative_square'):
                                # Preserve the best detached historical visual
                                # prototype estimator.  The transport itself
                                # is applied below; keeping estimation and
                                # coordinate calibration separate prevents an
                                # additional trainable adaptor from absorbing
                                # subtype evidence.
                                batch_common = F.normalize(
                                    group_prototypes.mean(0), dim=0,
                                    eps=1e-6).detach()
                                with torch.no_grad():
                                    if self.intraorth_visual_proto_count.item() > 0:
                                        running_common = F.normalize(
                                            self.intraorth_visual_proto_sum /
                                            self.intraorth_visual_proto_count,
                                            dim=0, eps=1e-6)
                                    else:
                                        running_common = batch_common
                                    self.intraorth_visual_proto_sum.add_(batch_common)
                                    self.intraorth_visual_proto_count.add_(1.0)
                                visual_common = running_common.unsqueeze(0).expand_as(
                                    f_instance)
                                losses['intraorth_visual_proto_count'] = (
                                    self.intraorth_visual_proto_count.detach())
                            elif (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_running_textplane_relative_square'):
                                # The visual common prototype and frozen
                                # ``vehicle`` text anchor are complementary
                                # observations of the same shared factor.
                                # Keep the exact, detached running visual
                                # prototype used by the best one-dimensional
                                # variant; the text direction is added only
                                # as its Gram--Schmidt complement below.
                                # Thus no learned adapter, decay, or loss
                                # weight is introduced.
                                batch_common = F.normalize(
                                    group_prototypes.mean(0), dim=0,
                                    eps=1e-6).detach()
                                with torch.no_grad():
                                    if self.intraorth_visual_proto_count.item() > 0:
                                        running_common = F.normalize(
                                            self.intraorth_visual_proto_sum /
                                            self.intraorth_visual_proto_count,
                                            dim=0, eps=1e-6)
                                    else:
                                        running_common = batch_common
                                    self.intraorth_visual_proto_sum.add_(batch_common)
                                    self.intraorth_visual_proto_count.add_(1.0)
                                visual_common = running_common.unsqueeze(0).expand_as(
                                    f_instance)
                                losses['intraorth_visual_proto_count'] = (
                                    self.intraorth_visual_proto_count.detach())
                            elif (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_matchedpurified_relative_square'):
                                # The common prototype for group k should not
                                # contain k's own GT residual, but removing
                                # *every* residual from it is unnecessarily
                                # destructive: another group's visual detail
                                # may be a useful description of an unseen
                                # vehicle.  Remove only the matched residual
                                # from each group prototype, then form the
                                # same balanced vehicle centre as the best
                                # configuration.
                                present_ids = y_instance.unique(sorted=True)
                                present_residual = F.normalize(
                                    raw[present_ids], dim=-1, eps=1e-6)
                                purified_group_prototypes = group_prototypes - (
                                    group_prototypes * present_residual
                                ).sum(dim=-1, keepdim=True) * present_residual
                                purified_group_prototypes = F.normalize(
                                    purified_group_prototypes, dim=-1,
                                    eps=1e-6)
                                visual_common = F.normalize(
                                    purified_group_prototypes.mean(0), dim=0,
                                    eps=1e-6).detach().unsqueeze(0).expand_as(
                                        f_instance)
                                losses['intraorth_visual_common_residual_leak'] = (
                                    (purified_group_prototypes * present_residual).sum(
                                        dim=-1).abs().mean().detach())
                            elif (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_nullspace_relative_square'):
                                # A visual prototype is a valid vehicle-common
                                # direction only when it does not itself carry
                                # any known fine-text residual.  Project every
                                # balanced group prototype into the nullspace
                                # of the complete residual-text subspace
                                # before averaging.  This is a fixed geometric
                                # conditioner (no trainable escape path and no
                                # new loss coefficient), so the subsequent
                                # subtraction/GT-matched IntraOrth has the intended
                                # common-versus-specific interpretation.
                                residual_basis = torch.linalg.qr(
                                    F.normalize(raw, dim=-1, eps=1e-6).t(),
                                    mode='reduced').Q.t()
                                pure_group_prototypes = group_prototypes - (
                                    group_prototypes @ residual_basis.t()
                                ) @ residual_basis
                                visual_common = F.normalize(
                                    pure_group_prototypes.mean(0), dim=0,
                                    eps=1e-6).detach().unsqueeze(0).expand_as(
                                        f_instance)
                                losses['intraorth_visual_common_residual_leak'] = (
                                    (visual_common @ residual_basis.t()).abs().mean().detach())
                            elif (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_population_relative_square'):
                                # Estimate the common direction from every
                                # clean positive directly.  Unlike the
                                # group-balanced prototype, this is the
                                # empirical vehicle centre of the training
                                # distribution, so rare groups do not add
                                # high-variance rotations to the direction
                                # removed from every object.
                                visual_common = F.normalize(
                                    f_instance.mean(0), dim=0,
                                    eps=1e-6).detach().unsqueeze(0).expand_as(
                                        f_instance)
                            elif (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_leaveoneout_relative_square' and
                                    group_prototypes.size(0) > 1):
                                # For a group k, define commonality only from
                                # the other observed groups.  Including k's
                                # own prototype leaks its subtype signature
                                # into the component being subtracted.
                                present_ids = y_instance.unique(sorted=True)
                                lookup = torch.stack([
                                    torch.nonzero(present_ids == label,
                                                  as_tuple=False).squeeze(0)
                                    for label in y_instance])
                                total = group_prototypes.sum(0, keepdim=True)
                                visual_common = F.normalize(
                                    (total - group_prototypes[lookup]) /
                                    float(group_prototypes.size(0) - 1),
                                    dim=-1, eps=1e-6).detach()
                            else:
                                visual_common = F.normalize(
                                    group_prototypes.mean(0), dim=0,
                                    eps=1e-6).detach().unsqueeze(0).expand_as(f_instance)
                            if (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_running_transport_relative_square'):
                                # Visual p and text t_vehicle can occupy
                                # different directions even though both denote
                                # the vehicle-common factor.  The unique
                                # parameter-free Householder reflection H
                                # maps p exactly onto t_vehicle while
                                # preserving every norm and angle in the
                                # visual space.  IntraOrth therefore performs its
                                # original subtract-and-orthogonalize
                                # operation in a common vehicle coordinate
                                # system, rather than deleting an additional
                                # text direction or learning an adapter.
                                reflector = visual_common[0] - f_s
                                reflector_norm = reflector.norm()
                                if reflector_norm.detach().item() > 1e-6:
                                    reflector = reflector / reflector_norm
                                    transported = f_instance - 2.0 * (
                                        f_instance * reflector.unsqueeze(0)
                                    ).sum(dim=-1, keepdim=True) * reflector.unsqueeze(0)
                                else:
                                    transported = f_instance
                                visual_residual = transported - (
                                    transported * f_s.unsqueeze(0)
                                ).sum(dim=-1, keepdim=True) * f_s.unsqueeze(0)
                                losses['intraorth_transport_common_text_sim'] = (
                                    (visual_common[0] * f_s).sum().detach())
                            else:
                                projection = (f_instance * visual_common).sum(
                                    dim=-1, keepdim=True)
                                if (self.dosl_intraorth_mode ==
                                        'instance_topquality_visualprototype_runningcurrent_positive_relative_square'):
                                    projection = projection.clamp_min(0.0)
                                visual_residual = f_instance - projection * visual_common
                            if (self.dosl_intraorth_mode ==
                                    'instance_topquality_visualprototype_running_textplane_relative_square'):
                                # Remove the second, text-defined common
                                # direction only after orthogonalising it
                                # against the visual prototype.  Sequential
                                # projection is exactly the projection onto
                                # span(p_visual, t_vehicle), while avoiding
                                # an unstable matrix inverse for nearly
                                # parallel directions.
                                text_complement = f_s - (
                                    f_s * visual_common[0]).sum() * visual_common[0]
                                complement_norm = text_complement.norm().clamp_min(1e-6)
                                text_complement = text_complement / complement_norm
                                visual_residual = visual_residual - (
                                    visual_residual * text_complement.unsqueeze(0)
                                ).sum(dim=-1, keepdim=True) * text_complement.unsqueeze(0)
                                losses['intraorth_textplane_complement_norm'] = (
                                    complement_norm.detach())
                            losses['intraorth_visual_common_text_sim'] = (
                                visual_common * f_s).sum(dim=-1).mean().detach()
                        else:
                            visual_residual = f_instance - (
                                f_instance * f_s.unsqueeze(0)).sum(
                                    dim=-1, keepdim=True) * f_s.unsqueeze(0)
                        if (self.dosl_intraorth_mode in (
                                'instance_topquality_visualresidual_detachnorm_relative_square',
                                'instance_topquality_visualprototype_runningcurrent_detachnorm_relative_square')):
                            # Keep the baseline's unit-direction value, but
                            # detach its denominator.  IntraOrth then suppresses
                            # the matched fine residual directly instead of
                            # only rotating a fixed-length visual residual;
                            # strongly vehicle-aligned RoIs can retain a
                            # naturally small non-common component.
                            f_instance = visual_residual / visual_residual.norm(
                                dim=-1, keepdim=True).detach().clamp_min(1e-6)
                        elif self.dosl_intraorth_mode in (
                                'instance_topquality_visualresidual_energy_relative_square',
                                'instance_topquality_residual_consensus_relative_square',
                                'instance_topquality_visualprototype_relative_square',
                                'instance_topquality_visualprototype_running_relative_square',
                                'instance_topquality_visualprototype_running_projectedresidual_relative_square',
                                'instance_qualityweighted_visualprototype_running_relative_square',
                                'instance_topquality_visualprototype_running_transport_relative_square',
                                'instance_topquality_visualprototype_running_textplane_relative_square',
                                'instance_topquality_visualprototype_runningcurrent_relative_square',
                                'instance_topquality_visualprototype_runningcurrent_concentration_relative_square',
                                'instance_topquality_visualprototype_runningcurrent_bisector_relative_square',
                                'instance_topquality_visualprototype_group_running_relative_square',
                                'instance_topquality_visualprototype_group_running_leaveoneout_relative_square',
                                'instance_topquality_visualprototype_pca_relative_square',
                                'instance_topquality_visualprototype_unique_relative_square',
                                'instance_topquality_visualprototype_conmatched_relative_square',
                                'instance_topquality_visualprototype_conmean_relative_square',
                                'instance_topquality_visualprototype_matchedpurified_relative_square',
                                'instance_topquality_visualprototype_nullspace_relative_square',
                                'instance_topquality_visualprototype_population_relative_square',
                                'instance_topquality_visualprototype_leaveoneout_relative_square'):
                            # Do not turn a near-zero non-common component
                            # into a unit vector.  The squared projection of
                            # this *raw, vehicle-subtracted* residual is the
                            # desired energy: a RoI that is already explained
                            # by vehicle commonality receives little IntraOrth
                            # gradient, while true class-specific leakage is
                            # still driven to be orthogonal to its GT text
                            # residual.
                            f_instance = visual_residual
                        else:
                            f_instance = F.normalize(visual_residual, dim=-1,
                                                     eps=1e-6)
                        losses['intraorth_visual_residual_norm'] = visual_residual.norm(
                            dim=-1).mean().detach()
                    if (self.dosl_intraorth_mode ==
                            'instance_topquality_residual_consensus_relative_square'):
                        # Residual-consensus IntraOrth: do not force every known
                        # class projection to zero.  A zero target erases
                        # shape/texture that the detector may need for seen
                        # classes.  Instead, retain the residual component
                        # shared by the observed vehicle groups and remove
                        # only the class-dependent offset.
                        #
                        # ``f_instance`` is the raw vehicle-subtracted
                        # visual residual (the mode is included in the
                        # energy branch above), and ``raw[y_instance]`` is
                        # the true GT fine-class text residual.  Thus this
                        # objective never acts on the vehicle axis or on
                        # proposal/background features.
                        projection = (f_instance * (raw[y_instance] / rms)
                                      ).sum(dim=-1)
                        current_ids = y_instance.unique(sorted=True)
                        class_means = []
                        class_ids = []
                        for domain_id in current_ids.tolist():
                            class_means.append(projection[
                                y_instance == int(domain_id)].mean())
                            class_ids.append(int(domain_id))

                        # Form a leave-one-class-out consensus target.  Use
                        # current classes when available and fall back to the
                        # detached cumulative estimates when a small batch
                        # contains only one class.  This keeps the loss alive
                        # without making its scale depend on class count.
                        prior_sum = self.intraorth_residual_proj_sum.to(
                            projection.device)
                        prior_count = self.intraorth_residual_proj_count.to(
                            projection.device)
                        mean_by_id = {
                            int(k): v for k, v in zip(class_ids, class_means)}
                        terms = []
                        targets = []
                        for domain_id, mean_value in zip(class_ids,
                                                         class_means):
                            other_ids = [k for k in class_ids if k != domain_id]
                            if other_ids:
                                target = torch.stack([
                                    mean_by_id[k] for k in other_ids]).mean()
                            else:
                                other_mask = ((prior_count > 0) &
                                              (torch.arange(
                                                  prior_count.numel(),
                                                  device=projection.device) !=
                                               int(domain_id)))
                                if other_mask.any():
                                    target = (prior_sum[other_mask] /
                                              prior_count[other_mask].clamp_min(
                                                  1.0)).mean().detach()
                                else:
                                    continue
                            terms.append((mean_value - target.detach()).pow(2))
                            targets.append(target.detach())
                        if terms:
                            loss_intraorth = torch.stack(terms).mean()
                            losses['intraorth_consensus_active'] = projection.new_tensor(
                                float(len(terms)))
                            losses['intraorth_consensus_spread'] = torch.stack(
                                [m.detach() for m in class_means]).std(
                                    unbiased=False)
                        else:
                            loss_intraorth = projection.sum() * 0.0
                            losses['intraorth_consensus_active'] = projection.new_zeros(())
                        # Update after constructing the target so the current
                        # class cannot trivially explain its own penalty.
                        with torch.no_grad():
                            for domain_id, mean_value in zip(class_ids,
                                                             class_means):
                                self.intraorth_residual_proj_sum[domain_id].add_(
                                    mean_value.detach())
                                self.intraorth_residual_proj_count[domain_id].add_(1.0)
                        losses['intraorth_consensus_history_classes'] = (
                            (self.intraorth_residual_proj_count > 0).sum().to(
                                projection.dtype).detach())
                    elif (self.dosl_intraorth_mode ==
                            'instance_topquality_proximal_relative'):
                        # Project each clean object feature onto the nullspace
                        # of its own text residual, then use the angular
                        # distance to that closest feasible point.  Unlike a
                        # plain squared dot product this is a proximal
                        # orthogonality objective: large residual leakage is
                        # increasingly expensive, while the raw residual norm
                        # preserves the car/SUV-versus-truck semantic scale.
                        direction = F.normalize(raw[y_instance], dim=-1,
                                                eps=1e-6)
                        f_projected = F.normalize(
                            f_instance - (f_instance * direction).sum(
                                dim=-1, keepdim=True) * direction,
                            dim=-1, eps=1e-6)
                        energy = raw[y_instance].pow(2).sum(dim=-1) / rms.pow(2)
                        loss_intraorth = ((1.0 - (f_instance * f_projected).sum(
                            dim=-1)) * energy).mean()
                    else:
                        if (self.dosl_intraorth_mode ==
                                'instance_topquality_visualprototype_unique_relative_square'):
                            # A direct r_k penalty also suppresses the part of
                            # r_k shared by several known vehicle groups.
                            # That shared part is precisely the evidence most
                            # likely to transfer to an unseen vehicle.  Keep
                            # only the component of each GT residual outside
                            # the span of all other residuals, then apply the
                            # same visual-common subtraction and squared
                            # matched orthogonality as the base method.
                            unique_terms = []
                            for domain_id in range(raw.size(0)):
                                keep = torch.ones(raw.size(0), dtype=torch.bool,
                                                  device=raw.device)
                                keep[domain_id] = False
                                others = raw[keep]
                                if others.numel() == 0:
                                    unique_terms.append(raw[domain_id])
                                else:
                                    basis = torch.linalg.qr(
                                        others.t(), mode='reduced').Q
                                    own = raw[domain_id]
                                    unique_terms.append(
                                        own - (own @ basis) @ basis.t())
                            intraorth_residual = torch.stack(unique_terms)
                            rms = intraorth_residual.pow(2).sum(
                                dim=-1).mean().sqrt().clamp_min(1e-6)
                            losses['intraorth_unique_rms'] = rms.detach()
                        elif (self.dosl_intraorth_mode ==
                              'instance_topquality_visualprototype_running_projectedresidual_relative_square'):
                            # f_instance is already in p's nullspace after
                            # explicit visual-common subtraction.  Calibrate
                            # the fixed IntraOrth coefficient by the RMS of the
                            # matching residual components that remain
                            # observable in precisely that nullspace.
                            intraorth_residual = raw - (
                                raw * visual_common[0].unsqueeze(0)
                            ).sum(dim=-1, keepdim=True) * visual_common[0].unsqueeze(0)
                            rms = intraorth_residual.pow(2).sum(
                                dim=-1).mean().sqrt().clamp_min(1e-6)
                            losses['intraorth_projected_residual_rms'] = rms.detach()
                        else:
                            intraorth_residual = raw
                        projection = (f_instance * (intraorth_residual[y_instance] / rms)).sum(dim=-1)
                        if (self.dosl_intraorth_mode ==
                                'instance_topquality_groupbalanced_relative_square'):
                            # Equalize coarse groups at the object level.  A
                            # batch with many cars but one truck must not make
                            # the vehicle-common subspace a car-only notion.
                            # This changes aggregation, not the residual,
                            # coefficient, proposal selection, or labels.
                            group_terms = []
                            for domain_id in y_instance.unique(sorted=True).tolist():
                                group_terms.append(projection[
                                    y_instance == int(domain_id)].pow(2).mean())
                            loss_intraorth = torch.stack(group_terms).mean()
                        elif (self.dosl_intraorth_mode ==
                              'instance_topquality_visualresidual_classmean_relative_square'):
                            # Each clean positive is paired only with its own
                            # GT residual.  Aggregate those signed matched
                            # projections within a class before squaring: IntraOrth
                            # removes the class semantic centre, while leaving
                            # useful per-object appearance variation free.
                            class_terms = []
                            for domain_id in y_instance.unique(sorted=True).tolist():
                                class_terms.append(projection[
                                    y_instance == int(domain_id)].mean().pow(2))
                            loss_intraorth = torch.stack(class_terms).mean()
                        elif (self.dosl_intraorth_mode ==
                              'instance_topquality_visualprototype_classmean_relative_square'):
                            # The visual-common subtraction has already
                            # removed shared vehicle content.  Average the
                            # remaining matched residual projection within a
                            # GT group before squaring: eliminate systematic
                            # group leakage, but keep per-object variation
                            # needed for localisation and unseen appearance.
                            class_terms = []
                            for domain_id in y_instance.unique(sorted=True).tolist():
                                class_terms.append(projection[
                                    y_instance == int(domain_id)].mean().pow(2))
                            loss_intraorth = torch.stack(class_terms).mean()
                        elif (self.dosl_intraorth_mode ==
                              'instance_topquality_visualprototype_classmean_calibrated_relative_square'):
                            class_terms = []
                            for domain_id in y_instance.unique(sorted=True).tolist():
                                class_terms.append(projection[
                                    y_instance == int(domain_id)].mean().pow(2))
                            class_energy = torch.stack(class_terms).mean()
                            object_energy = projection.pow(2).mean()
                            # Preserve the class-mean orthogonality gradient,
                            # but calibrate its scale to the original
                            # per-object squared objective with stop-gradient
                            # energy ratio.  No loss coefficient is changed.
                            loss_intraorth = class_energy * (
                                object_energy.detach() /
                                class_energy.detach().clamp_min(1e-6))
                            losses['intraorth_object_energy'] = object_energy.detach()
                            losses['intraorth_class_energy'] = class_energy.detach()
                        elif (self.dosl_intraorth_mode in (
                                'instance_topquality_visualresidual_matchedonly_relative_square',
                                'instance_topquality_uncertain_matched_relative_square')):
                            # The GT still determines the *only* residual a
                            # positive object can see.  Suppress it only when
                            # the frozen text geometry itself recognises that
                            # object's grouped fine class, avoiding an IntraOrth
                            # update from ambiguous or atypical observations.
                            text_pred = (f_instance @ domain.t()).argmax(dim=-1)
                            semantic_match = text_pred == y_instance
                            losses['intraorth_semantic_match_count'] = semantic_match.float().sum().detach()
                            if semantic_match.any():
                                if (self.dosl_intraorth_mode ==
                                        'instance_topquality_uncertain_matched_relative_square'):
                                    probs = F.softmax(
                                        f_instance @ domain.t() /
                                        max(self.ood_temperature, 1e-6), dim=-1)
                                    uncertainty = 1.0 - probs.gather(
                                        1, y_instance.unsqueeze(1)).squeeze(1)
                                    weights = uncertainty.detach() * semantic_match.float()
                                    loss_intraorth = (weights * projection.pow(2)).sum() / weights.sum().clamp_min(1e-6)
                                    losses['intraorth_uncertainty_weight'] = weights.mean().detach()
                                else:
                                    loss_intraorth = projection[semantic_match].pow(2).mean()
                            else:
                                loss_intraorth = projection.sum() * 0.0
                        else:
                            loss_intraorth = projection.pow(2).mean()
                    losses['intraorth_instance_count'] = torch.tensor(float(f_instance.size(0)), device=con_embedding.device)
                    losses['intraorth_residual_rms'] = rms.detach()
                    class_count = int(y_instance.unique().numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_qualityweighted_relative_square' and
                      assigned_instances is not None and
                      assigned_quality is not None):
                    # Object-aware matched IntraOrth without a hard proposal
                    # selection: use each positive RoI's assignment IoU as
                    # its normalized contribution to the GT-object centre.
                    # The geometry remains one matched residual per object;
                    # this only suppresses partial/background positives more
                    # smoothly than an unweighted mean, with no threshold or
                    # extra loss coefficient.
                    instance_ids = assigned_instances[valid]
                    f_valid = intraorth_source[valid]
                    q_valid = assigned_quality[valid]
                    values, domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        weights = q_valid[mask]
                        weights = weights / weights.sum().clamp_min(1e-6)
                        values.append((weights.unsqueeze(-1) * f_valid[mask]).sum(dim=0))
                        domains.append(assigned_domains[valid][mask][0])
                    f_instance = F.normalize(torch.stack(values), dim=-1, eps=1e-6)
                    y_instance = torch.stack(domains)
                    raw = dosl_text_anchors.get(
                        'domain_residual_raw', domain_residual).to(f_common.device)
                    rms = raw.pow(2).sum(dim=-1).mean().sqrt().clamp_min(1e-6)
                    projection = (f_instance * (raw[y_instance] / rms)).sum(dim=-1)
                    loss_intraorth = projection.pow(2).mean()
                    losses['intraorth_instance_count'] = torch.tensor(
                        float(f_instance.size(0)), device=con_embedding.device)
                    losses['intraorth_residual_rms'] = rms.detach()
                    class_count = int(y_instance.unique().numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_matched_deviation_square' and
                      assigned_instances is not None):
                    # First remove vehicle-common text content, then remove
                    # the residual direction shared by all vehicle groups.
                    # IntraOrth is applied only to the remaining group-specific
                    # deviation.  This retains visual evidence common to
                    # car/van/truck/bus while suppressing the detail that
                    # distinguishes a known group from an unseen vehicle.
                    instance_ids = assigned_instances[valid]
                    f_valid = intraorth_source[valid]
                    instance_values, instance_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        instance_values.append(f_valid[mask].mean(dim=0))
                        instance_domains.append(
                            assigned_domains[valid][mask][0])
                    f_instance = F.normalize(torch.stack(instance_values),
                                             dim=-1, eps=1e-6)
                    y_instance = torch.stack(instance_domains)
                    raw_residual = dosl_text_anchors.get(
                        'domain_residual_raw', domain_residual)
                    raw_residual = raw_residual.to(f_common.device)
                    shared = F.normalize(raw_residual.mean(dim=0), dim=0,
                                         eps=1e-6)
                    deviation = raw_residual - (
                        raw_residual * shared.unsqueeze(0)).sum(
                            dim=-1, keepdim=True) * shared.unsqueeze(0)
                    deviation_rms = deviation.pow(2).sum(
                        dim=-1).mean().sqrt().clamp_min(1e-6)
                    instance_residual = deviation[y_instance] / deviation_rms
                    projection = (f_instance * instance_residual).sum(dim=-1)
                    loss_intraorth = projection.pow(2).mean()
                    losses['intraorth_instance_count'] = torch.tensor(
                        float(f_instance.size(0)), device=con_embedding.device)
                    losses['intraorth_deviation_rms'] = deviation_rms.detach()
                    class_count = int(y_instance.unique().numel())
                elif (self.dosl_intraorth_mode ==
                      'instance_matched_unique_square' and
                      assigned_instances is not None):
                    # Retain only the text-residual component unique to each
                    # known vehicle group.  For group k, subtract the
                    # projection of r_k onto the span of all r_j, j != k.
                    # Orthogonalizing this direction removes evidence that
                    # distinguishes a seen group, while preserving vehicle
                    # evidence that is shared with one or more other groups.
                    instance_ids = assigned_instances[valid]
                    f_valid = intraorth_source[valid]
                    instance_values, instance_domains = [], []
                    for instance_id in instance_ids.unique(sorted=True).tolist():
                        mask = instance_ids == int(instance_id)
                        instance_values.append(f_valid[mask].mean(dim=0))
                        instance_domains.append(
                            assigned_domains[valid][mask][0])
                    f_instance = F.normalize(torch.stack(instance_values),
                                             dim=-1, eps=1e-6)
                    y_instance = torch.stack(instance_domains)
                    raw_residual = dosl_text_anchors.get(
                        'domain_residual_raw', domain_residual)
                    raw_residual = raw_residual.to(f_common.device)
                    unique_terms = []
                    for domain_id in range(raw_residual.size(0)):
                        keep = torch.ones(raw_residual.size(0),
                                          dtype=torch.bool,
                                          device=raw_residual.device)
                        keep[domain_id] = False
                        others = raw_residual[keep]
                        if others.numel() == 0:
                            unique_terms.append(raw_residual[domain_id])
                            continue
                        basis = torch.linalg.qr(others.t(), mode='reduced').Q
                        own = raw_residual[domain_id]
                        unique_terms.append(
                            own - (own @ basis) @ basis.t())
                    unique_residual = torch.stack(unique_terms)
                    unique_rms = unique_residual.pow(2).sum(
                        dim=-1).mean().sqrt().clamp_min(1e-6)
                    instance_residual = unique_residual[y_instance] / unique_rms
                    projection = (f_instance * instance_residual).sum(dim=-1)
                    loss_intraorth = projection.pow(2).mean()
                    losses['intraorth_instance_count'] = torch.tensor(
                        float(f_instance.size(0)), device=con_embedding.device)
                    losses['intraorth_unique_rms'] = unique_rms.detach()
                    class_count = int(y_instance.unique().numel())
                elif self.dosl_intraorth_mode == 'classmean_exact':
                    # Exact signed DoSL objective (Eq. 6): average the
                    # projection within each labelled fine class, then sum
                    # those signed means.  No abs, square, ReLU, or margin is
                    # introduced.  The vehicle consistency term bounds the
                    # otherwise unbounded tendency toward negative residual
                    # projections.
                    class_means = []
                    for domain_id in assigned_domains[valid].unique().tolist():
                        class_mask = assigned_domains[valid] == int(domain_id)
                        class_means.append(matched_sim[class_mask].mean())
                    loss_intraorth = torch.stack(class_means).mean()
                    class_count = len(class_means)
                elif self.dosl_intraorth_mode == 'classmean_square':
                    # Stable symmetric orthogonality: aggregate proposals by
                    # GT fine class first, then square the class mean. This
                    # avoids a single noisy proposal dominating the gradient
                    # while still driving the residual projection to zero.
                    class_means = []
                    for domain_id in assigned_domains[valid].unique().tolist():
                        class_mask = assigned_domains[valid] == int(domain_id)
                        class_means.append(matched_sim[class_mask].mean())
                    loss_intraorth = torch.stack(class_means).pow(2).mean()
                    class_count = len(class_means)
                else:
                    class_terms = []
                    for domain_id in assigned_domains[valid].unique().tolist():
                        class_mask = assigned_domains[valid] == int(domain_id)
                        # Symmetric orthogonality penalty: both positive and
                        # negative projections are penalized.
                        class_terms.append(matched_sim[class_mask].pow(2).mean())
                    # Average class means to keep scale independent of class
                    # frequency in the current batch.
                    loss_intraorth = torch.stack(class_terms).mean()
                    class_count = len(class_terms)
                losses['intraorth_valid_count'] = valid.sum().detach().float()
                losses['intraorth_class_count'] = torch.tensor(
                    float(class_count), device=con_embedding.device)
                losses['intraorth_abs_mean'] = matched_sim.abs().mean().detach()
            else:
                loss_intraorth = con_embedding.sum() * 0.0
        else:
            loss_intraorth = con_embedding.sum() * 0.0

        if image_mode:
            # The generic per-RoI code above is intentionally bypassed for
            # image-level DoSL. Recompute the two objectives from the image
            # aggregates so they cannot be overwritten by the diagnostics
            # path; this is the same frozen-ROI mean used above.
            image_common, image_residual = [], []
            for image_id in assigned_image_ids.unique(sorted=True).tolist():
                mask = assigned_image_ids == int(image_id)
                image_common.append(f_common[mask].mean(dim=0))
                image_residual.append(domain_residual[assigned_domains[mask]].mean(dim=0))
            image_common = F.normalize(torch.stack(image_common), dim=-1, eps=1e-6)
            image_residual = F.normalize(torch.stack(image_residual), dim=-1, eps=1e-6)
            sim_generic_image = (image_common * f_s.unsqueeze(0)).sum(dim=-1)
            loss_con = F.relu((1.0 - float(self.dosl_con_margin)) -
                              sim_generic_image).pow(2).mean()
            loss_intraorth = ((image_common * image_residual).sum(dim=-1)).pow(2).mean()
        if f_individual_pos is not None and assigned_domains is not None:
            # Coarse-only annotations have no fine target. Keep their main
            # detection supervision, but exclude them from auxiliary CE.
            valid_individual = ((assigned_domains >= 0) &
                                (assigned_domains < min(domain.size(0), self.id_proto_count.numel())))
            if valid_individual.any():
                subtype_logits = f_individual_pos[valid_individual] @ domain.t()
                loss_individual = F.cross_entropy(
                    subtype_logits / max(self.ood_temperature, 1e-6),
                    assigned_domains[valid_individual])
            else:
                loss_individual = f_individual_pos.sum() * 0.0
            losses['loss_dosl_individual'] = loss_individual * self.dosl_lambda_individual * scale
        else:
            losses['loss_dosl_individual'] = f_common.sum() * 0.0

        if (self.dosl_intraorth_mode in self._DMG_MASK_MODES and
                self.dosl_mask_logits is not None):
            # DMG replaces feature-vector IntraOrth by capacity allocation.  The
            # masked detection term is assembled by the ROI head; this term
            # only separates subtype-specific masks.
            loss_intraorth = self.loss_dosl_mask_overlap()
            losses['dmg_mask_overlap'] = loss_intraorth.detach()
            effective_masks = self._dmg_mask_probabilities(
                f_common.device, f_common.dtype)
            losses['dmg_mask_sparsity'] = (1.0 - effective_masks.mean()).detach()
            losses['dmg_mask_group_std'] = effective_masks.std(
                dim=0, unbiased=False).mean().detach()
            if (self.dosl_intraorth_mode in self._DMG_BALANCED_MODES and
                    self.dosl_shared_mask_logits is not None):
                losses['dmg_shared_capacity'] = torch.sigmoid(
                    self.dosl_shared_mask_logits).mean().detach()

        # In the new adapter experiment the IntraOrth view has its own residual
        # parameters, so preserve the detector-view geometry as a detached
        # target.  These terms cannot send gradients into ConvNeXt/FPN/RoI
        # features because ``f_common`` is detached inside the helper.
        if self.dosl_intraorth_variant == 'balancedqueue_var_adapter':
            variance_raw, rank_raw, intraorth_variance, intraorth_rank = \
                self._intraorth_geometry_preservation(f_common, f_intraorth_common)
            losses['loss_dosl_intraorth_variance'] = (
                variance_raw * self.dosl_lambda_intraorth_variance * scale)
            losses['loss_dosl_intraorth_effective_rank'] = (
                rank_raw * self.dosl_lambda_intraorth_effective_rank * scale)
            losses['dosl_intraorth_variance_raw'] = variance_raw.detach()
            losses['dosl_intraorth_effective_rank_raw'] = rank_raw.detach()
            losses['dosl_intraorth_view_variance'] = intraorth_variance
            losses['dosl_intraorth_view_effective_rank'] = intraorth_rank

        # Keep an explicit unweighted diagnostic: four-decimal TextLogger
        # output can make a small but nonzero IntraOrth term appear as 0.0000.
        # Do not prefix this detached diagnostic with ``loss_``: MMDetection
        # treats every such key as an optimisation loss when composing the
        # displayed total, which makes a signed diagnostic spuriously drive
        # the reported total negative despite having no gradient.
        losses['dosl_intraorth_raw'] = loss_intraorth.detach()
        loss_con = loss_con * self.dosl_lambda_con * scale
        loss_intraorth = loss_intraorth * self.dosl_lambda_intraorth * scale

        losses['loss_dosl_con'] = loss_con
        losses['loss_dosl_intraorth'] = loss_intraorth
        if ood_prob_list is not None and len(ood_prob_list) > 0:
            all_ood_prob = [p for p in ood_prob_list if p.numel() > 0]
            if all_ood_prob:
                losses['ood_score_mean'] = torch.cat(all_ood_prob).mean().detach()
        return losses
    
    def forward_test(self, x, cls_text_embedding, rois,
                     dosl_text_anchors=None):
        x, _ = self._object_style_normalize(x)
        # shared part
        if self.num_shared_fcs > 0:
            x = x.flatten(1)
            for fc in self.shared_fcs:
                x = self.relu(fc(x))
        # separate branches
        x_cls = x
        x_reg = x

        if x_cls.dim() > 2:
            x_cls = x_cls.flatten(1)

        if x_reg.dim() > 2:
            x_reg = x_reg.flatten(1)

        individual = self.fc_cls(x_cls)
        mask_individual = None
        if (self.dosl_use_dmg_masks and self.dosl_mask_logits is not None and
                self.dosl_dmg_inference_mode == 'ensemble'):
            # Ensemble is opt-in; 'shared' preserves the detector exactly.
            # Every source mask uses the same parameterization as training.
            mean_mask = self._dmg_mask_probabilities(
                x_cls.device, x_cls.dtype).mean(dim=0)
            mask_individual = self.fc_cls(x_cls * mean_mask.to(
                device=x_cls.device, dtype=x_cls.dtype))
        # The detached visual branch is an isolated common-vehicle scorer;
        # otherwise retain the historical DoSL/common path.
        if self.visual_detached_vehicle_branch and self.fc_vehicle is not None:
            common = self.fc_vehicle(x_cls)
        else:
            common = (self.fc_cls(x_cls) if self.dosl_on_cls_embedding
                      else self.fc_dosl(x_cls))
        uncertainty = self._id_prototype_uncertainty(
            individual, common, dosl_text_anchors)
        cls_score = individual
        bbox_pred = self.fc_reg(x_reg)
        vehicle_quality_logits = (
            self.fc_vehicle_quality(x_cls).squeeze(-1)
            if self.fc_vehicle_quality is not None else None)

        logit_scale = self.logit_scale.exp()

        # Compute the historical individual score first.  Adaptive common
        # information is added only when it raises the vehicle score; it can
        # never lower a known-vehicle score or perturb the background score.
        cls_score = cls_score / cls_score.norm(dim=1, keepdim=True).clamp_min(1e-6)
        cls_text_embedding = cls_text_embedding / cls_text_embedding.norm(dim=1, keepdim=True).clamp_min(1e-6)

        ind_logits = logit_scale * cls_score @ cls_text_embedding.t()
        if self.fc_objectness is not None and ind_logits.size(1) > 0:
            # Add independent foreground evidence in logit space.  This is
            # equivalent to multiplying semantic and visual odds, with no
            # fusion coefficient; the zero-initialized sidecar is neutral.
            objectness = self.fc_objectness(x_cls.detach()).squeeze(-1)
            ind_logits = ind_logits.clone()
            if self.vehicle_objectness_positive_only:
                objectness = objectness.clamp_min(0.0)
            ind_logits[:, 0] = ind_logits[:, 0] + objectness
        if (mask_individual is not None and
                self.dosl_dmg_inference_mode == 'ensemble'):
            # DMG unknown-domain rule: average predictions from every
            # source-specific soft-mask subnetwork, rather than first
            # averaging masks and then evaluating one nonlinear head.  The
            # latter is not equivalent and was responsible for v1/v2 score
            # degradation.  Keep the shared path in the ensemble as well.
            mask_probs = self._dmg_mask_probabilities(x_cls.device, x_cls.dtype)
            mask_logits = []
            for p in mask_probs:
                emb_k = self.fc_cls(x_cls * p)
                emb_k = emb_k / emb_k.norm(dim=1, keepdim=True).clamp_min(1e-6)
                mask_logits.append(logit_scale * emb_k @ cls_text_embedding.t())
            ind_logits = (ind_logits + torch.stack(mask_logits, dim=0).sum(dim=0)) / (
                float(len(mask_logits) + 1))
        if self.use_data_common_projection:
            # Inference-only data-derived commonality.  The between-group
            # visual directions are removed from a second score view, while
            # the original detector remains a conservative fallback.  Using
            # the maximum vehicle/background margin means a projection can
            # only rescue a weaker vehicle score; it cannot lower a known
            # class or alter the learned background reference.
            common_embedding = self._data_common_embedding(cls_score)
            if (common_embedding is not None and
                    ind_logits.size(1) >= 2):
                common_logits = logit_scale * common_embedding @ (
                    cls_text_embedding.t())
                ind_margin = ind_logits[:, 0] - ind_logits[:, 1]
                common_margin = common_logits[:, 0] - common_logits[:, 1]
                cls_score = ind_logits.clone()
                cls_score[:, 0] = ind_logits[:, 1] + torch.maximum(
                    ind_margin, common_margin)
        elif self.dosl_fusion_mode == 'logit_mean' and dosl_text_anchors is not None:
            common = common / common.norm(dim=1, keepdim=True).clamp_min(1e-6)
            dosl_logits = logit_scale * common @ cls_text_embedding.t()
            # Parameter-free fusion in log-odds space.  Averaging the raw
            # vehicle/background logits is not calibration invariant because
            # the two branches can have different common offsets.  Fuse only
            # the vehicle-vs-background margin and retain the original
            # background reference used by SLIP-RS post-processing.
            if ind_logits.size(1) >= 2 and dosl_logits.size(1) >= 2:
                ind_margin = ind_logits[:, 0] - ind_logits[:, 1]
                dosl_margin = dosl_logits[:, 0] - dosl_logits[:, 1]
                cls_score = ind_logits.clone()
                cls_score[:, 0] = ind_logits[:, 1] + 0.5 * (
                    ind_margin + dosl_margin)
            else:
                cls_score = 0.5 * (ind_logits + dosl_logits)
        elif self.dosl_fusion_mode == 'vehicle_max' and dosl_text_anchors is not None:
            common = common / common.norm(dim=1, keepdim=True).clamp_min(1e-6)
            common_logits = logit_scale * common @ cls_text_embedding.t()
            cls_score = ind_logits.clone()
            # Parameter-free conservative fusion for the one-class detector:
            # retain the historical background logit, and take the stronger
            # vehicle evidence from either branch.  This cannot lower a
            # known vehicle score and introduces no gate/threshold parameter.
            if cls_score.size(1) > 0:
                vehicle_candidates = [ind_logits[:, 0], common_logits[:, 0]]
                # For balanced DMG, evaluate every specificity subnetwork at
                # test time and retain its strongest vehicle evidence.  This
                # is the parameter-free DMG unknown-domain rule: no subtype
                # label or tunable gate is used, and the shared path remains
                # one of the candidates.  It is intentionally restricted to
                # the balanced mode; legacy masks use the historical path.
                if (self.dosl_intraorth_mode in ('dmg_balanced', 'dmg_balanced_task',
                                           'dmg_balanced_topquality') and
                        self.dosl_mask_logits is not None and
                        self.dosl_shared_mask_logits is not None):
                    shared_prob = torch.sigmoid(
                        self.dosl_shared_mask_logits).to(
                            device=x_cls.device, dtype=x_cls.dtype)
                    q = torch.softmax(self.dosl_mask_logits.to(
                        device=x_cls.device, dtype=x_cls.dtype), dim=0)
                    for q_k in q:
                        mask_k = shared_prob + (1.0 - shared_prob) * q_k
                        emb_k = self.fc_cls(x_cls * mask_k.unsqueeze(0))
                        emb_k = emb_k / emb_k.norm(dim=1, keepdim=True).clamp_min(1e-6)
                        logits_k = logit_scale * emb_k @ cls_text_embedding.t()
                        vehicle_candidates.append(logits_k[:, 0])
                cls_score[:, 0] = torch.stack(vehicle_candidates, dim=0).max(dim=0).values
        elif (self.dosl_fusion_mode == 'uncertainty_residual' and
              dosl_text_anchors is not None):
            # Conservative parameter-free fusion.  The isolated common
            # branch is allowed to help only on RoIs where the detector is
            # intrinsically uncertain, and only when it provides a larger
            # vehicle-vs-background margin.  Let
            #   u = 4 p(1-p),  p = sigmoid(m)
            # where m is the main branch margin.  This is the exact
            # normalized Bernoulli variance: u=1 at the decision boundary
            # and u->0 for confident predictions.  Therefore confident
            # known vehicles/backgrounds retain the baseline score, while
            # ambiguous RoIs can receive common vehicle evidence.  No
            # manually chosen gate threshold or fusion coefficient is used.
            common = common / common.norm(dim=1, keepdim=True).clamp_min(1e-6)
            common_logits = logit_scale * common @ cls_text_embedding.t()
            cls_score = ind_logits.clone()
            if cls_score.size(1) >= 2 and common_logits.size(1) >= 2:
                main_margin = ind_logits[:, 0] - ind_logits[:, 1]
                common_margin = common_logits[:, 0] - common_logits[:, 1]
                p_main = main_margin.sigmoid()
                uncertainty = 4.0 * p_main * (1.0 - p_main)
                residual = (common_margin - main_margin).clamp_min(0.0)
                fused_margin = main_margin + uncertainty * residual
                cls_score[:, 0] = ind_logits[:, 1] + fused_margin
        elif self.use_adaptive_vehicle and dosl_text_anchors is not None:
            common = common / common.norm(dim=1, keepdim=True).clamp_min(1e-6)
            common_logits = logit_scale * common @ cls_text_embedding.t()
            alpha = self.adaptive_common_min + (
                self.adaptive_common_max - self.adaptive_common_min) * uncertainty
            cls_score = ind_logits.clone()
            # The one-class vehicle detector uses foreground column 0.  Keep
            # background and any additional prompt columns unchanged.
            if cls_score.size(1) > 0:
                cls_score[:, 0] = ind_logits[:, 0] + alpha * (
                    common_logits[:, 0] - ind_logits[:, 0]).clamp_min(0.0)
        else:
            cls_score = ind_logits

        if vehicle_quality_logits is not None and cls_score.size(1) > 0:
            # Test-time AP calibration: the text classifier estimates
            # "vehicle vs background", while this branch estimates whether
            # the RoI is a high-quality vehicle box.  Encode the exact
            # probability product back as a logit because get_bboxes applies
            # sigmoid uniformly before NMS.
            vehicle_prob = cls_score[:, 0].sigmoid()
            quality_prob = vehicle_quality_logits.sigmoid()
            fused_prob = (vehicle_prob * quality_prob).clamp(
                min=1e-6, max=1.0 - 1e-6)
            cls_score = cls_score.clone()
            cls_score[:, 0] = torch.log(fused_prob / (1.0 - fused_prob))

        return cls_score, bbox_pred

    @force_fp32(apply_to=('cls_score', 'bbox_pred'))
    def get_bboxes(self,
                   rois,
                   cls_score,
                   bbox_pred,
                   img_shape,
                   scale_factor,
                   rescale=False,
                   cfg=None):

        # some loss (Seesaw loss..) may have custom activation
        scores = cls_score.sigmoid()
        # bbox_pred would be None in some detector when with_reg is False,
        # e.g. Grid R-CNN.
        if bbox_pred is not None:
            bboxes = self.bbox_coder.decode(
                rois[..., 1:], bbox_pred, max_shape=img_shape)
        else:
            bboxes = rois[:, 1:].clone()
            if img_shape is not None:
                bboxes[:, [0, 2]].clamp_(min=0, max=img_shape[1])
                bboxes[:, [1, 3]].clamp_(min=0, max=img_shape[0])

        if rescale and bboxes.size(0) > 0:
            scale_factor = bboxes.new_tensor(scale_factor)
            bboxes = (bboxes.view(bboxes.size(0), -1, 4) / scale_factor).view(
                bboxes.size()[0], -1)

        if cfg is None:
            return bboxes, scores
        else:
            det_bboxes, det_labels = multiclass_nms(bboxes, scores,
                                                    cfg.score_thr, cfg.nms,
                                                    cfg.max_per_img)

            return det_bboxes, det_labels

    @force_fp32(apply_to=('bbox_preds', ))
    def refine_bboxes(self, rois, labels, bbox_preds, pos_is_gts, img_metas):
        img_ids = rois[:, 0].long().unique(sorted=True)
        assert img_ids.numel() <= len(img_metas)

        bboxes_list = []
        for i in range(len(img_metas)):
            inds = torch.nonzero(
                rois[:, 0] == i, as_tuple=False).squeeze(dim=1)
            num_rois = inds.numel()

            bboxes_ = rois[inds, 1:]
            label_ = labels[inds]
            bbox_pred_ = bbox_preds[inds]
            img_meta_ = img_metas[i]
            pos_is_gts_ = pos_is_gts[i]

            bboxes = self.regress_by_class(bboxes_, label_, bbox_pred_,
                                           img_meta_)

            # filter gt bboxes
            pos_keep = 1 - pos_is_gts_
            keep_inds = pos_is_gts_.new_ones(num_rois)
            keep_inds[:len(pos_is_gts_)] = pos_keep

            bboxes_list.append(bboxes[keep_inds.type(torch.bool)])

        return bboxes_list

    @force_fp32(apply_to=('bbox_pred', ))
    def regress_by_class(self, rois, label, bbox_pred, img_meta):

        assert rois.size(1) == 4 or rois.size(1) == 5, repr(rois.shape)
        assert bbox_pred.size(1) == 4

        max_shape = img_meta['img_shape']

        if rois.size(1) == 4:
            new_rois = self.bbox_coder.decode(
                rois, bbox_pred, max_shape=max_shape)
        else:
            bboxes = self.bbox_coder.decode(
                rois[:, 1:], bbox_pred, max_shape=max_shape)
            new_rois = torch.cat((rois[:, [0]], bboxes), dim=1)

        return new_rois
    
    @property
    def custom_activation(self):
        return getattr(self.loss_cls, 'custom_activation', False)

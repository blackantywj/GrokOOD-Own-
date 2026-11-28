import torch

from mmcv.runner import Fp16OptimizerHook, HOOKS


def _gradient_dot(left, right):
    """Dot product between two parameter-aligned gradient lists."""
    value = None
    for left_grad, right_grad in zip(left, right):
        if left_grad is None or right_grad is None:
            continue
        term = (left_grad.float() * right_grad.float()).sum()
        value = term if value is None else value + term
    if value is None:
        device = next((grad.device for grad in left if grad is not None),
                      torch.device('cpu'))
        value = torch.zeros((), device=device)
    return value


def project_intraorth_against_query(intraorth_gradient, query_gradient, eps=1e-12):
    """Project one IntraOrth gradient against one query-detection gradient.

    The inputs are parameter-aligned lists. ``None`` denotes a zero gradient
    for that parameter; the lists are kept unflattened to avoid an additional
    contiguous allocation for large model tensors.
    """
    if len(intraorth_gradient) != len(query_gradient):
        raise ValueError('IntraOrth and query gradients must be parameter-aligned')

    intraorth_norm_sq = _gradient_dot(intraorth_gradient, intraorth_gradient).clamp_min(0)
    query_norm_sq = _gradient_dot(query_gradient, query_gradient).clamp_min(0)
    dot = _gradient_dot(intraorth_gradient, query_gradient)
    has_intraorth = bool((intraorth_norm_sq > eps).detach())
    has_query = bool((query_norm_sq > eps).detach())
    conflict = has_intraorth and has_query and bool((dot < 0).detach())

    if has_intraorth and has_query:
        cosine = dot / (intraorth_norm_sq.sqrt() * query_norm_sq.sqrt()).clamp_min(eps)
        grad_cos = float(cosine.detach().cpu())
    else:
        grad_cos = 0.0

    if conflict:
        coefficient = dot / query_norm_sq.clamp_min(eps)
        projected = []
        for intraorth_grad, query_grad in zip(intraorth_gradient, query_gradient):
            if intraorth_grad is None and query_grad is None:
                projected.append(None)
            elif query_grad is None:
                projected.append(intraorth_grad.clone())
            elif intraorth_grad is None:
                projected.append(-coefficient.to(query_grad.dtype) *
                                 query_grad)
            else:
                projected.append(
                    intraorth_grad - coefficient.to(intraorth_grad.dtype) *
                    query_grad.to(intraorth_grad.dtype))
    else:
        projected = [None if grad is None else grad.clone()
                     for grad in intraorth_gradient]

    if has_intraorth:
        projected_norm = _gradient_dot(projected, projected).clamp_min(0).sqrt()
        retained = float((projected_norm /
                          intraorth_norm_sq.sqrt().clamp_min(eps)).detach().cpu())
    else:
        retained = 1.0
    diagnostics = dict(
        querypcgrad_conflict=float(conflict),
        querypcgrad_grad_cos=grad_cos,
        querypcgrad_intraorth_norm_retained=retained)
    return projected, diagnostics


@HOOKS.register_module()
class PCGradOptimizerHook(Fp16OptimizerHook):
    """Project only DoSL gradients that oppose classification gradients.

    The model exposes ``pcgrad_cls_term``, ``pcgrad_con_term`` and
    ``pcgrad_intraorth_term`` in its training outputs.  CON is kept unchanged;
    only the IntraOrth gradient is projected.  All other losses retain normal
    gradients.  This
    hook is intended for the single-GPU experiment; distributed gradient
    reduction should be added explicitly before using it with DDP.
    """

    def __init__(self, grad_clip=None, eps=1e-12, **kwargs):
        # Keep the baseline's AMP/dynamic-loss-scaling behaviour.  The
        # training API passes ``loss_scale`` and ``distributed`` here when
        # fp16 is enabled, exactly as for Fp16OptimizerHook.
        super().__init__(grad_clip=grad_clip, **kwargs)
        self.eps = float(eps)

    @staticmethod
    def _grad_or_zero(grad, param):
        return (grad if grad is not None else
                torch.zeros_like(param, memory_format=torch.preserve_format))

    def after_train_iter(self, runner):
        outputs = runner.outputs
        cls_term = outputs.get('pcgrad_cls_term', None)
        con_term = outputs.get('pcgrad_con_term', None)
        intraorth_term = outputs.get('pcgrad_intraorth_term', None)
        if cls_term is None or con_term is None or intraorth_term is None:
            return super().after_train_iter(runner)

        # The corrected conditional protocol already restricts DoSL to
        # ``bbox_head.fc_cls``.  Compute the two tiny VJPs *before* the normal
        # full-model backward.  The old order first materialised all ConvNeXt
        # gradients with ``retain_graph=True`` and then requested two more
        # VJPs, which raised peak memory from about 20 GiB to OOM.  Here the
        # retained graph exists only while the two classifier tensors are
        # queried; the final detector backward releases it normally.
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        head = model.roi_head.bbox_head
        params = [head.fc_cls.weight]
        if head.fc_cls.bias is not None:
            params.append(head.fc_cls.bias)
        runner.model.zero_grad()
        runner.optimizer.zero_grad()
        scale = self.loss_scaler.get_scale()
        g_cls = torch.autograd.grad(cls_term * scale, params,
                                    retain_graph=True, allow_unused=True)
        g_intraorth = torch.autograd.grad(intraorth_term * scale, params,
                                    retain_graph=True, allow_unused=True)
        self.loss_scaler.scale(outputs['loss']).backward()
        for param, gc, gort in zip(params, g_cls, g_intraorth):
            gc = self._grad_or_zero(gc, param)
            gort = self._grad_or_zero(gort, param)
            dot = torch.sum(gc * gort)
            cls_norm_sq = torch.sum(gc * gc)
            projected_intraorth = torch.where(
                dot < 0,
                gort - dot / (cls_norm_sq + self.eps) * gc,
                gort)
            # The normal backward already included g_intraorth.  Substitute only
            # its corrected version; all detector and CON gradients remain.
            param.grad = param.grad - gort + projected_intraorth

        if self.grad_clip is not None:
            self.loss_scaler.unscale_(runner.optimizer)
            grad_norm = self.clip_grads(runner.model.parameters())
            if grad_norm is not None:
                runner.log_buffer.update(
                    {'grad_norm': float(grad_norm)}, outputs['num_samples'])
        else:
            self.loss_scaler.unscale_(runner.optimizer)
        self.loss_scaler.step(runner.optimizer)
        self.loss_scaler.update(self._scale_update_param)
        runner.meta.setdefault('fp16', {})['loss_scaler'] = \
            self.loss_scaler.state_dict()


@HOOKS.register_module()
class QueryPCGradOptimizerHook(Fp16OptimizerHook):
    """Protect the held-out query detector objective from the IntraOrth update.

    VJPs are restricted to the last shared bbox-head FC and ``fc_cls``. The
    shared FC captures the common IntraOrth/query-classification/query-regression
    update, while ``fc_cls`` captures IntraOrth's direct classifier path. Query-only
    ``fc_reg`` is deliberately excluded: projecting into parameters with no
    raw IntraOrth gradient would create an extra regression update rather than only
    correcting IntraOrth. Neck and ConvNeXt stay on the normal full-backward path to
    keep retained-VJP memory bounded.

    The VJPs are rank-local, so this hook is intended for the experiment's
    single-GPU protocol.
    """

    def __init__(self, grad_clip=None, eps=1e-12, **kwargs):
        super().__init__(grad_clip=grad_clip, **kwargs)
        self.eps = float(eps)

    @staticmethod
    def _as_term(value):
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            values = [item.mean() for item in value
                      if torch.is_tensor(item) and item.numel() > 0]
            return sum(values) if values else None
        return value.mean() if torch.is_tensor(value) else None

    @staticmethod
    def _selected_params(model):
        roi_head = getattr(model, 'roi_head', None)
        bbox_head = getattr(roi_head, 'bbox_head', None)
        shared_fcs = getattr(bbox_head, 'shared_fcs', None)
        if bbox_head is None or shared_fcs is None or len(shared_fcs) == 0:
            return []
        modules = (shared_fcs[-1], getattr(bbox_head, 'fc_cls', None))
        return [param for module in modules if module is not None
                for param in module.parameters() if param.requires_grad]

    @staticmethod
    def _default_diagnostics():
        return dict(
            querypcgrad_conflict=0.0,
            querypcgrad_grad_cos=0.0,
            querypcgrad_intraorth_norm_retained=1.0)

    @staticmethod
    def _log_diagnostics(runner, diagnostics):
        runner.log_buffer.update(diagnostics, runner.outputs['num_samples'])

    def after_train_iter(self, runner):
        outputs = runner.outputs
        intraorth_term = self._as_term(outputs.get('pareto_intraorth_term'))
        query_term = self._as_term(outputs.get('pareto_query_term'))
        if (intraorth_term is None or query_term is None or
                not intraorth_term.requires_grad or not query_term.requires_grad):
            super().after_train_iter(runner)
            self._log_diagnostics(runner, self._default_diagnostics())
            return

        model = runner.model.module if hasattr(runner.model, 'module') \
            else runner.model
        params = self._selected_params(model)
        if not params:
            super().after_train_iter(runner)
            self._log_diagnostics(runner, self._default_diagnostics())
            return

        runner.model.zero_grad()
        runner.optimizer.zero_grad()
        # Keep the auxiliary VJPs unscaled. Dynamic AMP commonly starts with
        # a scale large enough to overflow fp16 parameter gradients on the
        # first iteration, which made the projection diagnostics NaN and an
        # ``inf - inf`` replacement possible. The full detector backward is
        # still scaled normally, then unscaled once before substitution.
        g_intraorth = torch.autograd.grad(
            intraorth_term, params, retain_graph=True, allow_unused=True)
        g_query = torch.autograd.grad(
            query_term, params, retain_graph=True, allow_unused=True)

        self.loss_scaler.scale(outputs['loss']).backward()
        self.loss_scaler.unscale_(runner.optimizer)
        projected, diagnostics = project_intraorth_against_query(
            g_intraorth, g_query, eps=self.eps)
        for param, raw, corrected in zip(params, g_intraorth, projected):
            if raw is None and corrected is None:
                continue
            if param.grad is None:
                if corrected is not None:
                    param.grad = corrected
            else:
                if raw is not None:
                    param.grad.sub_(raw)
                if corrected is not None:
                    param.grad.add_(corrected)

        if self.grad_clip is not None:
            grad_norm = self.clip_grads(runner.model.parameters())
            if grad_norm is not None:
                runner.log_buffer.update(
                    {'grad_norm': float(grad_norm)}, outputs['num_samples'])
        self.loss_scaler.step(runner.optimizer)
        self.loss_scaler.update(self._scale_update_param)
        runner.meta.setdefault('fp16', {})['loss_scaler'] = \
            self.loss_scaler.state_dict()
        self._log_diagnostics(runner, diagnostics)


@HOOKS.register_module()
class ParetoIntraOrthOptimizerHook(QueryPCGradOptimizerHook):
    """Backward-compatible name for the single-query PCGrad hook."""


@HOOKS.register_module()
class LOSOAcceptanceIntraOrthOptimizerHook(QueryPCGradOptimizerHook):
    """Keep an IntraOrth step only when it is a query-group descent direction.

    The forward IntraOrth graph excludes a deterministic query fine group.  This
    hook compares the full weighted support-IntraOrth VJP with the query group's
    existing classification-plus-regression VJP.  It then retains the whole
    IntraOrth update if its first-order virtual step lowers that held-out loss and
    otherwise removes the IntraOrth gradient; ordinary detector gradients are
    untouched.
    """

    def after_train_iter(self, runner):
        outputs = runner.outputs
        intraorth_term = self._as_term(outputs.get('pareto_intraorth_term'))
        query_term = self._as_term(outputs.get('pareto_query_term'))
        if (intraorth_term is None or query_term is None or
                not intraorth_term.requires_grad or not query_term.requires_grad):
            super().after_train_iter(runner)
            runner.log_buffer.update(dict(
                loso_accept_active=0.0,
                loso_accept=0.0,
                loso_accept_grad_cos=0.0,
                loso_accept_intraorth_norm_retained=1.0),
                outputs['num_samples'])
            return

        model = runner.model.module if hasattr(runner.model, 'module') \
            else runner.model
        params = self._selected_params(model)
        if not params:
            super().after_train_iter(runner)
            return

        runner.model.zero_grad()
        runner.optimizer.zero_grad()
        g_intraorth = torch.autograd.grad(
            intraorth_term, params, retain_graph=True, allow_unused=True)
        g_query = torch.autograd.grad(
            query_term, params, retain_graph=True, allow_unused=True)
        intraorth_norm_sq = _gradient_dot(g_intraorth, g_intraorth).clamp_min(0)
        query_norm_sq = _gradient_dot(g_query, g_query).clamp_min(0)
        dot = _gradient_dot(g_intraorth, g_query)
        active = bool((intraorth_norm_sq > self.eps).detach()) and bool(
            (query_norm_sq > self.eps).detach())
        accept = active and bool((dot >= 0).detach())
        corrected = [grad if accept else None for grad in g_intraorth]

        self.loss_scaler.scale(outputs['loss']).backward()
        self.loss_scaler.unscale_(runner.optimizer)
        for param, raw, kept in zip(params, g_intraorth, corrected):
            if raw is None:
                continue
            if param.grad is not None:
                param.grad.sub_(raw)
            if kept is not None:
                if param.grad is None:
                    param.grad = kept.clone()
                else:
                    param.grad.add_(kept)

        if self.grad_clip is not None:
            grad_norm = self.clip_grads(runner.model.parameters())
            if grad_norm is not None:
                runner.log_buffer.update(
                    {'grad_norm': float(grad_norm)}, outputs['num_samples'])
        self.loss_scaler.step(runner.optimizer)
        self.loss_scaler.update(self._scale_update_param)
        runner.meta.setdefault('fp16', {})['loss_scaler'] = \
            self.loss_scaler.state_dict()

        cosine = (dot / (intraorth_norm_sq.sqrt() * query_norm_sq.sqrt()).clamp_min(
            self.eps)).detach() if active else dot.new_zeros(())
        runner.log_buffer.update(dict(
            loso_accept_active=float(active),
            loso_accept=float(accept),
            loso_accept_grad_cos=float(cosine.cpu()),
            loso_accept_intraorth_norm_retained=float(1.0 if accept else 0.0)),
            outputs['num_samples'])


@HOOKS.register_module()
class GroupwiseConeIntraOrthOptimizerHook(QueryPCGradOptimizerHook):
    """Project IntraOrth into the intersection of observed group-risk halfspaces."""

    def __init__(self, grad_clip=None, eps=1e-12, max_cycles=4, **kwargs):
        super().__init__(grad_clip=grad_clip, eps=eps, **kwargs)
        self.max_cycles = int(max_cycles)

    def after_train_iter(self, runner):
        outputs = runner.outputs
        intraorth_term = self._as_term(outputs.get('groupcone_intraorth_term'))
        group_terms = outputs.get('groupcone_terms', None)
        if (intraorth_term is None or not intraorth_term.requires_grad or
                not group_terms or len(group_terms) < 2):
            super().after_train_iter(runner)
            runner.log_buffer.update(dict(
                groupcone_active=0.0, groupcone_group_count=0.0,
                groupcone_violation_rate=0.0,
                groupcone_intraorth_norm_retained=1.0),
                outputs['num_samples'])
            return
        model = runner.model.module if hasattr(runner.model, 'module') \
            else runner.model
        params = self._selected_params(model)
        if not params:
            super().after_train_iter(runner)
            return

        runner.model.zero_grad()
        runner.optimizer.zero_grad()
        g_intraorth = torch.autograd.grad(
            intraorth_term, params, retain_graph=True, allow_unused=True)
        group_grads = [torch.autograd.grad(
            term, params, retain_graph=True, allow_unused=True)
            for term in group_terms]
        raw_norm = _gradient_dot(g_intraorth, g_intraorth).clamp_min(0).sqrt()
        corrected = [None if grad is None else grad.clone() for grad in g_intraorth]
        violations = 0
        active_constraints = 0
        # Cyclic projections solve the minimum-distance problem over the
        # observed group descent halfspaces without an external QP package.
        for _ in range(self.max_cycles):
            for group_grad in group_grads:
                norm_sq = _gradient_dot(group_grad, group_grad).clamp_min(0)
                if not bool((norm_sq > self.eps).detach()):
                    continue
                active_constraints += 1
                dot = _gradient_dot(corrected, group_grad)
                if bool((dot < 0).detach()):
                    violations += 1
                    coefficient = dot / norm_sq.clamp_min(self.eps)
                    updated = []
                    for grad, constraint in zip(corrected, group_grad):
                        if grad is None:
                            updated.append(None)
                        elif constraint is None:
                            updated.append(grad)
                        else:
                            updated.append(grad - coefficient.to(grad.dtype) *
                                           constraint.to(grad.dtype))
                    corrected = updated

        self.loss_scaler.scale(outputs['loss']).backward()
        self.loss_scaler.unscale_(runner.optimizer)
        for param, raw, safe in zip(params, g_intraorth, corrected):
            if raw is not None and param.grad is not None:
                param.grad.sub_(raw)
            if safe is not None:
                if param.grad is None:
                    param.grad = safe.clone()
                else:
                    param.grad.add_(safe)
        if self.grad_clip is not None:
            grad_norm = self.clip_grads(runner.model.parameters())
            if grad_norm is not None:
                runner.log_buffer.update(
                    {'grad_norm': float(grad_norm)}, outputs['num_samples'])
        self.loss_scaler.step(runner.optimizer)
        self.loss_scaler.update(self._scale_update_param)
        runner.meta.setdefault('fp16', {})['loss_scaler'] = \
            self.loss_scaler.state_dict()
        retained = (_gradient_dot(corrected, corrected).clamp_min(0).sqrt() /
                    raw_norm.clamp_min(self.eps)).detach()
        runner.log_buffer.update(dict(
            groupcone_active=1.0,
            groupcone_group_count=float(len(group_terms)),
            groupcone_violation_rate=float(violations / max(active_constraints, 1)),
            groupcone_intraorth_norm_retained=float(retained.cpu())),
            outputs['num_samples'])


@HOOKS.register_module()
class FullTaskSafeIntraOrthOptimizerHook(Fp16OptimizerHook):
    """Project weighted IntraOrth into the feasible cone of the detector update.

    The projection is performed in parameter space over the last ConvNeXt
    stage, its downsample layer, FPN and RoI semantic head.  The projected IntraOrth
    norm is capped by the detector-gradient norm, so the existing IntraOrth weight
    cannot create a larger auxiliary step than the task step on this subspace.
    """

    def __init__(self, grad_clip=None, eps=1e-12, **kwargs):
        super().__init__(grad_clip=grad_clip, **kwargs)
        self.eps = float(eps)

    @staticmethod
    def _selected_params(model):
        modules = []
        backbone = getattr(model, 'backbone', None)
        if backbone is not None:
            stages = getattr(backbone, 'stages', None)
            downsamples = getattr(backbone, 'downsample_layers', None)
            if stages is not None and len(stages) > 0:
                modules.append(stages[-1])
            if downsamples is not None and len(downsamples) > 0:
                modules.append(downsamples[-1])
        neck = getattr(model, 'neck', None)
        if neck is not None:
            modules.append(neck)
        roi_head = getattr(model, 'roi_head', None)
        bbox_head = getattr(roi_head, 'bbox_head', None)
        if bbox_head is not None:
            modules.extend(list(getattr(bbox_head, 'shared_fcs', [])))
            modules.append(getattr(bbox_head, 'fc_cls', None))
        seen, params = set(), []
        for module in modules:
            if module is None:
                continue
            for param in module.parameters():
                if param.requires_grad and id(param) not in seen:
                    seen.add(id(param))
                    params.append(param)
        return params

    def after_train_iter(self, runner):
        outputs = runner.outputs
        intraorth_term = outputs.get('pcgrad_intraorth_term', None)
        total_term = outputs.get('loss', None)
        if (intraorth_term is None or total_term is None or
                not intraorth_term.requires_grad):
            return super().after_train_iter(runner)
        model = runner.model.module if hasattr(runner.model, 'module') \
            else runner.model
        params = self._selected_params(model)
        if not params:
            return super().after_train_iter(runner)

        detector_term = total_term - intraorth_term
        runner.model.zero_grad()
        runner.optimizer.zero_grad()
        g_det = torch.autograd.grad(
            detector_term, params, retain_graph=True, allow_unused=True)
        g_intraorth = torch.autograd.grad(
            intraorth_term, params, retain_graph=True, allow_unused=True)
        self.loss_scaler.scale(total_term).backward()
        self.loss_scaler.unscale_(runner.optimizer)

        det_norm_sq = _gradient_dot(g_det, g_det).clamp_min(0)
        intraorth_norm_sq = _gradient_dot(g_intraorth, g_intraorth).clamp_min(0)
        dot = _gradient_dot(g_det, g_intraorth)
        conflict = bool((dot < 0).detach()) and bool(
            (det_norm_sq > self.eps).detach())
        coefficient = dot / det_norm_sq.clamp_min(self.eps)
        projected = []
        for raw_intraorth, det_grad in zip(g_intraorth, g_det):
            if raw_intraorth is None:
                projected.append(None)
            elif conflict and det_grad is not None:
                projected.append(raw_intraorth - coefficient.to(
                    raw_intraorth.dtype) * det_grad.to(raw_intraorth.dtype))
            else:
                projected.append(raw_intraorth)
        projected_norm = _gradient_dot(projected, projected).clamp_min(0).sqrt()
        detector_norm = det_norm_sq.sqrt()
        cap = torch.minimum(
            projected_norm.new_ones(()),
            detector_norm / projected_norm.clamp_min(self.eps))
        projected = [None if grad is None else grad * cap.to(grad.dtype)
                     for grad in projected]

        for param, raw, corrected in zip(params, g_intraorth, projected):
            if raw is None and corrected is None:
                continue
            if param.grad is None:
                if corrected is not None:
                    param.grad = corrected
            else:
                if raw is not None:
                    param.grad.sub_(raw)
                if corrected is not None:
                    param.grad.add_(corrected)

        cosine = (dot / (detector_norm * intraorth_norm_sq.sqrt()).clamp_min(
            self.eps)).detach()
        retained = (_gradient_dot(projected, projected).clamp_min(0).sqrt() /
                    intraorth_norm_sq.sqrt().clamp_min(self.eps)).detach()
        runner.log_buffer.update(dict(
            fullsafe_conflict=float(conflict),
            fullsafe_grad_cos=float(cosine.cpu()),
            fullsafe_intraorth_norm_retained=float(retained.cpu()),
            fullsafe_trust_cap=float(cap.detach().cpu())),
            outputs['num_samples'])
        if self.grad_clip is not None:
            grad_norm = self.clip_grads(runner.model.parameters())
            if grad_norm is not None:
                runner.log_buffer.update(
                    {'grad_norm': float(grad_norm)}, outputs['num_samples'])
        self.loss_scaler.step(runner.optimizer)
        self.loss_scaler.update(self._scale_update_param)
        runner.meta.setdefault('fp16', {})['loss_scaler'] = \
            self.loss_scaler.state_dict()

"""Source-only private group readout for TRAIN leave-group-out folds.

The historical :class:`PrototypeGroupReadoutBBoxHead` stores a four-row
merged-group bank fitted from the complete TRAIN set.  That is not a valid
input for a strict leave-group-out fold.  This head keeps the existing
dual/common-upstream/even-readout computation while accepting only the
present source groups and their fold-local statistics.

``group_ids`` are sorted *global merged* IDs (0=car+suv, 1=van, 2=truck,
3=bus).  They are deliberately not renumbered in the artifact metadata.
Only the auxiliary mapping made by the detector is compact; no held-out row
or fabricated mean is created.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from mmdet.models.builder import HEADS

from .prototype_common_upstream_head import PrototypeCommonUpstreamBBoxHead
from .prototype_dual_output_head import PrototypeDualOutputBBoxHead
from .prototype_even_readout_head import PrototypeEvenReadoutBBoxHead


GLOBAL_MERGED_GROUP_IDS = (0, 1, 2, 3)
GLOBAL_RAW_TO_MERGED_GROUP = (0, 0, 1, 2, 3)


def _as_cpu_tensor(value, *, dtype, name):
    """Convert an artifact field without retaining a caller autograd graph."""

    try:
        tensor = torch.as_tensor(value, dtype=dtype).detach().cpu().clone()
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ValueError(f'{name} must be a finite tensor-like artifact') from exc
    if not torch.isfinite(tensor).all():
        raise ValueError(f'{name} contains non-finite values')
    return tensor


def _validated_group_ids(group_ids):
    """Return validated global IDs as a tuple.

    This small conversion is shared by the artifact builder, the raw-domain
    adapter, and the module constructor.  Keeping it independent of a head
    instance makes the source-only fold contract easy to test on CPU.
    """

    try:
        values = torch.as_tensor(group_ids)
        if values.ndim == 0:
            values = values.reshape(1)
        else:
            values = values.reshape(-1)
        if values.numel() == 0:
            raise ValueError('source group_ids must contain exactly 3 or 4 groups')
        # Do not silently turn a fractional artifact ID into a different
        # group through ``int(value)``.
        if values.is_floating_point():
            if not torch.isfinite(values).all() or not torch.equal(
                    values, values.round()):
                raise ValueError('source group_ids must be integral')
        ids = tuple(int(value) for value in values.tolist())
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith(
                'source group_ids'):
            raise
        raise ValueError('source group_ids must be an integer tensor-like value') from exc
    if len(ids) not in (3, 4):
        raise ValueError('source group_ids must contain exactly 3 or 4 groups')
    if ids != tuple(sorted(set(ids))):
        raise ValueError('source group_ids must be sorted and unique')
    if any(value not in GLOBAL_MERGED_GROUP_IDS for value in ids):
        raise ValueError('source group_ids must use global merged IDs 0..3')
    return ids


def map_raw_domain_ids_to_source_groups(raw_domain_ids, source_group_ids):
    """Map raw dataset domain IDs to compact source-group IDs.

    Raw IDs retain the fixed global semantics ``[car, suv, van, truck, bus]``
    and therefore map to merged IDs ``[0, 0, 1, 2, 3]`` first.  Any invalid
    raw ID or valid raw ID belonging to a held-out merged group maps to ``-1``;
    it is never clamped or aliased to source group zero.  The input shape,
    dtype-independent integer values, and device are preserved in the result.
    """

    ids = _validated_group_ids(source_group_ids)
    try:
        values = torch.as_tensor(raw_domain_ids)
        shape = values.shape
        if values.is_floating_point() and not torch.equal(
                values, values.round()):
            raise ValueError('raw domain IDs must be integral')
        values = values.to(dtype=torch.long)
    except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith(
                'raw domain IDs'):
            raise
        raise ValueError('raw domain IDs must be an integer tensor-like value') from exc

    result = torch.full_like(values, -1)
    if values.numel() == 0:
        return result.reshape(shape)
    raw_to_global = torch.tensor(
        GLOBAL_RAW_TO_MERGED_GROUP, device=values.device, dtype=torch.long)
    global_to_source = torch.full(
        (len(GLOBAL_MERGED_GROUP_IDS),), -1,
        device=values.device, dtype=torch.long)
    global_to_source[torch.tensor(ids, device=values.device,
                                  dtype=torch.long)] = torch.arange(
                                      len(ids), device=values.device,
                                      dtype=torch.long)
    valid = (values >= 0) & (values < raw_to_global.numel())
    if valid.any():
        result[valid] = global_to_source[raw_to_global[values[valid]]]
    return result.reshape(shape)


# Short aliases make the mapping seam discoverable for callers that use the
# terminology from the protocol document.  They intentionally point to one
# implementation so all entry points have identical sentinel behaviour.
map_raw_to_source_group_ids = map_raw_domain_ids_to_source_groups
compact_raw_domain_ids = map_raw_domain_ids_to_source_groups


def _validated_source_group_bank(group_ids, group_means, basis, task_basis,
                                 *, embed_dim=512):
    """Validate and canonicalize a source-only private bank.

    The return value is detached CPU tensors suitable for registering as
    buffers.  No row for a held-out group is created.
    """

    ids = _validated_group_ids(group_ids)
    means = _as_cpu_tensor(group_means, dtype=torch.float64,
                           name='group_means')
    private_basis = _as_cpu_tensor(basis, dtype=torch.float32, name='basis')
    task = _as_cpu_tensor(task_basis, dtype=torch.float32,
                          name='task_basis')
    expected_dim = int(embed_dim)
    if expected_dim != 512:
        raise ValueError('source group artifacts require embed_dim=512')
    if means.shape != (len(ids), expected_dim):
        raise ValueError(
            f'group_means must have shape ({len(ids)}, {expected_dim})')
    if private_basis.ndim != 2 or private_basis.shape[0] != expected_dim:
        raise ValueError('basis must have shape (512, rank)')
    rank = int(private_basis.shape[1])
    if not 0 < rank <= len(ids) - 1:
        raise ValueError('basis rank must satisfy 0 < rank <= len(group_ids)-1')
    if task.shape != (expected_dim, 4):
        raise ValueError('task_basis must have shape (512, 4)')

    eye_private = torch.eye(rank, dtype=private_basis.dtype)
    eye_task = torch.eye(4, dtype=task.dtype)
    if not torch.allclose(private_basis.T @ private_basis, eye_private,
                          atol=1e-5, rtol=1e-5):
        raise ValueError('basis must be orthonormal')
    if not torch.allclose(task.T @ task, eye_task,
                          atol=1e-5, rtol=1e-5):
        raise ValueError('task_basis must be orthonormal')
    if float((task.T @ private_basis).norm()) >= 1e-5:
        raise ValueError('basis must be orthogonal to task_basis')
    return ids, means, private_basis, task


def validate_source_group_bank(group_ids, group_means=None, basis=None,
                               task_basis=None,
                               *, embed_dim=512):
    """Validate source-only bank artifacts and return ``True`` on success.

    A previously built payload may be supplied as the sole positional
    argument; explicit fields remain the preferred form for config builders.
    """

    if isinstance(group_ids, dict):
        if any(value is not None for value in
               (group_means, basis, task_basis)):
            raise ValueError('bank payload cannot be mixed with explicit fields')
        payload = group_ids
        group_ids = payload.get('group_ids')
        group_means = payload.get('group_means')
        basis = payload.get('basis')
        task_basis = payload.get('task_basis')
        if any(value is None for value in
               (group_ids, group_means, basis, task_basis)):
            raise ValueError('bank payload is missing source artifact fields')

    _validated_source_group_bank(
        group_ids, group_means, basis, task_basis, embed_dim=embed_dim)
    return True


def build_source_group_bank(group_ids, group_means, basis, task_basis,
                            *, embed_dim=512):
    """Build a detached source-only bank payload for a fold configuration.

    The payload is intentionally a plain dictionary so it can be serialized
    by a fold artifact tool or passed directly to
    :class:`SourceGroupEvenReadoutBBoxHead`.  ``group_ids`` stay global while
    ``raw_to_source_group_map`` is compact and uses ``-1`` for held-out raw
    IDs.
    """

    ids, means, private_basis, task = _validated_source_group_bank(
        group_ids, group_means, basis, task_basis, embed_dim=embed_dim)
    raw_map = map_raw_domain_ids_to_source_groups(
        torch.arange(len(GLOBAL_RAW_TO_MERGED_GROUP)), ids)
    global_to_source = torch.full((len(GLOBAL_MERGED_GROUP_IDS),), -1,
                                  dtype=torch.long)
    global_to_source[torch.tensor(ids, dtype=torch.long)] = torch.arange(
        len(ids), dtype=torch.long)
    return dict(
        group_ids=tuple(ids),
        group_means=means,
        basis=private_basis,
        task_basis=task,
        rank=int(private_basis.shape[1]),
        # Global provenance is fixed even though the source bank itself is
        # compact.  This is metadata, not an additional held-out bank row.
        group_map=tuple(GLOBAL_RAW_TO_MERGED_GROUP),
        global_to_source_group=global_to_source,
        raw_to_source_group_map=raw_map,
    )


# Artifact-oriented spelling retained as a public alias.  It is useful for
# fold builders while the shorter name remains convenient in tests/configs.
validate_source_group_artifacts = validate_source_group_bank
build_source_group_artifacts = build_source_group_bank


@HEADS.register_module()
class SourceGroupEvenReadoutBBoxHead(PrototypeCommonUpstreamBBoxHead):
    """Even private readout whose contrast bank contains source groups only.

    Parameters
    ----------
    group_ids:
        Sorted global merged IDs.  Strict source folds pass three IDs; a
        four-ID bank is accepted to provide a numerical-equivalence seam for
        the historical full-group head.
    group_means:
        Fold-local ``(M, 512)`` source means, one row per ``group_ids``.
    basis:
        Fold-local orthonormal private contrast basis ``(512, rank)`` with
        ``rank <= M - 1``.
    task_basis:
        The existing four-dimensional detector task basis ``(512, 4)``.  It
        is intentionally independent of the number of source groups.
    private_group_basis_path:
        Optional JSON artifact containing the four fields above (and an
        optional ``rank`` consistency field).  It is mutually exclusive with
        explicit artifact tensors and is the compact config-facing form.
    """

    def __init__(self, *args, group_ids=None, group_means=None, basis=None,
                 task_basis=None, private_group_basis_path=None, **kwargs):
        # Calling the common-upstream constructor directly bypasses the old
        # four-row PrototypeGroupReadoutBBoxHead validator while retaining the
        # exact PrototypePrivateReadout/PrototypeDualOutput initialization.
        PrototypeCommonUpstreamBBoxHead.__init__(self, *args, **kwargs)

        if private_group_basis_path is not None:
            if any(value is not None for value in
                   (group_ids, group_means, basis, task_basis)):
                raise ValueError(
                    'provide either private_group_basis_path or explicit '
                    'source-group artifacts, not both')
            try:
                payload = json.loads(
                    Path(private_group_basis_path).read_text())
            except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(
                    'private_group_basis_path must be a readable JSON bank') from exc
            if not isinstance(payload, dict):
                raise ValueError('private_group_basis_path must contain a JSON object')
            if 'group_map' in payload:
                try:
                    group_map = list(payload['group_map'])
                except TypeError as exc:
                    raise ValueError(
                        'source-group JSON bank group_map must be a sequence') from exc
                if group_map != list(GLOBAL_RAW_TO_MERGED_GROUP):
                    raise ValueError(
                        'source-group JSON bank must preserve raw map [0, 0, 1, 2, 3]')
            required = ('group_ids', 'group_means', 'basis', 'task_basis')
            missing = [name for name in required if name not in payload]
            if missing:
                raise ValueError(
                    'source-group JSON bank is missing: ' + ', '.join(missing))
            group_ids = payload['group_ids']
            group_means = payload['group_means']
            basis = payload['basis']
            task_basis = payload['task_basis']
            artifact_rank = payload.get('rank', None)
        else:
            artifact_rank = None
            if any(value is None for value in
                   (group_ids, group_means, basis, task_basis)):
                raise ValueError(
                    'source-group artifacts require group_ids, group_means, '
                    'basis, and task_basis')

        expected_dim = int(self.fc_cls.out_features)
        ids, means, private_basis, task = _validated_source_group_bank(
            group_ids, group_means, basis, task_basis, embed_dim=expected_dim)
        rank = int(private_basis.shape[1])
        if artifact_rank is not None and int(artifact_rank) != rank:
            raise ValueError('source-group JSON bank rank does not match basis')

        # PrototypePrivateReadoutBBoxHead creates a (4, 512) task readout.
        # Replace that parameter with the same even-readout matrix shape used
        # by the original group head, without adding a second trainable layer.
        if not hasattr(self, 'private_task_readout'):
            raise RuntimeError('common upstream head did not create task readout')
        del self.private_task_readout
        self.private_task_readout = nn.Parameter(
            torch.zeros(4, rank, dtype=torch.float32))

        self.register_buffer(
            'source_group_ids', torch.tensor(ids, dtype=torch.long))
        self.register_buffer(
            'private_group_basis', private_basis)
        self.register_buffer(
            'private_group_task_basis', task)
        self.register_buffer(
            'private_group_means', means)

        # Preserve the fixed global semantics in model metadata.  This map is
        # not used to invent a held-out bank row; it is only the provenance
        # needed by the source-only detector anchor adapter.
        global_to_source = torch.full((4,), -1, dtype=torch.long)
        for compact, global_id in enumerate(ids):
            global_to_source[global_id] = compact
        self.register_buffer('global_to_source_group', global_to_source)
        self.register_buffer(
            'raw_to_source_group_map',
            map_raw_domain_ids_to_source_groups(
                torch.arange(len(GLOBAL_RAW_TO_MERGED_GROUP)), ids))
        self.source_group_rank = rank

    def _validate_source_domains(self, gt_domains):
        """Reject missing/invalid/held-out raw IDs before legacy loss code.

        Several historical loss branches clamp domain IDs before indexing an
        anchor table.  A ``-1`` sentinel would therefore alias source group
        zero if it reached them.  Source-only heads fail closed at this seam;
        images with no GT domains remain valid and contribute no positives.
        """

        if not getattr(self, 'use_dosl', False):
            return
        if gt_domains is None:
            raise ValueError('source-group training requires gt_domains')
        for image_id, domains in enumerate(gt_domains):
            values = torch.as_tensor(domains).view(-1)
            if values.numel() == 0:
                continue
            mapped = map_raw_domain_ids_to_source_groups(
                values, self.group_ids)
            if bool((mapped < 0).any()):
                raise ValueError(
                    f'image {image_id} has invalid or held-out raw domain IDs')

    def loss_dosl(self, *args, **kwargs):
        """Guard raw domains before dispatching to the inherited DoSL loss."""

        if 'gt_domains' in kwargs:
            gt_domains = kwargs['gt_domains']
        elif len(args) >= 5:
            # Keep compatibility with the historical positional signature:
            # (embeddings, scores, labels, assignments, gt_domains, anchors).
            gt_domains = args[4]
        else:
            gt_domains = None
        self._validate_source_domains(gt_domains)
        return super().loss_dosl(*args, **kwargs)

    def loss_dosl_gt(self, *args, **kwargs):
        """Guard the direct GT-aligned DoSL helper as well."""

        if 'gt_domains' in kwargs:
            gt_domains = kwargs['gt_domains']
        elif len(args) >= 2:
            gt_domains = args[1]
        else:
            gt_domains = None
        self._validate_source_domains(gt_domains)
        return super().loss_dosl_gt(*args, **kwargs)

    @property
    def group_ids(self):
        """Global merged IDs represented by this source-only bank."""

        return tuple(int(value) for value in self.source_group_ids.tolist())

    def map_global_group_ids(self, global_ids):
        """Map global merged IDs to compact source indices, or ``-1``.

        This helper is intentionally non-learning metadata.  In particular,
        an unknown/held-out global group never aliases source group zero.
        """

        values = torch.as_tensor(global_ids, device=self.source_group_ids.device,
                                 dtype=torch.long)
        result = torch.full_like(values, -1)
        valid = (values >= 0) & (values < self.global_to_source_group.numel())
        result[valid] = self.global_to_source_group[values[valid]]
        return result

    @torch.no_grad()
    def _prepare(self, texts):
        """Reuse the dual task basis, then reproject source contrasts exactly."""

        already_ready = bool(self.dual_ready)
        # This is the original PrototypeDualOutputBBoxHead implementation;
        # source groups do not change the detector vehicle/background span.
        PrototypeDualOutputBBoxHead._prepare(self, texts)
        if already_ready:
            return

        with torch.autocast(
                device_type=self.dual_basis.device.type, enabled=False):
            task = torch.linalg.qr(self.dual_basis.double(), mode='reduced').Q
            means = self.private_group_means.double()
            contrast = (means - means.mean(0)).T
            residual = contrast - task @ (task.T @ contrast)
            rank = int(self.private_group_basis.shape[1])
            if int(torch.linalg.matrix_rank(residual)) != rank:
                raise ValueError(
                    'source group contrast rank differs from fold artifact')
            q = torch.linalg.svd(residual, full_matrices=False).U[:, :rank]
            pivots = q.abs().argmax(0)
            q *= torch.sign(
                q[pivots, torch.arange(rank, device=q.device)])[None]
            if float((task.T @ q).norm()) >= 1e-7:
                raise ValueError(
                    'source group basis is not orthogonal to task span')
            self.private_group_basis.copy_(q.float())

    def _compose(self, module, inputs, private):
        # Invoke the established sign-symmetric even readout verbatim.  Its
        # explicit PrototypeDualOutput call remains valid for this subclass,
        # and all dimensions come from the source basis rank above.
        return PrototypeEvenReadoutBBoxHead._compose(
            self, module, inputs, private)


__all__ = [
    'GLOBAL_MERGED_GROUP_IDS',
    'GLOBAL_RAW_TO_MERGED_GROUP',
    'map_raw_domain_ids_to_source_groups',
    'map_raw_to_source_group_ids',
    'compact_raw_domain_ids',
    'validate_source_group_bank',
    'build_source_group_bank',
    'validate_source_group_artifacts',
    'build_source_group_artifacts',
    'SourceGroupEvenReadoutBBoxHead',
]

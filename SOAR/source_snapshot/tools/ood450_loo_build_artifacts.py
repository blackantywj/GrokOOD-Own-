"""CPU validation and metadata boundary for OOD-450 LOO artifacts.

The actual visual-axis/private-basis extraction is intentionally owned by the
parent GPU workflow.  This module makes that workflow explicit and fail-closed:
it accepts a fold config, fold TRAIN annotation, fixed initialization
checkpoint, and output path; validates that the config points at that fold;
rejects the historical full-TRAIN annotation/axis/private bank; and validates
source-only private-bank payloads when a GPU-produced JSON is supplied.

No MMDetection/MMCV import, detector construction, CUDA initialization, image
read, or model fitting occurs here.  A metadata-only output is a recipe and
provenance record, not a fitted artifact.  A supplied ``--basis-input`` is
validated on CPU and copied only as a JSON value to the requested output.
"""

from __future__ import annotations

import argparse
import ast
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FULL_ANNOTATION = Path(
    "/home/cumt/workspace/SLIP-RS/ATR-UMOD/vehicle_finetune/"
    "annotations_dosl.json"
)
DEFAULT_FULL_AXIS = Path(
    "/home/cumt/workspace/SLIP-RS/mmdetection_sliprs/work_dirs/"
    "_frozen_visual_axes/atr_umod_freight_known_sliprs_l_gtpos_"
    "rpnobjectness_miner_axis.pth"
)
DEFAULT_FULL_PRIVATE_BANK = Path(
    "/home/cumt/workspace/SLIP-RS/mmdetection_sliprs/work_dirs/"
    "_frozen_visual_axes/atr_umod_freight_train_private_group_readout_"
    "basis_20260927.json"
)
RAW_DOMAIN_NAMES = ("car", "suv", "van", "truck", "bus")
DOMAIN_GROUP_MAP = (0, 0, 1, 2, 3)
GROUP_NAMES = ("car+suv", "van", "truck", "bus")
FOLD_SPECS = {
    "van": {"heldout_group_id": 1, "source_group_ids": (0, 2, 3)},
    "truck": {"heldout_group_id": 2, "source_group_ids": (0, 1, 3)},
    "bus": {"heldout_group_id": 3, "source_group_ids": (0, 1, 2)},
}
TASK_BASIS_SHAPE = (512, 4)
MAX_PRIVATE_RANK = 2


class ArtifactValidationError(ValueError):
    """Raised when a fold artifact would violate the source-only contract."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def fold_spec(fold: str) -> dict[str, Any]:
    name = str(fold).strip().lower()
    if name not in FOLD_SPECS:
        raise ArtifactValidationError(
            f"approved source-only artifact folds are van, truck, bus; got {fold!r}"
        )
    heldout = int(FOLD_SPECS[name]["heldout_group_id"])
    source_ids = list(FOLD_SPECS[name]["source_group_ids"])
    heldout_raw = [
        raw_id for raw_id, group_id in enumerate(DOMAIN_GROUP_MAP)
        if group_id == heldout
    ]
    return {
        "name": name,
        "heldout_group_id": heldout,
        "heldout_group": GROUP_NAMES[heldout],
        "source_group_ids": source_ids,
        "heldout_raw_domain_ids": heldout_raw,
        "source_raw_domain_ids": [
            raw_id for raw_id, group_id in enumerate(DOMAIN_GROUP_MAP)
            if group_id in source_ids
        ],
        "raw_domain_names": list(RAW_DOMAIN_NAMES),
        "merge_map": list(DOMAIN_GROUP_MAP),
        "group_names": list(GROUP_NAMES),
    }


def _strict_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _image_filename(image: Mapping[str, Any]) -> str:
    value = image.get("file_name", image.get("filename", ""))
    return str(value) if isinstance(value, str) else ""


def _normal_name(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def _is_freight(value: Any) -> bool:
    return _normal_name(value) == "freight_car"


def _load_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactValidationError(f"cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ArtifactValidationError(f"JSON root must be a mapping: {path}")
    return value


def _source_freight_rows(coco: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    categories: dict[int, str] = {}
    for category in coco.get("categories", []):
        if not isinstance(category, Mapping):
            continue
        category_id = _strict_int(category.get("id"))
        if category_id is not None and isinstance(category.get("name"), str):
            categories[category_id] = str(category["name"])
    rows = []
    for annotation in coco.get("annotations", []):
        if not isinstance(annotation, Mapping):
            continue
        values = [
            annotation.get(key) for key in
            ("domain_name", "source_class", "orig_class", "class_name")
        ]
        category_name = categories.get(_strict_int(annotation.get("category_id")), "")
        if _is_freight(category_name) or any(_is_freight(value) for value in values):
            rows.append(annotation)
    return rows


def validate_fold_annotation(
    annotation_path: Path, fold: str
) -> dict[str, Any]:
    """Validate fold TRAIN image/domain scope and return provenance counts."""

    spec = fold_spec(fold)
    coco = _load_json(annotation_path)
    images = coco.get("images")
    annotations = coco.get("annotations")
    if not isinstance(images, list) or not isinstance(annotations, list):
        raise ArtifactValidationError("fold annotation must contain images/annotations lists")
    image_ids: set[int] = set()
    filenames: set[str] = set()
    for image in images:
        if not isinstance(image, Mapping):
            raise ArtifactValidationError("fold image record is not a mapping")
        image_id = _strict_int(image.get("id"))
        if image_id is None or image_id in image_ids:
            raise ArtifactValidationError("fold image IDs must be unique integers")
        image_ids.add(image_id)
        filename = _image_filename(image)
        if filename:
            filenames.add(filename)
    group_image_ids = {group_id: set() for group_id in range(4)}
    group_gt_counts = {name: 0 for name in GROUP_NAMES}
    raw_gt_counts = {name: 0 for name in RAW_DOMAIN_NAMES}
    invalid_domain_rows: list[int] = []
    heldout_rows: list[int] = []
    unknown_image_rows: list[int] = []
    for index, annotation in enumerate(annotations):
        if not isinstance(annotation, Mapping):
            raise ArtifactValidationError("fold annotation record is not a mapping")
        image_id = _strict_int(annotation.get("image_id"))
        if image_id not in image_ids:
            unknown_image_rows.append(index)
            continue
        domain_id = _strict_int(annotation.get("domain_id"))
        if domain_id is None or not 0 <= domain_id < len(DOMAIN_GROUP_MAP):
            invalid_domain_rows.append(index)
            continue
        group_id = DOMAIN_GROUP_MAP[domain_id]
        group_image_ids[group_id].add(image_id)
        group_gt_counts[GROUP_NAMES[group_id]] += 1
        raw_gt_counts[RAW_DOMAIN_NAMES[domain_id]] += 1
        if group_id == spec["heldout_group_id"]:
            heldout_rows.append(index)
    freight_rows = _source_freight_rows(coco)
    present_groups = sorted(group_id for group_id, ids in group_image_ids.items() if ids)
    checks = {
        "heldout_group_absent_from_train": not heldout_rows,
        "exactly_expected_source_group_ids_present": (
            present_groups == sorted(spec["source_group_ids"])
        ),
        "no_freight_label_rows": not freight_rows,
        "no_unknown_image_references": not unknown_image_rows,
        "no_invalid_domain_rows": not invalid_domain_rows,
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise ArtifactValidationError(
            f"fold annotation failed source-only checks: {', '.join(failed)}"
        )
    return {
        "path": str(annotation_path.resolve()),
        "sha256": sha256(annotation_path),
        "image_count": len(image_ids),
        "annotation_count": len(annotations),
        "image_ids": sorted(image_ids),
        "filenames": sorted(filenames),
        "group_image_counts": {
            GROUP_NAMES[group_id]: len(group_image_ids[group_id])
            for group_id in range(4)
        },
        "group_gt_counts": group_gt_counts,
        "raw_domain_gt_counts": raw_gt_counts,
        "present_global_group_ids": present_groups,
        "checks": checks,
    }


def _config_base_paths(path: Path) -> list[Path]:
    """Resolve literal MMDetection ``_base_`` references without importing MMCV."""

    try:
        tree = ast.parse(path.read_text(), filename=str(path))
    except (OSError, SyntaxError):
        return []
    bases: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == "_base_"
                   for target in node.targets):
            continue
        try:
            literal = ast.literal_eval(node.value)
        except (ValueError, TypeError):
            continue
        if isinstance(literal, str):
            bases = [literal]
        elif isinstance(literal, (list, tuple)):
            bases = [item for item in literal if isinstance(item, str)]
    resolved = []
    for base in bases:
        candidate = (path.parent / base).resolve()
        if candidate.exists():
            resolved.append(candidate)
    return resolved


def _config_chain(path: Path) -> list[Path]:
    ordered: list[Path] = []
    seen: set[Path] = set()

    def visit(current: Path) -> None:
        current = current.resolve()
        if current in seen:
            return
        seen.add(current)
        for base in _config_base_paths(current):
            visit(base)
        ordered.append(current)

    visit(path)
    return ordered


def _string_literals(text: str) -> list[str]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return re.findall(r"['\"]([^'\"]+)['\"]", text)
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)]


def _resolve_literal(value: str, config_path: Path) -> Path | None:
    if not value or "\n" in value:
        return None
    candidate = Path(value)
    if candidate.is_absolute():
        return candidate.resolve()
    candidates = (
        (config_path.parent / candidate).resolve(),
        (ROOT / candidate).resolve(),
        (ROOT.parent / candidate).resolve(),
    )
    for item in candidates:
        if item.exists():
            return item
    # Retain a deterministic path even when a future fold artifact does not
    # exist yet; this lets the validator distinguish fold-local output names.
    return candidates[0]


def inspect_config_scope(
    config_path: Path,
    fold_annotation_path: Path,
    checkpoint_path: Path,
    fold: str | None = None,
) -> dict[str, Any]:
    """Inspect config inheritance and reject full-TRAIN/artifact dependencies."""

    config_path = config_path.resolve()
    fold_annotation_path = fold_annotation_path.resolve()
    checkpoint_path = checkpoint_path.resolve()
    prompt_spec = fold_spec(fold) if fold is not None else None
    chain = _config_chain(config_path)
    if not chain:
        raise ArtifactValidationError(f"config does not exist: {config_path}")
    literals: list[dict[str, str]] = []
    key_paths: list[dict[str, str]] = []
    ann_assignments: list[str] = []
    load_assignments: list[str] = []
    full_annotation_refs: list[str] = []
    full_artifact_refs: list[str] = []
    artifact_dependency_refs: list[str] = []
    artifact_keys_seen: set[str] = set()
    disabled_artifact_keys: set[str] = set()
    prompt_assignments: dict[str, list[list[str]]] = {
        "dosl_domain_prompts": [],
        "dosl_group_prompts": [],
    }
    for path in chain:
        text = path.read_text()
        for value in _string_literals(text):
            resolved = _resolve_literal(value, path)
            if resolved is None:
                continue
            entry = {"value": value, "resolved": str(resolved), "config": str(path)}
            literals.append(entry)
            if resolved == DEFAULT_FULL_ANNOTATION.resolve():
                full_annotation_refs.append(str(path))
            if resolved in {
                DEFAULT_FULL_AXIS.resolve(), DEFAULT_FULL_PRIVATE_BANK.resolve()
            }:
                full_artifact_refs.append(str(path))
        for match in re.finditer(
                r"(?P<key>ann_file|load_from|dosl_visual_axis_path|"
                r"private_group_basis_path|dosl_domain_prompts|dosl_group_prompts)\s*="
                r"\s*(?P<value>['\"])(?P<path>[^'\"]+)\2", text):
            key = match.group("key")
            value = match.group("path")
            resolved = _resolve_literal(value, path)
            if resolved is None:
                continue
            record = {"key": key, "value": value,
                      "resolved": str(resolved), "config": str(path)}
            key_paths.append(record)
            if key == "ann_file":
                ann_assignments.append(str(resolved))
            if key == "load_from":
                load_assignments.append(str(resolved))
            if key in {"dosl_visual_axis_path", "private_group_basis_path"}:
                artifact_keys_seen.add(key)
                artifact_dependency_refs.append(str(resolved))
            if key in prompt_assignments:
                prompt_assignments[key].append([value])
            if resolved == DEFAULT_FULL_ANNOTATION.resolve():
                full_annotation_refs.append(str(path))
            if resolved in {
                DEFAULT_FULL_AXIS.resolve(), DEFAULT_FULL_PRIVATE_BANK.resolve()
            }:
                full_artifact_refs.append(str(path))

        for key in ("dosl_visual_axis_path", "private_group_basis_path"):
            if re.search(rf"{re.escape(key)}\s*=\s*(?:None|False)\b", text):
                disabled_artifact_keys.add(key)
        for key in prompt_assignments:
            for match in re.finditer(
                    rf"{re.escape(key)}\s*=\s*"
                    r"(?P<expr>\[[^\]]*\]|\([^\)]*\))", text, re.S):
                prompt_assignments[key].append(
                    re.findall(r"['\"]([^'\"]+)['\"]", match.group("expr"))
                )

        # Commented/concatenated configs can evade the narrow assignment
        # regex; these basename checks remain conservative and fail closed.
        if "annotations_dosl.json" in text and str(DEFAULT_FULL_ANNOTATION) in text:
            full_annotation_refs.append(str(path))
        if (DEFAULT_FULL_AXIS.name in text or DEFAULT_FULL_PRIVATE_BANK.name in text):
            full_artifact_refs.append(str(path))
        # Prompt assignments are checked below, but a prompt name by itself
        # is not an artifact dependency.  In particular, source-only configs
        # may retain present-group prompts while disabling axis/private-bank
        # paths.

    fold_annotation_refs = [
        entry for entry in literals
        if Path(entry["resolved"]).resolve() == fold_annotation_path
    ]
    fold_annotation_refs.extend(
        entry for entry in key_paths
        if entry["key"] == "ann_file"
        and Path(entry["resolved"]).resolve() == fold_annotation_path
    )
    fold_annotation_refs = [
        dict(item) for index, item in enumerate(fold_annotation_refs)
        if item not in fold_annotation_refs[:index]
    ]
    mismatched_loads = [
        value for value in load_assignments
        if Path(value).resolve() != checkpoint_path
    ]
    # A source-only artifact extractor must not instantiate a head that loads
    # either historical full bank.  It may use generic detector components,
    # but visual-axis/private-bank paths must be disabled or fold-local in the
    # eventual training config.  The metadata-only builder therefore rejects
    # every literal dependency here and makes the policy explicit.
    effective_ann_assignment = ann_assignments[-1] if ann_assignments else None
    effective_full_annotation = bool(full_annotation_refs) and (
        effective_ann_assignment != str(DEFAULT_FULL_ANNOTATION.resolve())
        and not fold_annotation_refs
    )
    effective_full_artifact = bool(full_artifact_refs) and not (
        bool(artifact_keys_seen)
        and artifact_keys_seen <= disabled_artifact_keys
    )
    artifact_overrides_disable = bool(artifact_keys_seen) and (
        artifact_keys_seen <= disabled_artifact_keys
    )
    checks = {
        "config_exists": config_path.exists(),
        "fold_annotation_referenced": bool(fold_annotation_refs),
        "full_train_annotation_not_referenced": not effective_full_annotation,
        "full_train_axis_or_private_bank_not_referenced": not effective_full_artifact,
        "no_fold_builder_axis_or_private_bank_dependency": (
            not artifact_dependency_refs
            or artifact_overrides_disable
        ),
        "config_load_from_matches_explicit_checkpoint": not mismatched_loads,
    }
    if not checks["config_exists"]:
        raise ArtifactValidationError(f"config does not exist: {config_path}")
    if not checks["fold_annotation_referenced"]:
        raise ArtifactValidationError(
            "config inheritance does not explicitly reference the supplied fold annotation"
        )
    if effective_full_annotation:
        raise ArtifactValidationError(
            "config references full-TRAIN annotations_dosl.json; fold fitting is not isolated"
        )
    if effective_full_artifact:
        raise ArtifactValidationError(
            "config references a historical full-TRAIN visual axis/private bank"
        )
    if artifact_dependency_refs and not artifact_overrides_disable:
        raise ArtifactValidationError(
            "artifact-builder config must disable visual-axis/private-bank dependencies; "
            f"found {artifact_dependency_refs[:4]}"
        )
    if mismatched_loads:
        raise ArtifactValidationError(
            "config load_from differs from explicit initialization checkpoint"
        )
    # Held-out raw/group prompts are prohibited even when they occur in a
    # dormant auxiliary branch.  Parse only prompt assignment expressions so
    # a harmless config comment or metadata label is not treated as a prompt.
    heldout_prompt_refs: list[str] = []
    heldout_names = set()
    if prompt_spec is not None:
        heldout_names.add(prompt_spec["heldout_group"])
        heldout_names.update(
            RAW_DOMAIN_NAMES[index]
            for index in prompt_spec["heldout_raw_domain_ids"]
        )
    for values in prompt_assignments.values():
        if not values:
            continue
        effective_values = values[-1]
        heldout_prompt_refs.extend(
            value for value in effective_values
            if _normal_name(value) in {
                _normal_name(name) for name in heldout_names
            }
        )
    if heldout_prompt_refs:
        # This field is reported, but exact fold-specific prompt validation is
        # performed by validate_private_basis where the fold is explicit.  A
        # builder config that still contains the historical all-group prompts
        # is unsafe, so fail closed here as well.
        raise ArtifactValidationError(
            "config tokenizes raw/group vehicle prompts in the artifact builder: "
            f"{sorted(set(heldout_prompt_refs))}"
        )
    return {
        "config_path": str(config_path),
        "config_sha256": sha256(config_path),
        "inheritance_chain": [str(path) for path in chain],
        "fold_annotation_references": fold_annotation_refs,
        "annotation_assignments": ann_assignments,
        "load_from_assignments": load_assignments,
        "literals": literals,
        "key_paths": key_paths,
        "heldout_prompt_references": heldout_prompt_refs,
        "checks": checks,
        "artifact_dependencies_disabled": True,
    }


def _shape(value: Any) -> tuple[int, ...]:
    if isinstance(value, (list, tuple)):
        if not value:
            return (0,)
        child_shapes = [_shape(item) for item in value]
        if any(child != child_shapes[0] for child in child_shapes[1:]):
            raise ArtifactValidationError("ragged tensor-like artifact")
        return (len(value),) + child_shapes[0]
    return ()


def _flatten(value: Any) -> list[float]:
    if isinstance(value, (list, tuple)):
        result: list[float] = []
        for item in value:
            result.extend(_flatten(item))
        return result
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ArtifactValidationError("tensor-like artifact contains non-numeric value")
    value = float(value)
    if not math.isfinite(value):
        raise ArtifactValidationError("tensor-like artifact contains non-finite value")
    return [value]


def _matrix_columns(value: Any) -> list[list[float]]:
    matrix_shape = _shape(value)
    if len(matrix_shape) != 2:
        raise ArtifactValidationError(f"expected a rank-2 matrix, got shape {matrix_shape}")
    rows = value
    return [list(column) for column in zip(*rows)]


def _dot(left: Sequence[float], right: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(left, right))


def _rank(columns: Sequence[Sequence[float]], tolerance: float = 1e-7) -> int:
    """Small pure-Python Gram-Schmidt rank for 512-dimensional metadata."""

    basis: list[list[float]] = []
    for source in columns:
        vector = [float(value) for value in source]
        scale = max((abs(value) for value in vector), default=0.0)
        if scale == 0.0:
            continue
        for previous in basis:
            coefficient = _dot(vector, previous)
            vector = [value - coefficient * base for value, base in zip(vector, previous)]
        norm = math.sqrt(_dot(vector, vector))
        if norm > tolerance * max(scale, 1.0):
            basis.append([value / norm for value in vector])
    return len(basis)


def _check_orthonormal(matrix: Any, tolerance: float = 1e-4) -> bool:
    columns = _matrix_columns(matrix)
    for index, left in enumerate(columns):
        for other, right in enumerate(columns):
            expected = 1.0 if index == other else 0.0
            if abs(_dot(left, right) - expected) > tolerance:
                return False
    return True


def _contains_heldout_prompt(value: Any, spec: Mapping[str, Any]) -> bool:
    heldout_group = _normal_name(spec["heldout_group"])
    heldout_raw = {
        _normal_name(RAW_DOMAIN_NAMES[index])
        for index in spec["heldout_raw_domain_ids"]
    }
    if isinstance(value, str):
        normalized = _normal_name(value)
        return normalized in {heldout_group, *heldout_raw}
    if isinstance(value, Mapping):
        return any(_contains_heldout_prompt(item, spec)
                   for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_heldout_prompt(item, spec) for item in value)
    return False


def validate_private_basis(
    payload: Mapping[str, Any],
    fold: str,
    *,
    annotation_path: Path | None = None,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Validate a GPU-produced source-only private basis on CPU."""

    spec = fold_spec(fold)
    required = {"group_ids", "group_map", "group_means", "basis", "task_basis"}
    missing = sorted(required - set(payload))
    if missing:
        raise ArtifactValidationError(
            f"private basis is missing required fields: {missing}"
        )
    raw_group_ids = payload["group_ids"]
    if not isinstance(raw_group_ids, (list, tuple)):
        raise ArtifactValidationError("group_ids must be a list")
    group_ids = [_strict_int(value) for value in raw_group_ids]
    if any(value is None for value in group_ids):
        raise ArtifactValidationError("group_ids must contain integer global IDs")
    group_ids = [int(value) for value in group_ids]
    if group_ids != list(spec["source_group_ids"]):
        raise ArtifactValidationError(
            f"source-only {fold} bank must contain global IDs {spec['source_group_ids']}, "
            f"got {group_ids}"
        )
    if spec["heldout_group_id"] in group_ids:
        raise ArtifactValidationError("held-out global group appears in private bank")
    group_map = payload["group_map"]
    if list(group_map) != list(DOMAIN_GROUP_MAP):
        raise ArtifactValidationError(
            f"group_map must retain global raw semantics {list(DOMAIN_GROUP_MAP)}"
        )
    means_shape = _shape(payload["group_means"])
    basis_shape = _shape(payload["basis"])
    task_shape = _shape(payload["task_basis"])
    expected_means_shape = (len(group_ids), 512)
    if means_shape != expected_means_shape:
        raise ArtifactValidationError(
            f"group_means must have shape {expected_means_shape}, got {means_shape}"
        )
    if len(basis_shape) != 2 or basis_shape[0] != 512:
        raise ArtifactValidationError(
            f"basis must have shape (512, rank), got {basis_shape}"
        )
    rank = basis_shape[1]
    if not 0 < rank <= MAX_PRIVATE_RANK:
        raise ArtifactValidationError(
            f"centered source contrast rank must be in 1..{MAX_PRIVATE_RANK}, got {rank}"
        )
    if task_shape != TASK_BASIS_SHAPE:
        raise ArtifactValidationError(
            f"task_basis must retain shape {TASK_BASIS_SHAPE}, got {task_shape}"
        )
    # Validate finiteness before any arithmetic.
    means = _flatten(payload["group_means"])
    basis = _flatten(payload["basis"])
    task = _flatten(payload["task_basis"])
    del means, basis, task
    if not _check_orthonormal(payload["basis"]):
        raise ArtifactValidationError("private basis columns are not orthonormal")
    if not _check_orthonormal(payload["task_basis"]):
        raise ArtifactValidationError("task_basis columns are not orthonormal")
    basis_columns = _matrix_columns(payload["basis"])
    task_columns = _matrix_columns(payload["task_basis"])
    if any(abs(_dot(left, right)) > 1e-4
           for left in basis_columns for right in task_columns):
        raise ArtifactValidationError("private basis is not orthogonal to task_basis")

    mean_rows = payload["group_means"]
    center = [
        sum(float(row[index]) for row in mean_rows) / len(mean_rows)
        for index in range(512)
    ]
    centered_columns = [
        [float(row[index]) - center[index] for row in mean_rows]
        for index in range(512)
    ]
    contrast_rank = _rank(centered_columns)
    if contrast_rank > MAX_PRIVATE_RANK:
        raise ArtifactValidationError(
            f"centered source contrast rank {contrast_rank} exceeds {MAX_PRIVATE_RANK}"
        )
    declared_rank = payload.get("rank", rank)
    if _strict_int(declared_rank) != rank:
        raise ArtifactValidationError(
            f"declared private rank {declared_rank!r} disagrees with basis shape {rank}"
        )
    for key in ("group_prompts", "domain_prompts", "prompts", "source_prompts"):
        if key in payload and _contains_heldout_prompt(payload[key], spec):
            raise ArtifactValidationError(
                f"held-out group/raw prompt appears in source-only field {key}"
            )
    metadata = payload.get("metadata", {})
    if metadata is not None and not isinstance(metadata, Mapping):
        raise ArtifactValidationError("metadata must be a mapping when present")
    if isinstance(metadata, Mapping):
        metadata_ids = metadata.get("source_group_ids")
        if metadata_ids is not None and list(metadata_ids) != group_ids:
            raise ArtifactValidationError("metadata source_group_ids disagree with bank")
        metadata_heldout = metadata.get("heldout_group_id")
        if metadata_heldout is not None and _strict_int(metadata_heldout) != spec["heldout_group_id"]:
            raise ArtifactValidationError("metadata heldout group disagrees with fold")
    annotation_match = None
    checkpoint_match = None
    if annotation_path is not None:
        annotation_match = _metadata_hash_matches(
            payload, annotation_path.resolve(), sha256(annotation_path)
        )
    if checkpoint_path is not None:
        checkpoint_match = _metadata_hash_matches(
            payload, checkpoint_path.resolve(), sha256(checkpoint_path)
        )
    return {
        "group_ids": group_ids,
        "heldout_group_id": spec["heldout_group_id"],
        "source_group_ids": list(spec["source_group_ids"]),
        "group_map": list(DOMAIN_GROUP_MAP),
        "group_means_shape": list(means_shape),
        "basis_shape": list(basis_shape),
        "task_basis_shape": list(task_shape),
        "basis_rank": rank,
        "centered_contrast_rank": contrast_rank,
        "heldout_row_present": False,
        "heldout_prompt_present": False,
        "annotation_metadata_hash_match": annotation_match,
        "checkpoint_metadata_hash_match": checkpoint_match,
        "checks": {
            "exact_source_global_group_ids": True,
            "no_heldout_group_row": True,
            "rank_at_most_two": contrast_rank <= MAX_PRIVATE_RANK,
            "task_basis_shape_512x4": task_shape == TASK_BASIS_SHAPE,
            "no_fabricated_heldout_statistics": True,
        },
    }


def _metadata_hash_matches(
    payload: Mapping[str, Any], path: Path, digest: str
) -> bool | None:
    candidates: list[tuple[str, str]] = []
    for key in ("annotation_path", "checkpoint", "config"):
        value = payload.get(key)
        if isinstance(value, str):
            candidates.append((value, ""))
    hashes = payload.get("hashes")
    if isinstance(hashes, Mapping):
        for key, value in hashes.items():
            if isinstance(key, str) and isinstance(value, str):
                candidates.append((key, value))
    metadata = payload.get("metadata")
    if isinstance(metadata, Mapping):
        value = metadata.get("annotation_path")
        if isinstance(value, str):
            candidates.append((value, str(metadata.get("annotation_sha256", ""))))
        value = metadata.get("checkpoint")
        if isinstance(value, str):
            candidates.append((value, str(metadata.get("checkpoint_sha256", ""))))
    matched = False
    saw_path = False
    for raw_path, raw_hash in candidates:
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            continue
        if candidate.resolve() != path:
            continue
        saw_path = True
        matched = matched or raw_hash == digest
    return matched if saw_path else None


def build_artifact_metadata(
    *,
    fold: str,
    config_path: Path,
    annotation_path: Path,
    checkpoint_path: Path,
    output_path: Path,
    basis_input: Path | None = None,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Validate explicit fold inputs and return/write-safe artifact metadata."""

    spec = fold_spec(fold)
    config_path = Path(config_path).resolve()
    annotation_path = Path(annotation_path).resolve()
    checkpoint_path = Path(checkpoint_path).resolve()
    output_path = Path(output_path).resolve()
    for path, label in (
        (config_path, "config"),
        (annotation_path, "fold annotation"),
        (checkpoint_path, "initialization checkpoint"),
    ):
        if not path.exists():
            raise ArtifactValidationError(f"{label} does not exist: {path}")
    annotation_audit = validate_fold_annotation(annotation_path, fold)
    config_audit = inspect_config_scope(
        config_path, annotation_path, checkpoint_path, fold)
    manifest_audit: dict[str, Any] | None = None
    if manifest_path is not None:
        manifest_path = Path(manifest_path).resolve()
        manifest = _load_json(manifest_path)
        fold_record = manifest.get("folds", {}).get(fold)
        if not isinstance(fold_record, Mapping):
            raise ArtifactValidationError(
                f"manifest has no {fold} fold record: {manifest_path}"
            )
        expected = fold_record.get("outputs", {}).get("train_annotation", {})
        if (expected.get("path") and
                Path(expected["path"]).resolve() != annotation_path):
            raise ArtifactValidationError(
                "fold annotation does not match manifest train output path"
            )
        if expected.get("sha256") and expected["sha256"] != annotation_audit["sha256"]:
            raise ArtifactValidationError(
                "fold annotation hash does not match manifest"
            )
        manifest_audit = {
            "path": str(manifest_path),
            "sha256": sha256(manifest_path),
            "fold_record_checked": True,
        }

    basis_audit: dict[str, Any] | None = None
    basis_payload: Mapping[str, Any] | None = None
    if basis_input is not None:
        basis_input = Path(basis_input).resolve()
        if not basis_input.exists():
            raise ArtifactValidationError(f"basis input does not exist: {basis_input}")
        basis_payload = _load_json(basis_input)
        basis_audit = validate_private_basis(
            basis_payload,
            fold,
            annotation_path=annotation_path,
            checkpoint_path=checkpoint_path,
        )

    metadata: dict[str, Any] = {
        "schema": "ood450_loo_artifact_metadata_v1",
        "artifact_status": "validated_basis" if basis_payload is not None else "metadata_only_gpu_fit_required",
        "generated_at": datetime.now().astimezone().isoformat(),
        "command": " ".join(sys.argv),
        "tool": str(Path(__file__).resolve()),
        "tool_sha256": sha256(Path(__file__).resolve()),
        "fold": spec,
        "fit_scope": {
            "annotation_path": str(annotation_path),
            "annotation_sha256": annotation_audit["sha256"],
            "image_count": annotation_audit["image_count"],
            "annotation_count": annotation_audit["annotation_count"],
            "source_global_group_ids": list(spec["source_group_ids"]),
            "heldout_global_group_id": spec["heldout_group_id"],
            "test_data_used_for_fitting": False,
        },
        "initialization": {
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": sha256(checkpoint_path),
            "pretraining_group_exposure_unknown": True,
        },
        "builder": {
            "config": config_audit,
            "artifact_dependencies_disabled": True,
            "gpu_started": False,
            "images_read": False,
            "model_fitted": False,
        },
        "private_basis_contract": {
            "source_global_group_ids": list(spec["source_group_ids"]),
            "heldout_global_group_id": spec["heldout_group_id"],
            "raw_domain_map": list(DOMAIN_GROUP_MAP),
            "centered_private_contrast_rank_max": MAX_PRIVATE_RANK,
            "task_basis_shape": list(TASK_BASIS_SHAPE),
            "heldout_mean_or_prompt_or_row_allowed": False,
        },
        "annotation_audit": annotation_audit,
        "manifest_audit": manifest_audit,
        "basis_input": {
            "path": str(basis_input) if basis_input is not None else None,
            "sha256": sha256(basis_input) if basis_input is not None else None,
            "validation": basis_audit,
        },
        "output_path": str(output_path),
    }
    if basis_payload is not None:
        # Keep the validated numerical payload in the output so the output is
        # directly consumable by the source-only head, while adding metadata
        # that preserves global IDs and fold hashes.  No row is synthesized.
        result = dict(basis_payload)
        result["metadata"] = dict(
            basis_payload.get("metadata", {})
            if isinstance(basis_payload.get("metadata"), Mapping) else {}
        )
        result["metadata"].update(metadata)
        return _jsonable(result)
    return _jsonable(metadata)


def _write_json_nonoverwriting(path: Path, value: Mapping[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return sha256(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", required=True, choices=tuple(FOLD_SPECS))
    parser.add_argument("--config", "--fold-config", dest="config",
                        required=True, type=Path,
                        help="Explicit fold-scoped builder config")
    parser.add_argument("--annotation", "--fold-annotation", dest="annotation",
                        required=True, type=Path,
                        help="Explicit fold TRAIN annotation")
    parser.add_argument("--checkpoint", "--initialization-checkpoint",
                        dest="checkpoint", required=True, type=Path,
                        help="Explicit fixed initialization checkpoint")
    parser.add_argument("--output", "--output-path", dest="output",
                        required=True, type=Path,
                        help="Non-overwriting metadata/private-bank output path")
    parser.add_argument("--basis-input", type=Path, default=None,
                        help="Optional GPU-produced source-only private basis JSON")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="Optional data-builder manifest for path/hash cross-check")
    args = parser.parse_args(argv)
    result = build_artifact_metadata(
        fold=args.fold,
        config_path=args.config,
        annotation_path=args.annotation,
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        basis_input=args.basis_input,
        manifest_path=args.manifest,
    )
    output_hash = _write_json_nonoverwriting(args.output, result)
    print(json.dumps({
        "output": str(Path(args.output).resolve()),
        "sha256": output_hash,
        "fold": args.fold,
        "artifact_status": result.get("artifact_status", "validated_basis"),
        "gpu_started": False,
        "source_group_ids": result.get("metadata", result).get(
            "private_basis_contract", result.get("fold", {})
        ).get("source_global_group_ids", result.get("fold", {}).get("source_group_ids")),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


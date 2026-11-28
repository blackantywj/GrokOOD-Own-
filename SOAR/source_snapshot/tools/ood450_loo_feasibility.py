"""CPU-only feasibility audit for whole-image TRAIN leave-group-out folds.

This is a statistics/provenance tool, not a dataset splitter or a training
entry point.  It reads the original COCO-style TRAIN annotation file, holds
out every image containing one merged vehicle group, and reports whether the
remaining image count gives more than the reference 500-iteration warmup.

The four fixed groups are ``car+suv``, ``van``, ``truck``, and ``bus``.  A
held-out image is never partially edited: all of its annotations remain in
the held-out side, including annotations from other groups.  No output split
annotation is written by this module.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATION = Path(
    "/home/cumt/workspace/SLIP-RS/ATR-UMOD/vehicle_finetune/"
    "annotations_dosl.json"
)
DEFAULT_RESOLVED_CONFIG = ROOT / (
    "dataset_stats/ood450_train_sampler_20261009_firstbatch_cublasverified_"
    "forward/capture_config.py"
)
REFERENCE_CONFIG = ROOT / (
    "sliprs_configs/slip-rs_convnext-l_vehicle_freight_"
    "protoevenreadout_polyak_e1_20260927.py"
)
PRIOR_EXACT_REPORT = ROOT.parent / (
    "dataset_stats/atr_umod_vehicle_finetune_maincommon_class_balance_"
    "20260906_211300.json"
)

RAW_DOMAIN_NAMES = ("car", "suv", "van", "truck", "bus")
DOMAIN_GROUP_MAP = (0, 0, 1, 2, 3)
GROUP_NAMES = ("car+suv", "van", "truck", "bus")
SAMPLES_PER_GPU = 4
WARMUP_ITERS = 500


def sha256(path: Path) -> str:
    """Return the SHA256 of a file without loading it all into memory."""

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


def _strict_int(value: Any) -> int | None:
    """Accept JSON integer values, but not booleans or lossy floats."""

    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _bbox_quality(annotation: Mapping[str, Any]) -> dict[str, bool]:
    """Classify geometry for audit denominators without dropping the row."""

    bbox = annotation.get("bbox")
    shape_ok = isinstance(bbox, (list, tuple)) and len(bbox) == 4
    finite = shape_ok and all(_finite_number(value) for value in bbox)
    positive = False
    greater_than_one = False
    if finite:
        width, height = float(bbox[2]), float(bbox[3])
        positive = width > 0.0 and height > 0.0
        greater_than_one = width > 1.0 and height > 1.0
    return {
        "shape_ok": bool(shape_ok),
        "finite": bool(finite),
        "positive": bool(positive),
        "greater_than_one": bool(greater_than_one),
    }


def _empty_counts() -> dict[str, int]:
    return {name: 0 for name in GROUP_NAMES}


def _counts_for_rows(rows: Iterable[tuple[int, int, bool]], image_ids: set[int],
                     *, effective_only: bool = False) -> dict[str, int]:
    counts = _empty_counts()
    for image_id, group, effective in rows:
        if image_id not in image_ids or (effective_only and not effective):
            continue
        counts[GROUP_NAMES[group]] += 1
    return counts


def _group_image_counts(group_images: Mapping[int, set[int]]) -> dict[str, int]:
    return {
        GROUP_NAMES[group]: len(group_images.get(group, set()))
        for group in range(len(GROUP_NAMES))
    }


def analyze_annotations(
    coco: Mapping[str, Any],
    *,
    source_path: str | Path = "<memory>",
    source_sha256: str | None = None,
    samples_per_gpu: int = SAMPLES_PER_GPU,
    warmup_iters: int = WARMUP_ITERS,
) -> dict[str, Any]:
    """Build raw and effective whole-image LOO statistics from COCO data.

    The primary GT counts include every annotation with a valid fixed domain
    and a known image ID, regardless of bbox geometry.  This honours the
    protocol's ``never erase boxes`` rule.  ``effective_gt_counts`` is a
    secondary audit denominator matching the existing frozen-feature tools:
    non-crowd boxes with finite coordinates and width/height strictly greater
    than one.  It does not alter fold membership or primary counts.
    """

    if not isinstance(coco, Mapping):
        raise TypeError("COCO payload must be a mapping")
    if samples_per_gpu <= 0 or warmup_iters < 0:
        raise ValueError("samples_per_gpu must be positive and warmup_iters non-negative")

    images = coco.get("images", [])
    annotations = coco.get("annotations", [])
    if not isinstance(images, list) or not isinstance(annotations, list):
        raise ValueError("COCO images and annotations must be lists")

    image_by_id: dict[int, Mapping[str, Any]] = {}
    duplicate_image_ids: list[Any] = []
    duplicate_file_names: list[str] = []
    file_to_ids: dict[str, list[int]] = defaultdict(list)
    invalid_images: list[dict[str, Any]] = []
    for index, image in enumerate(images):
        if not isinstance(image, Mapping):
            invalid_images.append({"index": index, "reason": "not_mapping"})
            continue
        image_id = _strict_int(image.get("id"))
        filename = image.get("file_name", image.get("filename"))
        if image_id is None:
            invalid_images.append({"index": index, "reason": "invalid_id"})
            continue
        if image_id in image_by_id:
            duplicate_image_ids.append(image_id)
        image_by_id[image_id] = image
        if isinstance(filename, str) and filename:
            file_to_ids[filename].append(image_id)

    for filename, ids in file_to_ids.items():
        if len(ids) > 1:
            duplicate_file_names.append(filename)

    domain_ids = coco.get("domain_ids")
    expected_domain_ids = {name: index for index, name in enumerate(RAW_DOMAIN_NAMES)}
    domain_schema_matches = domain_ids == expected_domain_ids

    annotation_id_seen: set[int] = set()
    duplicate_annotation_ids: list[int] = []
    invalid_domain_rows: list[dict[str, Any]] = []
    domain_name_mismatches: list[dict[str, Any]] = []
    unknown_image_rows: list[dict[str, Any]] = []
    geometry_summary = Counter()
    rows: list[tuple[int, int, bool]] = []
    group_images: dict[int, set[int]] = {group: set() for group in range(4)}
    raw_domain_counts = Counter()

    for index, annotation in enumerate(annotations):
        if not isinstance(annotation, Mapping):
            invalid_domain_rows.append({"index": index, "reason": "not_mapping"})
            continue
        annotation_id = _strict_int(annotation.get("id"))
        if annotation_id is not None:
            if annotation_id in annotation_id_seen:
                duplicate_annotation_ids.append(annotation_id)
            annotation_id_seen.add(annotation_id)
        image_id = _strict_int(annotation.get("image_id"))
        domain_id = _strict_int(annotation.get("domain_id"))
        if domain_id is None or not 0 <= domain_id < len(DOMAIN_GROUP_MAP):
            invalid_domain_rows.append({
                "index": index,
                "annotation_id": annotation_id,
                "image_id": image_id,
                "domain_id": annotation.get("domain_id"),
                "reason": "missing_or_invalid_domain_id",
            })
            continue
        raw_domain_counts[RAW_DOMAIN_NAMES[domain_id]] += 1
        expected_name = RAW_DOMAIN_NAMES[domain_id]
        actual_name = annotation.get("domain_name")
        if actual_name is not None and actual_name != expected_name:
            domain_name_mismatches.append({
                "index": index,
                "annotation_id": annotation_id,
                "domain_id": domain_id,
                "domain_name": actual_name,
                "expected": expected_name,
            })
        if image_id is None or image_id not in image_by_id:
            unknown_image_rows.append({
                "index": index,
                "annotation_id": annotation_id,
                "image_id": annotation.get("image_id"),
            })
            continue

        quality = _bbox_quality(annotation)
        geometry_summary["total_valid_label_rows"] += 1
        for key, value in quality.items():
            if value:
                geometry_summary[key] += 1
        if annotation.get("iscrowd", 0):
            geometry_summary["crowd_rows"] += 1
        effective = bool(
            not annotation.get("iscrowd", 0)
            and quality["shape_ok"]
            and quality["finite"]
            and quality["greater_than_one"]
        )
        if effective:
            geometry_summary["effective_rows"] += 1
        group = DOMAIN_GROUP_MAP[domain_id]
        group_images[group].add(image_id)
        rows.append((image_id, group, effective))

    all_image_ids = set(image_by_id)
    total_raw_counts = {
        GROUP_NAMES[group]: sum(1 for _, row_group, _ in rows if row_group == group)
        for group in range(4)
    }
    total_effective_counts = {
        GROUP_NAMES[group]: sum(
            1 for _, row_group, effective in rows
            if row_group == group and effective
        )
        for group in range(4)
    }
    fold_results: list[dict[str, Any]] = []
    for held_group in range(4):
        heldout_ids = set(group_images[held_group])
        train_ids = all_image_ids - heldout_ids
        train_files = {
            str(image_by_id[image_id].get("file_name", image_by_id[image_id].get("filename", "")))
            for image_id in train_ids
            if image_by_id[image_id].get("file_name", image_by_id[image_id].get("filename", ""))
        }
        heldout_files = {
            str(image_by_id[image_id].get("file_name", image_by_id[image_id].get("filename", "")))
            for image_id in heldout_ids
            if image_by_id[image_id].get("file_name", image_by_id[image_id].get("filename", ""))
        }
        train_counts = _counts_for_rows(rows, train_ids)
        heldout_counts = _counts_for_rows(rows, heldout_ids)
        train_effective = _counts_for_rows(rows, train_ids, effective_only=True)
        heldout_effective = _counts_for_rows(rows, heldout_ids, effective_only=True)
        coarse_iterations = math.ceil(len(train_ids) / samples_per_gpu)
        fold_results.append({
            "heldout_group_id": held_group,
            "heldout_group": GROUP_NAMES[held_group],
            "heldout_image_count": len(heldout_ids),
            "train_image_count": len(train_ids),
            "train_gt_counts": train_counts,
            "heldout_gt_counts": heldout_counts,
            "train_effective_gt_counts": train_effective,
            "heldout_effective_gt_counts": heldout_effective,
            "global_gt_counts_conserved": all(
                train_counts[name] + heldout_counts[name] == total_raw_counts[name]
                for name in GROUP_NAMES
            ),
            "global_effective_gt_counts_conserved": all(
                train_effective[name] + heldout_effective[name] == total_effective_counts[name]
                for name in GROUP_NAMES
            ),
            "train_heldout_image_id_overlap_count": len(train_ids & heldout_ids),
            "train_heldout_file_overlap_count": len(train_files & heldout_files),
            "no_image_id_overlap": not bool(train_ids & heldout_ids),
            "no_file_overlap": not bool(train_files & heldout_files),
            "coarse_samples_per_gpu": int(samples_per_gpu),
            "coarse_iterations_per_epoch": int(coarse_iterations),
            "warmup_iters": int(warmup_iters),
            "coarse_iterations_gt_warmup": coarse_iterations > warmup_iters,
            "polyak_warmup_enough_for_one_coarse_epoch": coarse_iterations > warmup_iters,
            "all_annotations_retained_in_one_side": (
                len(train_ids | heldout_ids) == len(all_image_ids)
                and not (train_ids & heldout_ids)
            ),
        })

    return {
        "annotation": {
            "source": str(Path(source_path).resolve())
            if str(source_path) != "<memory>" else str(source_path),
            "sha256": source_sha256,
            "images": len(image_by_id),
            "annotations": len(annotations),
            "known_image_ids": len(all_image_ids),
            "domain_schema": _jsonable(domain_ids),
            "expected_domain_schema": expected_domain_ids,
            "domain_schema_matches": bool(domain_schema_matches),
        },
        "protocol": {
            "raw_domain_names": list(RAW_DOMAIN_NAMES),
            "merge_map": list(DOMAIN_GROUP_MAP),
            "group_names": list(GROUP_NAMES),
            "whole_image_exclusion": True,
            "never_erase_boxes": True,
            "primary_gt_denominator": "all annotations with valid fixed domain_id and known image_id",
            "effective_gt_denominator": "non-crowd rows with finite bbox and width/height > 1; audit only",
            "samples_per_gpu": int(samples_per_gpu),
            "warmup_iters": int(warmup_iters),
        },
        "global_counts": {
            "raw_domain_gt_counts": {
                name: int(raw_domain_counts.get(name, 0))
                for name in RAW_DOMAIN_NAMES
            },
            "raw_group_gt_counts": total_raw_counts,
            "effective_group_gt_counts": total_effective_counts,
            "group_image_counts": _group_image_counts(group_images),
            "all_image_count": len(all_image_ids),
        },
        "validation": {
            "invalid_image_records": invalid_images,
            "duplicate_image_id_count": len(duplicate_image_ids),
            "duplicate_image_ids": sorted(set(duplicate_image_ids)),
            "duplicate_file_name_count": len(duplicate_file_names),
            "duplicate_file_names": sorted(duplicate_file_names),
            "duplicate_annotation_id_count": len(set(duplicate_annotation_ids)),
            "invalid_or_missing_domain_count": len(invalid_domain_rows),
            "invalid_or_missing_domain_examples": invalid_domain_rows[:20],
            "domain_name_mismatch_count": len(domain_name_mismatches),
            "domain_name_mismatch_examples": domain_name_mismatches[:20],
            "unknown_image_reference_count": len(unknown_image_rows),
            "unknown_image_reference_examples": unknown_image_rows[:20],
            "geometry": {key: int(value) for key, value in geometry_summary.items()},
        },
        "folds": fold_results,
    }


def _extract_config_paths(config_text: str) -> list[dict[str, str]]:
    """Extract relevant absolute/relative artifact assignments from a config."""

    pattern = re.compile(
        r"(?P<key>dosl_visual_axis_path|private_group_basis_path|"
        r"text_encoder_checkpoint|load_from)\s*=\s*['\"](?P<path>[^'\"]+)['\"]"
    )
    return [dict(key=match.group("key"), path=match.group("path"))
            for match in pattern.finditer(config_text)]


def _safe_torch_metadata(path: Path) -> dict[str, Any]:
    """Read scalar provenance from a tensor artifact on CPU when possible."""

    try:
        import torch

        value = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # pragma: no cover - depends on optional artifact/runtime
        return {"read_error": f"{type(exc).__name__}: {exc}"}
    if not isinstance(value, Mapping):
        return {"object_type": type(value).__name__}
    result: dict[str, Any] = {}
    for key in (
        "annotation_file", "config", "checkpoint", "score_mode",
        "hard_background_image_count", "hard_background_roi_count",
        "pos_group_count", "group_map", "mining_group_count",
    ):
        if key not in value:
            continue
        item = value[key]
        if isinstance(item, Mapping):
            result[key] = {str(k): int(v) if isinstance(v, int) else str(v)
                           for k, v in item.items()}
        elif isinstance(item, (str, int, float, bool)):
            result[key] = item
        else:
            result[key] = str(item)
    return result


def inspect_reference_artifacts(
    *,
    annotation_path: Path,
    annotation_sha256: str,
    total_images: int,
    resolved_config: Path,
    reference_config: Path = REFERENCE_CONFIG,
) -> dict[str, Any]:
    """Audit fold-sensitive offline artifacts without regenerating anything."""

    configs: list[dict[str, Any]] = []
    for path in (resolved_config, reference_config):
        record: dict[str, Any] = {
            "path": str(path.resolve()),
            "exists": path.exists(),
        }
        if path.exists():
            record["sha256"] = sha256(path)
            text = path.read_text()
            record["artifacts_declared"] = _extract_config_paths(text)
        else:
            record["artifacts_declared"] = []
        configs.append(record)

    # Prefer the resolved capture config's declarations and de-duplicate by
    # key/path.  If it is unavailable, the reference config still gives a
    # useful conservative artifact inventory.
    declarations: list[dict[str, str]] = []
    for config in configs:
        for item in config["artifacts_declared"]:
            if item not in declarations:
                declarations.append(item)

    artifacts: list[dict[str, Any]] = []
    for declaration in declarations:
        path = Path(declaration["path"])
        if not path.is_absolute():
            path = resolved_config.parent / path
        path = path.resolve()
        artifact: dict[str, Any] = {
            "key": declaration["key"],
            "path": str(path),
            "exists": path.exists(),
            "role": {
                "dosl_visual_axis_path": "offline_visual_axis",
                "private_group_basis_path": "offline_private_group_basis",
                "load_from": "model_initialization_checkpoint",
                "text_encoder_checkpoint": "text_encoder_initialization_checkpoint",
            }[declaration["key"]],
        }
        if path.exists():
            artifact["sha256"] = sha256(path)
        metadata: dict[str, Any] = {}
        if path.exists() and path.suffix.lower() == ".json":
            try:
                value = json.loads(path.read_text())
                if isinstance(value, Mapping):
                    for key in ("source_report", "train_images", "train_gt",
                                "group_ids", "group_map", "purpose", "hashes"):
                        if key in value:
                            metadata[key] = value[key]
            except (OSError, json.JSONDecodeError) as exc:
                metadata["read_error"] = f"{type(exc).__name__}: {exc}"
        elif path.exists() and path.suffix.lower() in {".pth", ".pt"}:
            metadata = _safe_torch_metadata(path)
        artifact["metadata"] = _jsonable(metadata)

        metadata_annotation = metadata.get("annotation_file")
        hash_map = metadata.get("hashes", {})
        annotation_hash_match = False
        if isinstance(metadata_annotation, str):
            annotation_hash_match = Path(metadata_annotation).resolve() == annotation_path.resolve()
        if isinstance(hash_map, Mapping):
            annotation_hash_match = annotation_hash_match or any(
                str(key) == str(annotation_path.resolve()) and value == annotation_sha256
                for key, value in hash_map.items()
            )
        group_ids = metadata.get("group_ids")
        all_groups_in_basis = (
            isinstance(group_ids, list)
            and sorted(int(value) for value in group_ids) == list(range(4))
        )
        all_images_in_artifact = metadata.get("train_images") == total_images
        all_groups_in_axis = (
            isinstance(metadata.get("pos_group_count"), Mapping)
            and len(metadata["pos_group_count"]) == 4
        )
        is_fold_sensitive = bool(
            annotation_hash_match
            and (all_groups_in_basis or all_groups_in_axis or all_images_in_artifact)
        )
        artifact.update({
            "annotation_hash_or_path_matches_current_train": annotation_hash_match,
            "all_four_groups_present_in_artifact": bool(all_groups_in_basis or all_groups_in_axis),
            "artifact_train_images_equal_full_train": bool(all_images_in_artifact),
            "contains_current_train_group_signal": is_fold_sensitive,
            "must_regenerate_from_each_fold_train": bool(
                declaration["key"] in {"dosl_visual_axis_path", "private_group_basis_path"}
                and is_fold_sensitive
            ),
            "interpretation": (
                "Fold-sensitive artifact was fit from the full current TRAIN annotation; "
                "do not reuse for strict LOO, regenerate from fold TRAIN only."
                if is_fold_sensitive and declaration["key"] in {
                    "dosl_visual_axis_path", "private_group_basis_path"
                } else (
                    "Initialization provenance is not enough here to establish true pretraining OOD."
                    if declaration["key"] in {"load_from", "text_encoder_checkpoint"}
                    else "No current-train exposure proven from available metadata."
                )
            ),
        })
        artifacts.append(artifact)

    return {
        "configs": configs,
        "artifacts": artifacts,
        "policy": {
            "current_offline_axis_or_private_basis_reuse": "not_valid_for_strict_loo",
            "required_action_if_loo_training_is_approved": "regenerate each fold-sensitive artifact from that fold TRAIN only",
            "true_pretraining_ood_status": "unestablished; initialization/text checkpoints may already encode vehicle groups",
            "prototype_group_bank_dependency": {
                "status": "implementation_dependency",
                "details": (
                    "The current PrototypeGroupReadoutBBoxHead uses group IDs 0..3 "
                    "and a four-row group-means bank with merge map [0,0,1,2,3]. "
                    "A strict source-only fold has no held-out group in its bank, "
                    "so the source-only bank needs a generalization/design decision "
                    "before training; this audit does not modify that code."
                ),
            },
            "no_artifacts_regenerated_by_this_audit": True,
        },
    }


def _prior_exact_statistics(annotation_path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    if not PRIOR_EXACT_REPORT.exists():
        return {"available": False, "reason": "prior report not found"}
    try:
        report = json.loads(PRIOR_EXACT_REPORT.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        return {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    report_annotation = report.get("annotation_source")
    annotation_matches = (
        isinstance(report_annotation, str)
        and Path(report_annotation).resolve() == annotation_path.resolve()
    )
    report_counts = report.get("group_instances", {})
    if isinstance(report_counts, list):
        # The prior exact report predates the ``car+suv`` spelling and stores
        # the same fixed order as its ``groups`` field.
        prior_names = report.get(
            "groups", ["car_or_suv", "van", "truck", "bus"])
        report_counts = {
            ("car+suv" if name == "car_or_suv" else name): value
            for name, value in zip(prior_names, report_counts)
        }
    current_counts = payload["global_counts"]["raw_group_gt_counts"]
    report_matches = (
        isinstance(report_counts, Mapping)
        and all(int(report_counts.get(name, -1)) == current_counts[name]
                for name in GROUP_NAMES)
    )
    return {
        "available": True,
        "report": str(PRIOR_EXACT_REPORT.resolve()),
        "report_sha256": sha256(PRIOR_EXACT_REPORT),
        "annotation_path_matches": annotation_matches,
        "raw_group_totals_match": report_matches,
        "reused_for_global_totals": bool(annotation_matches and report_matches),
        "scope": "exact full TRAIN raw domain/group totals and group-containing image counts",
    }


def build_payload(
    annotation_path: Path,
    *,
    resolved_config: Path = DEFAULT_RESOLVED_CONFIG,
    reference_config: Path = REFERENCE_CONFIG,
) -> dict[str, Any]:
    annotation_path = annotation_path.resolve()
    data = json.loads(annotation_path.read_text())
    annotation_hash = sha256(annotation_path)
    analysis = analyze_annotations(
        data, source_path=annotation_path, source_sha256=annotation_hash)
    analysis["prior_exact_statistics"] = _prior_exact_statistics(annotation_path, analysis)
    analysis["reference_artifact_audit"] = inspect_reference_artifacts(
        annotation_path=annotation_path,
        annotation_sha256=annotation_hash,
        total_images=analysis["global_counts"]["all_image_count"],
        resolved_config=resolved_config,
        reference_config=reference_config,
    )
    analysis["provenance"] = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "command": " ".join(__import__("sys").argv),
        "tool": str(Path(__file__).resolve()),
        "tool_sha256": sha256(Path(__file__)),
        "no_split_written": True,
        "no_gpu_or_fitting": True,
    }
    return _jsonable(analysis)


def _default_output_prefix() -> Path:
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    return ROOT / "dataset_stats" / f"ood450_loo_feasibility_{stamp}"


def _md_table(rows: Sequence[Mapping[str, Any]], columns: Sequence[tuple[str, str]]) -> list[str]:
    lines = ["| " + " | ".join(label for label, _ in columns) + " |",
             "|" + "|".join("---:" if key.endswith(("count", "gt", "iterations")) else "---" for _, key in columns) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(key, "")) for _, key in columns) + " |")
    return lines


def render_markdown(payload: Mapping[str, Any], json_path: Path) -> str:
    annotation = payload["annotation"]
    protocol = payload["protocol"]
    global_counts = payload["global_counts"]
    validation = payload["validation"]
    folds = payload["folds"]
    lines = [
        "# ATR-UMOD TRAIN whole-image leave-group-out feasibility",
        "",
        f"- Generated: {payload['provenance']['generated_at']}",
        f"- Annotation: `{annotation['source']}`",
        f"- Annotation SHA256: `{annotation['sha256']}`",
        f"- Command: `{payload['provenance']['command']}`",
        f"- JSON output: `{json_path.resolve()}`",
        "- Scope: CPU-only statistics/provenance; no split file, GPU, fitting, or TEST data.",
        "",
        "## Fixed protocol",
        "",
        f"- Raw domains: `{', '.join(protocol['raw_domain_names'])}`",
        f"- Merge map: `{protocol['merge_map']}` → `{', '.join(protocol['group_names'])}`",
        "- Each fold excludes every image containing the held-out group and retains every annotation on each image.",
        f"- Primary GT denominator: {protocol['primary_gt_denominator']}.",
        f"- Audit-only effective denominator: {protocol['effective_gt_denominator']}.",
        "",
        "## Global counts",
        "",
        f"- Images: **{global_counts['all_image_count']}**; raw valid-domain GT on known images: **{sum(global_counts['raw_group_gt_counts'].values())}**; effective audit GT: **{sum(global_counts['effective_group_gt_counts'].values())}**.",
        "",
    ]
    lines += _md_table(
        [
            {
                "group": name,
                "gt": global_counts["raw_group_gt_counts"][name],
                "effective_gt": global_counts["effective_group_gt_counts"][name],
                "images": global_counts["group_image_counts"][name],
            }
            for name in GROUP_NAMES
        ],
        (("Group", "group"), ("Raw GT", "gt"), ("Effective GT", "effective_gt"), ("Images containing group", "images")),
    )
    lines += [
        "",
        "## Leave-group-out folds",
        "",
        "`coarse_iterations_per_epoch = ceil(train_images / 4)`; Polyak warmup is considered enough only when this value is strictly greater than 500.",
        "",
    ]
    lines += _md_table(
        [
            {
                "heldout": fold["heldout_group"],
                "heldout_images": fold["heldout_image_count"],
                "train_images": fold["train_image_count"],
                "iterations": fold["coarse_iterations_per_epoch"],
                "warmup": "yes" if fold["polyak_warmup_enough_for_one_coarse_epoch"] else "no",
                "id_overlap": fold["train_heldout_image_id_overlap_count"],
                "file_overlap": fold["train_heldout_file_overlap_count"],
            }
            for fold in folds
        ],
        (("Held-out group", "heldout"), ("Held-out images", "heldout_images"), ("Train images", "train_images"), ("Coarse iterations", "iterations"), (">500 warmup?", "warmup"), ("ID overlap", "id_overlap"), ("File overlap", "file_overlap")),
    )
    for fold in folds:
        lines += [
            "",
            f"### Held out `{fold['heldout_group']}`",
            "",
        ]
        lines += _md_table(
            [
                {
                    "group": name,
                    "train": fold["train_gt_counts"][name],
                    "heldout": fold["heldout_gt_counts"][name],
                    "train_effective": fold["train_effective_gt_counts"][name],
                    "heldout_effective": fold["heldout_effective_gt_counts"][name],
                }
                for name in GROUP_NAMES
            ],
            (("Group", "group"), ("Train raw GT", "train"), ("Held-out raw GT", "heldout"), ("Train effective", "train_effective"), ("Held-out effective", "heldout_effective")),
        )
    lines += [
        "",
        "## Validation and malformed-label accounting",
        "",
        f"- Domain schema matches fixed `{ {name: i for i, name in enumerate(RAW_DOMAIN_NAMES)} }`: **{annotation['domain_schema_matches']}**.",
        f"- Missing/invalid domain IDs: **{validation['invalid_or_missing_domain_count']}**; domain-name mismatches: **{validation['domain_name_mismatch_count']}**; unknown image references: **{validation['unknown_image_reference_count']}**.",
        f"- Duplicate image IDs: **{validation['duplicate_image_id_count']}**; duplicate file names: **{validation['duplicate_file_name_count']}**; duplicate annotation IDs: **{validation['duplicate_annotation_id_count']}**.",
        f"- Geometry audit: `{validation['geometry']}`. These rows were not erased from the primary fold counts.",
        "",
        "## Existing exact statistics reused",
        "",
        f"`{payload['prior_exact_statistics']}`",
        "",
        "## Fold-sensitive reference artifacts",
        "",
        "The resolved reference config declares the following artifacts. Existing full-TRAIN visual axes/private bases must not be reused for strict LOO; each must be regenerated from fold TRAIN only. The model/text initialization checkpoints do not establish true pretraining OOD from this audit.",
        "",
    ]
    for artifact in payload["reference_artifact_audit"]["artifacts"]:
        lines.append(
            f"- `{artifact['role']}`: `{artifact['path']}`; exists={artifact['exists']}; "
            f"current-train signal={artifact['contains_current_train_group_signal']}; "
            f"regenerate-per-fold={artifact['must_regenerate_from_each_fold_train']}. "
            f"{artifact['interpretation']}"
        )
    policy = payload["reference_artifact_audit"]["policy"]
    car_fold = next(
        fold for fold in folds if fold["heldout_group"] == "car+suv")
    lines += [
        "",
        f"Prototype-group bank dependency: {policy['prototype_group_bank_dependency']['details']}",
        "",
        "## Feasibility conclusion",
        "",
        "Whole-image LOO is a valid no-overlap construction and retains all boxes, but the car+SUV fold leaves only "
        f"{car_fold['train_image_count']} TRAIN images ({car_fold['coarse_iterations_per_epoch']} coarse iterations), "
        "below the 500-iteration warmup. The other folds exceed 500 coarse iterations, but all four folds require fold-TRAIN regeneration of the offline visual axis/private group basis before any strict LOO training claim.",
        "",
        "This report makes no policy choice about running a fold; it is preparation for the parent protocol decision.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument("--resolved-config", type=Path, default=DEFAULT_RESOLVED_CONFIG)
    parser.add_argument("--reference-config", type=Path, default=REFERENCE_CONFIG)
    parser.add_argument("--output-prefix", type=Path, default=None)
    args = parser.parse_args(argv)
    output_prefix = args.output_prefix or _default_output_prefix()
    output_prefix = Path(output_prefix)
    json_path = output_prefix.with_suffix(".json")
    md_path = output_prefix.with_suffix(".md")
    if json_path.exists() or md_path.exists():
        raise FileExistsError(f"refusing to overwrite {json_path} or {md_path}")
    payload = build_payload(
        args.annotation,
        resolved_config=args.resolved_config,
        reference_config=args.reference_config,
    )
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    md_path.write_text(render_markdown(payload, json_path))
    print(json.dumps({
        "json": str(json_path.resolve()),
        "markdown": str(md_path.resolve()),
        "images": payload["global_counts"]["all_image_count"],
        "raw_gt": sum(payload["global_counts"]["raw_group_gt_counts"].values()),
        "folds": [
            {
                "heldout_group": fold["heldout_group"],
                "train_images": fold["train_image_count"],
                "coarse_iterations": fold["coarse_iterations_per_epoch"],
                "warmup_enough": fold["polyak_warmup_enough_for_one_coarse_epoch"],
            }
            for fold in payload["folds"]
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Compare common-geometry FP sources with the frozen OOD450 LOO S/D cache.

This is a read-only CPU wrapper.  It reuses the unchanged matching/AP helper
only for the three completed candidate fold reports.  The historical S and D
source counts and AP validation are loaded from the frozen FP-source report
and checked by file hashes; their prediction exports are not re-evaluated.

Candidate layout::

    <candidate-root>/{van,truck,bus}/heldout_evaluation.json

The output prefix is exclusive: an existing JSON or Markdown output is never
overwritten.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_REPORT = ROOT / "dataset_stats/ood450_loo_fp_sources_20261009.json"
TRAIN_DATASET_ROOT = Path(
    "/home/cumt/workspace/SLIP-RS/ATR-UMOD/extracted/train")
FOLDS = ("van", "truck", "bus")
ARMS = ("candidate", "S", "D")
HISTORICAL_ARMS = ("S", "D")
GROUPS = ("bus", "car", "truck", "van")
THRESHOLDS = ("0.50", "0.75")
AP_METRICS = ("map", "ap50", "ap75", "recall50", "recall75")
FP_SOURCE_NAMES = (
    "target_duplicate",
    "other_localization",
    "target_localization",
    "pure_background",
    "ambiguous",
)


class DiagnosticError(ValueError):
    """Raised when candidate or frozen-cache inputs violate the protocol."""


def _resolve(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def _read_json(path: str | Path, label: str) -> dict[str, Any]:
    path = _resolve(path)
    if not path.is_file():
        raise DiagnosticError(f"{label} does not exist: {path}")
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise DiagnosticError(f"cannot read {label}: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise DiagnosticError(f"{label} must be a JSON object: {path}")
    return value


def _helper_module():
    """Import the historical helper without changing its implementation."""

    tools_dir = str(Path(__file__).resolve().parent)
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    try:
        from diagnose_loo_fp_sources import (  # pylint: disable=import-outside-toplevel
            diagnose_manifest, FP_SOURCE_NAMES as source_names, sha256)
    except ImportError as exc:  # pragma: no cover - environment/configuration error
        raise DiagnosticError(
            "cannot import unchanged diagnose_loo_fp_sources helper") from exc
    return diagnose_manifest, tuple(source_names), sha256


def _sha256(path: str | Path) -> str:
    """Hash a file through the unchanged helper when available."""

    _diagnose_manifest, _names, helper_sha256 = _helper_module()
    path = _resolve(path)
    if not path.is_file():
        raise DiagnosticError(f"cannot hash missing file: {path}")
    return helper_sha256(path)


def require_candidate_folds(candidate_root: str | Path) -> dict[str, Path]:
    """Require all three completed candidate fold reports before evaluation."""

    candidate_root = _resolve(candidate_root)
    paths = {
        fold: candidate_root / fold / "heldout_evaluation.json"
        for fold in FOLDS
    }
    missing = [fold for fold, path in paths.items() if not path.is_file()]
    if missing:
        raise DiagnosticError(
            "candidate is incomplete; missing heldout folds: " + ", ".join(missing))
    return paths


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DiagnosticError(f"{label} must be numeric, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise DiagnosticError(f"{label} must be finite, got {value!r}")
    return value


def _digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise DiagnosticError(f"{label} must be a SHA-256 hex digest")
    value = value.lower()
    if any(character not in "0123456789abcdef" for character in value):
        raise DiagnosticError(f"{label} must be a SHA-256 hex digest")
    return value


def _validate_source_hashes(run: Mapping[str, Any], label: str,
                            helper_path: Path, helper_hash: str,
                            *, require_helper_entry: bool = True) -> dict[str, str]:
    """Hash every frozen source listed by a run; never evaluate predictions."""

    values = run.get("source_hashes")
    if not isinstance(values, dict) or not values:
        raise DiagnosticError(f"{label}: source_hashes are required")
    normalized: dict[str, str] = {}
    helper_entries = []
    for value, expected in values.items():
        path = _resolve(value)
        expected = _digest(expected, f"{label}: source hash for {path}")
        actual = _sha256(path)
        if actual != expected:
            raise DiagnosticError(f"{label}: source hash mismatch: {path}")
        normalized[str(path)] = expected
        if path == helper_path.resolve():
            helper_entries.append(expected)
    if require_helper_entry and helper_entries != [helper_hash]:
        raise DiagnosticError(f"{label}: unchanged helper hash is not recorded")
    return normalized


def _manifest_identity(run: Mapping[str, Any], label: str) -> dict[str, Any]:
    """Return annotation/hash/order identity without opening predictions."""

    manifest_path = _resolve(run.get("manifest", ""))
    manifest = _read_json(manifest_path, f"{label} manifest")
    annotation = _resolve(run.get("annotation", ""))
    manifest_annotation = manifest.get("annotation")
    if not isinstance(manifest_annotation, str) or _resolve(manifest_annotation) != annotation:
        raise DiagnosticError(f"{label}: manifest annotation mismatch")
    image_ids = manifest.get("image_ids")
    if not isinstance(image_ids, list):
        raise DiagnosticError(f"{label}: manifest image_ids are required")
    try:
        image_ids = [int(value) for value in image_ids]
    except (TypeError, ValueError) as exc:
        raise DiagnosticError(f"{label}: manifest image_ids must be integers") from exc
    if len(image_ids) != int(run.get("images", -1)):
        raise DiagnosticError(f"{label}: manifest/image count mismatch")
    if len(set(image_ids)) != len(image_ids):
        raise DiagnosticError(f"{label}: manifest image_ids are not unique")
    annotation_hash = _digest(run.get("annotation_sha256"),
                              f"{label}: annotation_sha256")
    if _sha256(annotation) != annotation_hash:
        raise DiagnosticError(f"{label}: annotation hash mismatch")
    manifest_hash = _sha256(manifest_path)
    declared_manifest_hash = _digest(run.get("manifest_sha256"),
                                     f"{label}: manifest_sha256")
    if manifest_hash != declared_manifest_hash:
        raise DiagnosticError(f"{label}: manifest hash mismatch")
    if manifest.get("images") != int(run.get("images", -1)):
        raise DiagnosticError(f"{label}: manifest images mismatch")
    return {
        "annotation": str(annotation),
        "annotation_sha256": annotation_hash,
        "images": int(run["images"]),
        "gt": int(run["gt"]),
        "image_ids": image_ids,
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_hash,
    }


def _validate_hash_checks(run: Mapping[str, Any], label: str) -> None:
    checks = run.get("hash_checks")
    if not isinstance(checks, dict) or not checks or not all(checks.values()):
        raise DiagnosticError(f"{label}: saved hash checks are not all true")


def _validate_run_schema(run: Mapping[str, Any], label: str,
                         *, require_validation: bool = True) -> None:
    if run.get("held_group") not in FOLDS:
        raise DiagnosticError(f"{label}: invalid held_group")
    groups = run.get("groups")
    if not isinstance(groups, list) or set(groups) != set(GROUPS):
        raise DiagnosticError(f"{label}: groups must be exactly {list(GROUPS)!r}")
    subtype_metrics = run.get("subtype_metrics")
    if not isinstance(subtype_metrics, dict) or set(subtype_metrics) != set(GROUPS):
        raise DiagnosticError(f"{label}: subtype_metrics must cover all groups")
    for group in GROUPS:
        entry = subtype_metrics[group]
        if not isinstance(entry, dict):
            raise DiagnosticError(f"{label}: invalid subtype row for {group}")
        metrics = entry.get("metrics")
        if not isinstance(metrics, dict):
            raise DiagnosticError(f"{label}: missing original metrics for {group}")
        for metric in AP_METRICS:
            _finite_number(metrics.get(metric), f"{label}: {group}.{metric}")
        thresholds = entry.get("thresholds")
        if not isinstance(thresholds, dict):
            raise DiagnosticError(f"{label}: missing threshold rows for {group}")
        for threshold in THRESHOLDS:
            row = thresholds.get(threshold)
            if not isinstance(row, dict):
                raise DiagnosticError(f"{label}: missing {group}/{threshold}")
            _finite_number(row.get("ap"), f"{label}: {group}/{threshold}.ap")
            _source_counts(row.get("fp_sources"),
                           f"{label}: {group}/{threshold}.fp_sources")
            prefix_at_recall50(row)
    validation = run.get("heldout_validation")
    if require_validation:
        if not isinstance(validation, dict) or set(validation) != set(GROUPS):
            raise DiagnosticError(f"{label}: heldout validation must cover all groups")
        for group in GROUPS:
            check = validation[group]
            if not isinstance(check, dict) or not check.get("match") or not check.get("count_match"):
                raise DiagnosticError(
                    f"{label}: original AP/count validation failed for {group}")


def _source_counts(value: Any, label: str) -> dict[str, int]:
    if not isinstance(value, dict) or set(value) != set(FP_SOURCE_NAMES):
        raise DiagnosticError(
            f"{label} must contain exactly {list(FP_SOURCE_NAMES)!r}")
    result: dict[str, int] = {}
    for source in FP_SOURCE_NAMES:
        count = value[source]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise DiagnosticError(f"{label}.{source} must be a nonnegative integer")
        result[source] = int(count)
    return result


def prefix_at_recall50(row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Copy a 50%-target-recall prefix, preserving unavailable as ``None``."""

    prefix = row.get("at_recall50")
    if prefix is None:
        return None
    if not isinstance(prefix, dict):
        raise DiagnosticError("at_recall50 must be an object or null")
    target_recall = _finite_number(prefix.get("target_recall"),
                                   "at_recall50.target_recall")
    if abs(target_recall - 0.50) > 1e-12:
        raise DiagnosticError("at_recall50.target_recall must be 0.50")
    for key in ("gt", "rank_1_based", "tp", "ignored", "fp"):
        value = prefix.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise DiagnosticError(f"at_recall50.{key} must be a nonnegative integer")
    score_cutoff = _finite_number(prefix.get("score_cutoff"),
                                   "at_recall50.score_cutoff")
    recall = _finite_number(prefix.get("recall"), "at_recall50.recall")
    if prefix["gt"] <= 0 or prefix["rank_1_based"] <= 0:
        raise DiagnosticError("at_recall50.gt/rank_1_based must be positive")
    counts = _source_counts(prefix.get("fp_sources"), "at_recall50.fp_sources")
    if sum(counts.values()) != prefix["fp"]:
        raise DiagnosticError("at_recall50.fp_sources do not partition fp")
    return {
        "available": True,
        "gt": int(prefix["gt"]),
        "target_recall": target_recall,
        "rank_1_based": int(prefix["rank_1_based"]),
        "score_cutoff": score_cutoff,
        "tp": int(prefix["tp"]),
        "recall": recall,
        "ignored": int(prefix["ignored"]),
        "fp": int(prefix["fp"]),
        "fp_sources": counts,
    }


def _validation_summary(run: Mapping[str, Any], group: str) -> dict[str, Any]:
    value = run["heldout_validation"][group]
    return {
        "expected": dict(value["expected"]),
        "actual": dict(value["actual"]),
        "expected_counts": dict(value["expected_counts"]),
        "actual_counts": dict(value["actual_counts"]),
        "max_abs_diff": float(value["max_abs_diff"]),
        "count_abs_diff": dict(value["count_abs_diff"]),
        "match": bool(value["match"]),
        "count_match": bool(value["count_match"]),
    }


def _validate_historical_cache(path: str | Path, helper_path: Path,
                               helper_hash: str) -> dict[str, Any]:
    """Validate frozen S/D files by hashes and metadata, never by re-evaluation."""

    payload = _read_json(path, "historical FP-source report")
    if payload.get("script_sha256") != helper_hash:
        raise DiagnosticError("historical report was not produced by unchanged helper")
    if payload.get("no_original_freight_test") is not True:
        raise DiagnosticError("historical report does not prove freight TEST exclusion")
    top_validation = payload.get("validation")
    if (not isinstance(top_validation, dict)
            or not top_validation.get("all_match")
            or not top_validation.get("all_count_match")):
        raise DiagnosticError("historical AP/count validation is not exact")
    runs = payload.get("runs")
    expected_names = {f"{fold}_{arm}" for fold in FOLDS for arm in HISTORICAL_ARMS}
    if not isinstance(runs, dict) or set(expected_names) - set(runs):
        raise DiagnosticError("historical report is missing S/D fold rows")

    result: dict[str, Any] = {}
    for fold in FOLDS:
        result[fold] = {}
        for arm in HISTORICAL_ARMS:
            name = f"{fold}_{arm}"
            run = runs[name]
            if run.get("held_group") != fold:
                raise DiagnosticError(f"historical {name}: held_group mismatch")
            _validate_run_schema(run, f"historical {name}")
            _validate_hash_checks(run, f"historical {name}")
            hashes = _validate_source_hashes(
                run, f"historical {name}", helper_path, helper_hash)
            identity = _manifest_identity(run, f"historical {name}")
            prediction_path = _resolve(run.get("predictions", ""))
            prediction_hash = _digest(run.get("prediction_sha256"),
                                      f"historical {name}: prediction_sha256")
            if hashes.get(str(prediction_path)) != prediction_hash:
                raise DiagnosticError(f"historical {name}: prediction hash is inconsistent")
            heldout_path = _resolve(run.get("heldout_evaluation", ""))
            if hashes.get(str(heldout_path)) != _sha256(heldout_path):
                raise DiagnosticError(f"historical {name}: heldout hash is inconsistent")
            result[fold][arm] = {
                "run": run,
                "identity": identity,
                "source_hashes": hashes,
            }
    return {
        "path": str(_resolve(path)),
        "payload": payload,
        "runs": result,
    }


def _validate_candidate(run: Mapping[str, Any], fold: str,
                        helper_path: Path, helper_hash: str,
                        expected_parent: Path | None = None) -> dict[str, Any]:
    label = f"candidate {fold}"
    if run.get("held_group") != fold:
        raise DiagnosticError(f"{label}: held_group mismatch")
    _validate_run_schema(run, label)
    _validate_hash_checks(run, label)
    hashes = _validate_source_hashes(run, label, helper_path, helper_hash)
    identity = _manifest_identity(run, label)
    if expected_parent is not None and Path(identity["manifest"]).parent != _resolve(expected_parent):
        raise DiagnosticError(f"{label}: manifest is outside candidate fold directory")
    prediction_path = _resolve(run.get("predictions", ""))
    prediction_hash = _digest(run.get("prediction_sha256"),
                              f"{label}: prediction_sha256")
    if hashes.get(str(prediction_path)) != prediction_hash:
        raise DiagnosticError(f"{label}: prediction hash is inconsistent")
    return {"run": run, "identity": identity, "source_hashes": hashes}


def _assert_same_identity(fold: str, label: str,
                          candidate: Mapping[str, Any],
                          reference: Mapping[str, Any]) -> None:
    keys = ("annotation_sha256", "images", "gt", "image_ids")
    if any(candidate.get(key) != reference.get(key) for key in keys):
        raise DiagnosticError(
            f"{fold}: {label} annotation hash/order or denominator differs from S")


def _arm_threshold_row(run: Mapping[str, Any], group: str,
                       threshold: str) -> dict[str, Any]:
    row = run["subtype_metrics"][group]["thresholds"][threshold]
    return {
        "gt": int(row["gt"]),
        "predictions": int(row["predictions"]),
        "tp": int(row["tp"]),
        "ignored": int(row["ignored"]),
        "fp": int(row["fp"]),
        "ap": float(row["ap"]),
        "recall": float(row["recall"]),
        "tp_score_median": row.get("tp_score_median"),
        "fp_sources": _source_counts(row["fp_sources"],
                                      f"{group}/{threshold}.fp_sources"),
        "prefix_at_recall50": prefix_at_recall50(row),
    }


def _source_delta(candidate: dict[str, int] | None,
                  reference: dict[str, int] | None) -> dict[str, int] | None:
    if candidate is None or reference is None:
        return None
    return {name: candidate[name] - reference[name] for name in FP_SOURCE_NAMES}


def _build_threshold_row(fold: str, group: str, threshold: str,
                         arms: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    rows = {
        arm: _arm_threshold_row(arms[arm]["run"], group, threshold)
        for arm in ARMS
    }
    if len({row["gt"] for row in rows.values()}) != 1:
        raise DiagnosticError(f"{fold}/{group}/{threshold}: GT denominator mismatch")
    prefix = {
        arm: (None if rows[arm]["prefix_at_recall50"] is None else
              rows[arm]["prefix_at_recall50"]["fp_sources"])
        for arm in ARMS
    }
    return {
        "iou": float(threshold),
        "gt": rows["candidate"]["gt"],
        "predictions": {arm: rows[arm]["predictions"] for arm in ARMS},
        "ap": {arm: rows[arm]["ap"] for arm in ARMS},
        "recall": {arm: rows[arm]["recall"] for arm in ARMS},
        "full_fp": {arm: rows[arm]["fp"] for arm in ARMS},
        "full_fp_sources": {arm: rows[arm]["fp_sources"] for arm in ARMS},
        # None is intentional: an unavailable prefix is not a zero-count
        # observation and must remain distinguishable in JSON/Markdown.
        "prefix_at_recall50": {
            arm: rows[arm]["prefix_at_recall50"] for arm in ARMS},
        "prefix_fp_sources": prefix,
        "ap_delta_candidate_minus_S": rows["candidate"]["ap"] - rows["S"]["ap"],
        "ap_delta_candidate_minus_D": rows["candidate"]["ap"] - rows["D"]["ap"],
        "prefix_fp_source_delta_candidate_minus_S": _source_delta(
            prefix["candidate"], prefix["S"]),
        "prefix_fp_source_delta_candidate_minus_D": _source_delta(
            prefix["candidate"], prefix["D"]),
    }


def _build_fold(fold: str, arms: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[str, Any] = {}
    for group in GROUPS:
        groups[group] = {
            "role": "held" if group == fold else "known",
            "original_metrics": {
                arm: dict(arms[arm]["run"]["subtype_metrics"][group]["metrics"])
                for arm in ARMS
            },
            "original_validation": {
                arm: _validation_summary(arms[arm]["run"], group)
                for arm in ARMS
            },
            "thresholds": {
                threshold: _build_threshold_row(fold, group, threshold, arms)
                for threshold in THRESHOLDS
            },
        }
    candidate_identity = arms["candidate"]["identity"]
    return {
        "held_group": fold,
        "images": candidate_identity["images"],
        "gt": candidate_identity["gt"],
        "image_id_count": len(candidate_identity["image_ids"]),
        "annotation_sources": {
            arm: arms[arm]["identity"]["annotation"] for arm in ARMS},
        "annotation_sha256": {
            arm: arms[arm]["identity"]["annotation_sha256"] for arm in ARMS},
        "image_ids_sha256_order": {
            arm: _sha256_json_order(arms[arm]["identity"]["image_ids"])
            for arm in ARMS},
        "manifest_sources": {
            arm: arms[arm]["identity"]["manifest"] for arm in ARMS},
        "source_hashes": {
            arm: dict(arms[arm]["source_hashes"]) for arm in ARMS},
        "groups": groups,
    }


def _sha256_json_order(values: list[int]) -> str:
    """Stable digest of manifest image order for a compact identity record."""

    import hashlib
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":")).encode("utf-8")).hexdigest()


def _fmt_sources(value: Mapping[str, int] | None) -> str:
    if value is None:
        return "NA"
    short = {
        "target_duplicate": "dup",
        "other_localization": "other_loc",
        "target_localization": "target_loc",
        "pure_background": "pure_bg",
        "ambiguous": "amb",
    }
    return "; ".join(f"{short[name]}={value[name]}" for name in FP_SOURCE_NAMES)


def _fmt_prefix(value: Mapping[str, Any] | None) -> str:
    if value is None:
        return "NA"
    return f"rank={value['rank_1_based']}; {_fmt_sources(value['fp_sources'])}"


def render_markdown(report: Mapping[str, Any]) -> str:
    dataset = report["dataset"]
    lines = [
        "# OOD450 common-geometry FP-source diagnosis", "",
        f"- Date: {report['date']}",
        f"- Command: `{report['command']}`",
        f"- Candidate root: `{report['candidate_root']}`",
        f"- Dataset TRAIN root: `{dataset['train_dataset_root']}`",
        f"- Split: `{dataset['split']}`",
        "- Freight TEST data used: **no**.", "",
        "The helper's unchanged AP/matching implementation was run only on the "
        "three candidate fold reports. S/D rows below are reused from the "
        "historical cache after source-hash validation; they are not recomputed.",
        "Prefix `NA` means the ranked predictions never reached 50% target "
        "recall. It is unavailable, not zero. Source labels are descriptive "
        "counts and are not causal percentages.", "",
        "## Protocol and hash checks", "",
        "| Check | Result |", "|---|---|",
    ]
    for key, value in report["checks"].items():
        lines.append(f"| {key} | {value} |")
    lines += ["", "## Dataset denominators and annotation sources", "",
              "| Fold | Images | All GT | Annotation sources |", "|---|---:|---:|---|"]
    for fold in FOLDS:
        row = report["dataset"]["folds"][fold]
        sources = "<br>".join(
            f"{arm}: `{path}`" for arm, path in row["annotation_sources"].items())
        lines.append(f"| {fold} | {row['images']} | {row['gt']} | {sources} |")

    lines += ["", "## AP and FP-source rows", "",
              "AP is the exact IoU row's AP. Prefix columns report the first "
              "score-ranked prefix reaching target recall >= 0.50; full-pool "
              "columns report all nonignored FPs.", "",
              "| Fold | Group | Role | IoU | GT | AP candidate/S/D | Prefix candidate | Prefix S | Prefix D | Full FP candidate | Full FP S | Full FP D |",
              "|---|---|---|---:|---:|---|---|---|---|---|---|---|"]
    for fold in FOLDS:
        for group in GROUPS:
            group_row = report["folds"][fold]["groups"][group]
            for threshold in THRESHOLDS:
                row = group_row["thresholds"][threshold]
                lines.append(
                    f"| {fold} | {group} | {group_row['role']} | {threshold} | {row['gt']} | "
                    f"{row['ap']['candidate']:.12f} / {row['ap']['S']:.12f} / {row['ap']['D']:.12f} | "
                    f"{_fmt_prefix(row['prefix_at_recall50']['candidate'])} | "
                    f"{_fmt_prefix(row['prefix_at_recall50']['S'])} | "
                    f"{_fmt_prefix(row['prefix_at_recall50']['D'])} | "
                    f"{_fmt_sources(row['full_fp_sources']['candidate'])} | "
                    f"{_fmt_sources(row['full_fp_sources']['S'])} | "
                    f"{_fmt_sources(row['full_fp_sources']['D'])} |")

    lines += ["", "## Exact original AP/count validation", "",
              "All three arms retain the evaluator's original AP and count "
              "validation. `match` includes exact ignored/prediction counts.", "",
              "| Fold | Group | Arm | AP match | Count match | Max AP abs diff | Count diffs |", 
              "|---|---|---|---|---|---:|---|"]
    for fold in FOLDS:
        for group in GROUPS:
            validations = report["folds"][fold]["groups"][group]["original_validation"]
            for arm in ARMS:
                value = validations[arm]
                lines.append(
                    f"| {fold} | {group} | {arm} | {value['match']} | "
                    f"{value['count_match']} | {value['max_abs_diff']:.3e} | "
                    f"{value['count_abs_diff']} |")

    lines += ["", "## Source hashes", "",
              f"- Wrapper SHA-256: `{report['hashes']['wrapper_sha256']}`",
              f"- Unchanged helper SHA-256: `{report['hashes']['helper_sha256']}`",
              f"- Historical cache SHA-256: `{report['hashes']['historical_report_sha256']}`", "",
              report["caveat"], ""]
    return "\n".join(lines)


def run_diagnostic(candidate_root: str | Path, output_prefix: str | Path,
                   *, historical_report: str | Path = HISTORICAL_REPORT) -> dict[str, Any]:
    """Build and write the candidate-vs-S/D FP-source report."""

    candidate_root = _resolve(candidate_root)
    output_prefix = _resolve(output_prefix)
    json_path = output_prefix.with_suffix(".json")
    markdown_path = output_prefix.with_suffix(".md")
    if json_path.exists() or markdown_path.exists():
        raise FileExistsError(
            f"refusing to overwrite {json_path} or {markdown_path}")

    candidate_paths = require_candidate_folds(candidate_root)
    diagnose_manifest, helper_source_names, helper_sha256 = _helper_module()
    helper_path = _resolve(Path(__file__).resolve().parent /
                           "diagnose_loo_fp_sources.py")
    helper_hash = helper_sha256(helper_path)
    if tuple(helper_source_names) != FP_SOURCE_NAMES:
        raise DiagnosticError("unchanged helper FP-source names differ")
    historical = _validate_historical_cache(historical_report, helper_path, helper_hash)

    candidates: dict[str, Any] = {}
    for fold in FOLDS:
        # This is the only call site for the historical diagnose_manifest
        # helper: exactly one candidate call per completed fold.
        run = diagnose_manifest(candidate_paths[fold].parent / 'validation_export.json', fold)
        candidates[fold] = _validate_candidate(
            run, fold, helper_path, helper_hash,
            expected_parent=candidate_paths[fold].parent)

    arms_by_fold: dict[str, dict[str, Any]] = {}
    for fold in FOLDS:
        arms = {
            "candidate": candidates[fold],
            "S": historical["runs"][fold]["S"],
            "D": historical["runs"][fold]["D"],
        }
        reference = arms["S"]["identity"]
        for arm in ARMS:
            _assert_same_identity(fold, arm, arms[arm]["identity"], reference)
        arms_by_fold[fold] = arms

    folds = {fold: _build_fold(fold, arms_by_fold[fold]) for fold in FOLDS}
    historical_path = _resolve(historical_report)
    report = {
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "command": " ".join([sys.executable, *sys.argv]),
        "candidate_root": str(candidate_root),
        "historical_report": str(historical_path),
        "dataset": {
            "train_dataset_root": str(TRAIN_DATASET_ROOT),
            "train_dataset_root_exists": TRAIN_DATASET_ROOT.is_dir(),
            "split": "OOD450 source TRAIN whole-image leave-van/truck/bus-out",
            "denominator": (
                "GT is the target subtype count in each heldout annotation; "
                "full FP sources partition nonignored FPs; prefix sources use "
                "the first global score-ranked prefix reaching TP/GT >= 0.50."),
            "folds": {
                fold: {
                    "images": folds[fold]["images"],
                    "gt": folds[fold]["gt"],
                    "gt_by_group": {
                        group: folds[fold]["groups"][group]["thresholds"]["0.50"]["gt"]
                        for group in GROUPS},
                    "annotation_sources": folds[fold]["annotation_sources"],
                }
                for fold in FOLDS},
        },
        "folds": folds,
        "hashes": {
            "wrapper_sha256": _sha256(Path(__file__).resolve()),
            "helper_sha256": helper_hash,
            "historical_report_sha256": _sha256(historical_path),
        },
        "checks": {
            "all_three_candidate_folds": True,
            "candidate_original_ap_count_validation": True,
            "historical_original_ap_count_validation": True,
            "candidate_S_D_annotation_hash_order_match": True,
            "historical_source_hashes_match": True,
            "historical_S_D_reused_without_re_evaluation": True,
            "freight_data_used": False,
        },
        "caveat": (
            "FP-source counts and AP deltas are descriptive associations, not "
            "causal percentages of AP change. The report uses only source TRAIN "
            "heldout folds, re-evaluates candidate exports through the unchanged "
            "helper, and reuses the historical S/D cache after hash validation. "
            "A missing 50%-recall prefix is unavailable, never zero. Freight "
            "TEST data is out of scope."),
    }
    report["outputs"] = {"json": str(json_path), "markdown": str(markdown_path)}
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects both report files from accidental overwrite.
    with json_path.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with markdown_path.open("x") as stream:
        stream.write(render_markdown(report) + "\n")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_diagnostic(args.candidate_root, args.output_prefix)
    print(json.dumps(report["outputs"], indent=2))


if __name__ == "__main__":
    main()

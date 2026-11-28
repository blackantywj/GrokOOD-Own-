#!/usr/bin/env python3
"""Compare a common-geometry LOO candidate with the matched S and D arms.

This is a read-only comparison of the source-only TRAIN held-group reports
written by :mod:`evaluate_ood450_loo`.  It deliberately does not open a
freight-car TEST annotation or a prediction export.  The evaluator reports
isolated metrics for each vehicle group; this tool reports the held group and
the unweighted macro over the other three (known) groups.

The candidate layout is::

    <candidate-root>/{van,truck,bus}/heldout_evaluation.json

The output is written to ``comparison.json`` and ``comparison.md`` below the
candidate root unless ``--output-prefix`` is supplied.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE_ROOT = ROOT / "work_dirs/ood450_loo_20261009"
FOLDS = ("van", "truck", "bus")
GROUPS = ("bus", "car", "truck", "van")
SOURCE_METRICS = ("map", "ap50", "ap75", "recall50", "recall75")
REPORT_METRICS = ("AP", "AP50", "AP75", "R50", "R75")
_SOURCE_TO_REPORT = dict(zip(SOURCE_METRICS, REPORT_METRICS))

class ComparisonError(ValueError):
    """Raised when a comparison input is incomplete or protocol-incompatible."""


def _resolve(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise ComparisonError(f"{label} does not exist: {path}")
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ComparisonError(f"cannot read {label}: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ComparisonError(f"{label} must be a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ComparisonError(f"{label} must be numeric, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ComparisonError(f"{label} must be finite, got {value!r}")
    return value


def _forbidden_freight_path(value: str) -> bool:
    """Recognize the freight TEST paths excluded by this protocol.

    The source-only evaluator's explanatory note contains the word
    ``freight-car``; therefore the exclusion intentionally applies to data
    paths, not free-text notes.
    """
    lower = value.replace("\\", "/").lower()
    return "freight" in lower


def _validate_manifest(payload: Mapping[str, Any], evaluation_path: Path,
                       fold: str, role: str, expected_parent: Path) -> dict[str, Any]:
    manifest_value = payload.get("manifest")
    if not isinstance(manifest_value, str) or not manifest_value:
        raise ComparisonError(f"{evaluation_path}: manifest path is required")
    manifest_path = _resolve(manifest_value)
    if manifest_path.parent != expected_parent.resolve():
        raise ComparisonError(
            f"{evaluation_path}: {role} manifest must be below {expected_parent.resolve()}, "
            f"got {manifest_path.parent}")
    manifest = _read_json(manifest_path, f"{role} manifest")
    annotation = _resolve(payload["annotation"])
    manifest_annotation = manifest.get("annotation")
    if not isinstance(manifest_annotation, str) or _resolve(manifest_annotation) != annotation:
        raise ComparisonError(f"{evaluation_path}: manifest/evaluation annotation mismatch")
    if manifest.get("images") != payload["images"]:
        raise ComparisonError(f"{evaluation_path}: manifest/evaluation image count mismatch")
    image_ids = manifest.get("image_ids")
    if not isinstance(image_ids, list) or len(image_ids) != payload["images"]:
        raise ComparisonError(f"{evaluation_path}: manifest image_ids do not match image count")
    try:
        image_ids = [int(value) for value in image_ids]
    except (TypeError, ValueError) as exc:
        raise ComparisonError(f"{evaluation_path}: manifest image_ids must be integers") from exc
    if len(set(image_ids)) != len(image_ids):
        raise ComparisonError(f"{evaluation_path}: manifest image_ids are not unique")
    return {
        "path": str(manifest_path),
        "annotation": str(annotation),
        "images": int(payload["images"]),
        "image_ids": image_ids,
        "prediction_sha256": manifest.get("sha256"),
        "config": manifest,
    }


def _validate_evaluation(path: Path, fold: str, role: str,
                         expected_parent: Path) -> dict[str, Any]:
    payload = _read_json(path, f"{role} heldout evaluation")
    if payload.get("held_group") != fold:
        raise ComparisonError(
            f"{path}: held_group={payload.get('held_group')!r}, expected {fold!r}")
    groups = payload.get("groups")
    if not isinstance(groups, list) or set(groups) != set(GROUPS):
        raise ComparisonError(f"{path}: groups must be exactly {list(GROUPS)!r}")
    if len(groups) != len(set(groups)):
        raise ComparisonError(f"{path}: groups contains duplicates")
    subtype_metrics = payload.get("subtype_metrics")
    if not isinstance(subtype_metrics, dict) or set(subtype_metrics) != set(GROUPS):
        raise ComparisonError(f"{path}: subtype_metrics must cover all vehicle groups")
    for group in GROUPS:
        metrics = subtype_metrics[group]
        if not isinstance(metrics, dict):
            raise ComparisonError(f"{path}: subtype_metrics[{group!r}] must be an object")
        for metric in SOURCE_METRICS:
            if metric not in metrics:
                raise ComparisonError(f"{path}: missing {group}.{metric}")
            _finite_number(metrics[metric], f"{path}: {group}.{metric}")

    annotation_value = payload.get("annotation")
    if not isinstance(annotation_value, str) or not annotation_value:
        raise ComparisonError(f"{path}: annotation path is required")
    if _forbidden_freight_path(annotation_value):
        raise ComparisonError(f"{path}: freight TEST annotation is outside this protocol")
    annotation = _resolve(annotation_value)
    if not annotation.is_file():
        raise ComparisonError(f"{path}: annotation does not exist: {annotation}")
    annotation_sha = payload.get("annotation_sha256")
    if not isinstance(annotation_sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", annotation_sha):
        raise ComparisonError(f"{path}: annotation_sha256 must be a SHA-256 hex digest")
    actual_annotation_sha = _sha256(annotation)
    if actual_annotation_sha != annotation_sha.lower():
        raise ComparisonError(f"{path}: annotation_sha256 mismatch")

    images = payload.get("images")
    gt = payload.get("gt")
    if isinstance(images, bool) or not isinstance(images, int) or images <= 0:
        raise ComparisonError(f"{path}: images must be a positive integer")
    if isinstance(gt, bool) or not isinstance(gt, int) or gt <= 0:
        raise ComparisonError(f"{path}: gt must be a positive integer")
    manifest = _validate_manifest(payload, path, fold, role, expected_parent)
    exact = payload.get("exact_vehicle")
    if isinstance(exact, dict):
        exact_manifest = exact.get("manifest")
        if exact_manifest is not None and _resolve(exact_manifest) != Path(manifest["path"]):
            raise ComparisonError(f"{path}: exact_vehicle manifest mismatch")

    return {
        "path": str(path.resolve()),
        "held_group": fold,
        "annotation": str(annotation),
        "annotation_sha256": annotation_sha.lower(),
        "images": images,
        "gt": gt,
        "groups": list(groups),
        "subtype_metrics": subtype_metrics,
        "manifest": manifest,
    }


def _metric_values(record: Mapping[str, Any], group: str) -> dict[str, float]:
    values = record["subtype_metrics"][group]
    return {_SOURCE_TO_REPORT[source]: float(values[source]) for source in SOURCE_METRICS}


def _macro(values: Iterable[Mapping[str, float]]) -> dict[str, float]:
    rows = list(values)
    if not rows:
        raise ComparisonError("cannot compute a macro over zero groups")
    return {metric: sum(row[metric] for row in rows) / len(rows)
            for metric in REPORT_METRICS}


def _delta(candidate: Mapping[str, float], reference: Mapping[str, float]) -> dict[str, float]:
    return {metric: candidate[metric] - reference[metric] for metric in REPORT_METRICS}


def _identity(record: Mapping[str, Any]) -> tuple[Any, ...]:
    return (record["annotation"], record["annotation_sha256"], record["images"],
            record["gt"], tuple(record["groups"]), tuple(record["manifest"]["image_ids"]))


def _load_all(candidate_root: Path, baseline_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    candidate_root = _resolve(candidate_root)
    baseline_root = _resolve(baseline_root)
    missing = [fold for fold in FOLDS
               if not (candidate_root / fold / "heldout_evaluation.json").is_file()]
    if missing:
        raise ComparisonError(
            "candidate is incomplete; missing heldout folds: " + ", ".join(missing))

    candidates: dict[str, Any] = {}
    baselines: dict[str, dict[str, Any]] = {}
    for fold in FOLDS:
        candidate_path = candidate_root / fold / "heldout_evaluation.json"
        candidates[fold] = _validate_evaluation(
            candidate_path, fold, "candidate", candidate_root / fold)
        for arm in ("S", "D"):
            baseline_path = baseline_root / f"{fold}_{arm}" / "heldout_evaluation.json"
            baselines.setdefault(arm, {})[fold] = _validate_evaluation(
                baseline_path, fold, arm, baseline_root / f"{fold}_{arm}")

    # The two baseline arms and the candidate must be evaluated on the exact
    # same fold annotation/image ordering.  This catches accidentally copied
    # manifests before any AP delta is computed.
    for fold in FOLDS:
        reference = baselines["S"][fold]
        for label, record in (("D", baselines["D"][fold]),
                              ("candidate", candidates[fold])):
            if _identity(record) != _identity(reference):
                raise ComparisonError(
                    f"{fold}: {label} manifest/dataset does not match S reference")
    return candidates, baselines


def _build_report(candidate_root: Path, baseline_root: Path,
                  candidates: Mapping[str, Any],
                  baselines: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    folds: dict[str, Any] = {}
    for fold in FOLDS:
        candidate = candidates[fold]
        source = baselines["S"][fold]
        dosl = baselines["D"][fold]
        known_groups = [group for group in GROUPS if group != fold]
        held = {
            "candidate": _metric_values(candidate, fold),
            "S": _metric_values(source, fold),
            "D": _metric_values(dosl, fold),
        }
        known = {
            "candidate": _macro(_metric_values(candidate, group) for group in known_groups),
            "S": _macro(_metric_values(source, group) for group in known_groups),
            "D": _macro(_metric_values(dosl, group) for group in known_groups),
        }
        known_by_group: dict[str, Any] = {}
        for group in known_groups:
            values = {
                "candidate": _metric_values(candidate, group),
                "S": _metric_values(source, group),
                "D": _metric_values(dosl, group),
            }
            values["delta_vs_S"] = _delta(values["candidate"], values["S"])
            values["delta_vs_D"] = _delta(values["candidate"], values["D"])
            known_by_group[group] = values
        for name, values in (("held", held), ("known", known)):
            values["delta_vs_S"] = _delta(values["candidate"], values["S"])
            values["delta_vs_D"] = _delta(values["candidate"], values["D"])
        folds[fold] = {
            "held_group": fold,
            "known_groups": known_groups,
            "held": held,
            "known": known,
            "known_by_group": known_by_group,
            # Short aliases make the two required comparison arms explicit at
            # the fold level while the scope tables retain the raw metrics.
            "vs_S": {"held": held["delta_vs_S"], "known": known["delta_vs_S"]},
            "vs_D": {"held": held["delta_vs_D"], "known": known["delta_vs_D"]},
            "manifests": {
                "candidate": candidate["manifest"]["path"],
                "S": source["manifest"]["path"],
                "D": dosl["manifest"]["path"],
            },
        }

    macro: dict[str, Any] = {}
    for scope in ("held", "known"):
        scope_values = {
            arm: _macro(folds[fold][scope][arm] for fold in FOLDS)
            for arm in ("candidate", "S", "D")
        }
        macro[scope] = scope_values
        macro[scope]["delta_vs_S"] = _delta(scope_values["candidate"], scope_values["S"])
        macro[scope]["delta_vs_D"] = _delta(scope_values["candidate"], scope_values["D"])
    macro["vs_S"] = {scope: macro[scope]["delta_vs_S"] for scope in ("held", "known")}
    macro["vs_D"] = {scope: macro[scope]["delta_vs_D"] for scope in ("held", "known")}

    failures: list[str] = []
    for fold in FOLDS:
        held_ap = folds[fold]["held"]["delta_vs_S"]["AP"]
        if held_ap < 0:
            failures.append(f"{fold} held AP delta_vs_S={held_ap:.12g} < 0")
        for group, row in folds[fold]["known_by_group"].items():
            known_ap = row["delta_vs_S"]["AP"]
            if known_ap < 0:
                failures.append(
                    f"{fold} known group {group} AP delta_vs_S={known_ap:.12g} < 0")
    held_macro_ap = macro["held"]["delta_vs_S"]["AP"]
    if held_macro_ap <= 0:
        failures.append(f"held macro AP delta_vs_S={held_macro_ap:.12g} is not > 0")

    return {
        "candidate_root": str(candidate_root),
        "baseline_root": str(baseline_root),
        "protocol": {
            "folds": list(FOLDS),
            "groups": list(GROUPS),
            "metrics": list(REPORT_METRICS),
            "known_definition": "unweighted macro over the three groups other than the held group",
            "dataset_scope": "OOD450 source TRAIN leave-one-group-out heldout evaluation",
            "freight_data_used": False,
            "config_validation": "delegated to the preregistered runner's parsed-config and hash checks",
        },
        "folds": folds,
        "macro": macro,
        "checks": {
            "all_three_candidate_folds": True,
            "matched_dataset_and_manifests": True,
            "config_expected": "runner-owned",
        },
        "signal_failures": failures,
        "positive_signal": not failures,
        # These are deliberately explicit so a source-only screen cannot be
        # read as a claim about the freight test or the broader objective.
        "freight_improvement_established": False,
        "final_goal_achieved": False,
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# OOD450 LOO common-geometry comparison", "",
        f"- Candidate root: `{report['candidate_root']}`",
        f"- Baseline root: `{report['baseline_root']}`",
        "- Scope: source TRAIN leave-one-group-out heldout evaluation only.",
        "- Freight data used: **no**.",
        "- Positive signal gate: held macro AP delta vs S > 0, every held AP and "
        "individual known-group AP delta vs S >= 0; other metrics are descriptive.", "",
        "## Protocol checks", "",
        "| Check | Result |", "|---|---|",
        f"| All three candidate folds | {report['checks']['all_three_candidate_folds']} |",
        f"| Matched dataset/manifests | {report['checks']['matched_dataset_and_manifests']} |",
        f"| Config validation | {report['checks']['config_expected']} |",
        "",
        "## Fold comparisons", "",
        "Each value is candidate / S / D; deltas are candidate minus the named arm.", "",
        "| Fold | Scope | AP | AP50 | AP75 | R50 | R75 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for fold in FOLDS:
        for scope in ("held", "known"):
            row = report["folds"][fold][scope]
            values = [
                f"{row['candidate'][metric]:.6f} / {row['S'][metric]:.6f} / {row['D'][metric]:.6f}"
                for metric in REPORT_METRICS
            ]
            lines.append(f"| {fold} | {scope} | " + " | ".join(values) + " |")
            for arm in ("S", "D"):
                deltas = [f"{row['delta_vs_' + arm][metric]:+.6f}"
                          for metric in REPORT_METRICS]
                lines.append(f"| {fold} | {scope} delta vs {arm} | "
                             + " | ".join(deltas) + " |")
        for group in report["folds"][fold]["known_groups"]:
            row = report["folds"][fold]["known_by_group"][group]
            values = [
                f"{row['candidate'][metric]:.6f} / {row['S'][metric]:.6f} / {row['D'][metric]:.6f}"
                for metric in REPORT_METRICS
            ]
            lines.append(f"| {fold} | known group {group} | "
                         + " | ".join(values) + " |")
            for arm in ("S", "D"):
                deltas = [f"{row['delta_vs_' + arm][metric]:+.6f}"
                          for metric in REPORT_METRICS]
                lines.append(f"| {fold} | known group {group} delta vs {arm} | "
                             + " | ".join(deltas) + " |")
    lines.extend(["", "## Macro comparison", "",
                  "| Scope | AP | AP50 | AP75 | R50 | R75 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for scope in ("held", "known"):
        row = report["macro"][scope]
        values = [f"{row['candidate'][metric]:.6f} / {row['S'][metric]:.6f} / {row['D'][metric]:.6f}"
                  for metric in REPORT_METRICS]
        lines.append(f"| {scope} candidate / S / D | " + " | ".join(values) + " |")
        for arm in ("S", "D"):
            deltas = [f"{row['delta_vs_' + arm][metric]:+.6f}"
                      for metric in REPORT_METRICS]
            lines.append(f"| {scope} delta vs {arm} | " + " | ".join(deltas) + " |")
    lines.extend(["", "## Conclusion", "",
                  f"- Positive signal: **{report['positive_signal']}**."])
    if report["signal_failures"]:
        lines.append("- Gate failures: " + "; ".join(report["signal_failures"]))
    lines.extend([
        "- Known-group deltas versus both S and D are disclosed above; D is not hidden by the S gate.",
        "- This report does not establish freight improvement or the final goal.", "",
    ])
    return "\n".join(lines)


def _write_report_files(report: Mapping[str, Any], output_prefix: str | Path) -> tuple[Path, Path]:
    prefix = _resolve(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    markdown_path = prefix.with_suffix(".md")
    if json_path.exists() or markdown_path.exists():
        raise FileExistsError(
            f"refusing to overwrite existing comparison outputs: {json_path}, {markdown_path}")
    with json_path.open("x") as stream:
        stream.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    with markdown_path.open("x") as stream:
        stream.write(render_markdown(report) + "\n")
    return json_path, markdown_path


def write_report(report: Mapping[str, Any], output_prefix: str | Path) -> tuple[Path, Path]:
    """Write a new JSON/Markdown comparison pair without overwriting either."""
    return _write_report_files(report, output_prefix)


def compare_candidate(candidate_root: str | Path,
                      baseline_root: str | Path = DEFAULT_BASELINE_ROOT,
                      *, output_prefix: str | Path | None = None,
                      write_report: bool = True) -> dict[str, Any]:
    candidate_root = _resolve(candidate_root)
    baseline_root = _resolve(baseline_root)
    candidates, baselines = _load_all(candidate_root, baseline_root)
    report = _build_report(candidate_root, baseline_root, candidates, baselines)
    if write_report:
        prefix = (candidate_root / "comparison" if output_prefix is None
                  else _resolve(output_prefix))
        json_path = prefix.with_suffix(".json").resolve()
        markdown_path = prefix.with_suffix(".md").resolve()
        report["outputs"] = {"json": str(json_path), "markdown": str(markdown_path)}
        _write_report_files(report, prefix)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True,
                        help="root containing van/, truck/, and bus/ evaluation reports")
    parser.add_argument("--output-prefix", type=Path,
                        help="output prefix; defaults to <candidate-root>/comparison")
    parser.add_argument("--baseline-root", type=Path, default=DEFAULT_BASELINE_ROOT,
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    report = compare_candidate(args.candidate_root, args.baseline_root,
                               output_prefix=args.output_prefix)
    print(json.dumps({
        "positive_signal": report["positive_signal"],
        "held_macro_delta_ap_vs_S": report["macro"]["held"]["delta_vs_S"]["AP"],
        "outputs": report.get("outputs", {}),
    }, indent=2))


if __name__ == "__main__":
    main()

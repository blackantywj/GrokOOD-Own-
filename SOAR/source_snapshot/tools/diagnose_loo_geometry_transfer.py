#!/usr/bin/env python3
"""Read-only source-TRAIN geometry-transfer diagnosis for the three LOO folds.

The candidate stage exports are the only stage pickles opened here.  Ranking
summaries for the existing S arm come from the frozen historical report, so
this tool does not replay the six historical stage exports.  It never opens
the original freight TEST annotation.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import pickle
import sys
from typing import Any, Iterable, Mapping

import numpy as np

import diagnose_loo_transfer_ranking as _ranking_helper
from diagnose_loo_transfer_ranking import image_ranking, summarize
from diagnose_prototype_predictions import group_name, sha256


ROOT = Path(__file__).resolve().parents[1]
BASELINE_ROOT = ROOT / "work_dirs/ood450_loo_20261009"
HISTORICAL_REPORT = ROOT / "dataset_stats/ood450_loo_transfer_ranking_20261009.json"
PAIRED_PLAN = ROOT / "sliprs_configs/ood450_loo_paired_plan_20261009.json"
DATA_MANIFEST = ROOT / "dataset_stats/ood450_loo_data_20261009_173500_sourceaudit/manifest.json"
FOLDS = ("van", "truck", "bus")
GROUPS = ("bus", "car", "truck", "van")
RANKING_METRICS = (
    "best_iou", "top_score_iou", "ranking_regret", "positive_background_concordance",
)
AP_METRICS = ("map", "ap50", "ap75", "recall50", "recall75")


class DiagnosticError(ValueError):
    """Raised when a candidate or its manifests violate the fixed protocol."""


def _resolve(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def _load_json(path: str | Path, label: str) -> dict[str, Any]:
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


def ensure_source_annotation(path: str | Path) -> Path:
    """Return a source annotation path, rejecting all freight data paths."""
    path = _resolve(path)
    if "freight" in str(path).lower():
        raise DiagnosticError(f"freight annotation is outside this diagnostic: {path}")
    if not path.is_file():
        raise DiagnosticError(f"annotation does not exist: {path}")
    return path


def require_candidate_folds(candidate_root: str | Path) -> dict[str, Path]:
    candidate_root = _resolve(candidate_root)
    paths = {fold: candidate_root / fold / "heldout_evaluation.json" for fold in FOLDS}
    missing = [fold for fold, path in paths.items() if not path.is_file()]
    if missing:
        raise DiagnosticError(
            "candidate is incomplete; missing heldout folds: " + ", ".join(missing))
    return paths


def validate_fold_metadata(candidate: Mapping[str, Any], source: Mapping[str, Any],
                           fold: str) -> None:
    """Require exact annotation identity and image order for one fold."""
    for key in ("annotation", "annotation_sha256", "images"):
        if candidate.get(key) != source.get(key):
            raise DiagnosticError(f"{fold}: {key} mismatch between candidate and S")
    if list(candidate.get("image_ids", [])) != list(source.get("image_ids", [])):
        raise DiagnosticError(f"{fold}: image order mismatch between candidate and S")


def _row_key(row: Mapping[str, Any]) -> int:
    try:
        return int(row["gt_id"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DiagnosticError(f"ranking record has invalid gt_id: {row!r}") from exc


def _row_map(rows: Iterable[Mapping[str, Any]], label: str) -> dict[int, Mapping[str, Any]]:
    result: dict[int, Mapping[str, Any]] = {}
    for row in rows:
        key = _row_key(row)
        if key in result:
            raise DiagnosticError(f"{label}: duplicate gt_id {key}")
        result[key] = row
    return result


def _population_stats(rows: list[Mapping[str, Any]], matched: int) -> dict[str, Any]:
    eligible = sum(bool(row.get("positive_candidates")) for row in rows)
    return {
        "population_gt": len(rows),
        "population_eligible_gt": eligible,
        "population_eligible_fraction": eligible / len(rows) if rows else None,
        "matched_eligible_gt": matched,
        "matched_fraction_of_population_gt": matched / len(rows) if rows else None,
        "matched_fraction_of_population_eligible_gt": matched / eligible if eligible else None,
    }


def _paired_concordance(candidate_map: Mapping[int, Mapping[str, Any]],
                        source_map: Mapping[int, Mapping[str, Any]],
                        matched_ids: Iterable[int]) -> dict[str, Any]:
    """Summarize concordance only where both matched rows expose the key."""
    matched_ids = list(matched_ids)
    paired = [
        gt_id for gt_id in matched_ids
        if candidate_map[gt_id].get("positive_background_concordance") is not None
        and source_map[gt_id].get("positive_background_concordance") is not None
    ]
    candidate_values = [
        float(candidate_map[gt_id]["positive_background_concordance"])
        for gt_id in paired
    ]
    source_values = [
        float(source_map[gt_id]["positive_background_concordance"])
        for gt_id in paired
    ]
    candidate_value = float(np.mean(candidate_values)) if candidate_values else None
    source_value = float(np.mean(source_values)) if source_values else None
    return {
        "gt": len(paired),
        "fraction_of_matched_eligible_gt": (
            len(paired) / len(matched_ids) if matched_ids else None),
        "candidate": candidate_value,
        "S": source_value,
        "delta_candidate_minus_S": (
            candidate_value - source_value
            if candidate_value is not None and source_value is not None else None),
    }


def _canonical_dataset_identity() -> dict[str, Any]:
    """Load the fixed paired-protocol TRAIN image root and its provenance."""
    plan = _load_json(PAIRED_PLAN, "paired protocol plan")
    manifest_value = plan.get("data_manifest")
    if not isinstance(manifest_value, str):
        raise DiagnosticError(f"{PAIRED_PLAN}: data_manifest is required")
    manifest_path = _resolve(manifest_value)
    if manifest_path != DATA_MANIFEST.resolve():
        raise DiagnosticError(
            f"paired plan data_manifest does not match canonical manifest: {manifest_path}")
    manifest = _load_json(manifest_path, "paired data manifest")
    try:
        image_root_value = (
            manifest["provenance_audit"]["train_test_identity_overlap"]
            ["test_image_directory"]["train_image_directory"])
    except (KeyError, TypeError) as exc:
        raise DiagnosticError(
            f"{manifest_path}: canonical train_image_directory is missing") from exc
    if not isinstance(image_root_value, str):
        raise DiagnosticError(
            f"{manifest_path}: canonical train_image_directory must be a string")
    image_root = _resolve(image_root_value)
    if not image_root.is_dir():
        raise DiagnosticError(
            f"{manifest_path}: canonical train_image_directory does not exist: {image_root}")
    return {
        "dataset_root": str(image_root),
        "train_dataset_root": str(image_root),
        "paired_plan": str(PAIRED_PLAN.resolve()),
        "paired_plan_sha256": sha256(PAIRED_PLAN),
        "data_manifest": str(manifest_path),
        "data_manifest_sha256": sha256(manifest_path),
        "canonical_train_image_directory": str(image_root),
    }


def _source_hashes() -> dict[str, str]:
    """Hash this diagnostic and the unchanged ranking helper it reuses."""
    diagnostic = Path(__file__).resolve()
    helper = Path(_ranking_helper.__file__).resolve()
    return {str(path): sha256(path) for path in (diagnostic, helper)}


def matched_subset_summary(candidate_rows: Iterable[Mapping[str, Any]],
                           source_rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Compare ranking means on the exact intersection of eligible GT IDs.

    ``summarize`` is intentionally the unchanged helper from the historical
    diagnostic.  The additional population fields make its denominator
    explicit instead of allowing an eligibility-population shift to look like
    a transfer effect.  Candidate and S must contain exactly the same GT IDs;
    positive-background concordance is paired only when both rows expose it.
    """
    candidate_rows = list(candidate_rows)
    source_rows = list(source_rows)
    candidate_map = _row_map(candidate_rows, "candidate")
    source_map = _row_map(source_rows, "S")
    candidate_ids = set(candidate_map)
    source_ids = set(source_map)
    if candidate_ids != source_ids:
        missing_from_candidate = sorted(source_ids - candidate_ids)
        missing_from_source = sorted(candidate_ids - source_ids)
        raise DiagnosticError(
            "candidate and S GT-ID sets differ: "
            f"missing_from_candidate={missing_from_candidate}, "
            f"missing_from_S={missing_from_source}")
    all_ids = sorted(candidate_ids)
    for gt_id in all_ids:
        candidate = candidate_map[gt_id]
        source = source_map[gt_id]
        if (candidate.get("image_id"), candidate.get("group")) != (
                source.get("image_id"), source.get("group")):
            raise DiagnosticError(f"gt_id {gt_id}: image/group metadata mismatch")
    matched_ids = [gt_id for gt_id in all_ids
                   if candidate_map[gt_id].get("positive_candidates")
                   and source_map[gt_id].get("positive_candidates")]
    candidate_subset = [candidate_map[gt_id] for gt_id in matched_ids]
    source_subset = [source_map[gt_id] for gt_id in matched_ids]
    candidate_summary = summarize(candidate_subset)
    source_summary = summarize(source_subset)
    paired_concordance = _paired_concordance(candidate_map, source_map, matched_ids)
    # Keep best/top/regret on the full matched eligible pool, but replace the
    # independently denominated concordance means with the explicitly paired
    # value.  The nested object below records its denominator.
    candidate_summary["positive_background_concordance"] = paired_concordance["candidate"]
    source_summary["positive_background_concordance"] = paired_concordance["S"]
    candidate_summary.update(_population_stats(candidate_rows, len(matched_ids)))
    source_summary.update(_population_stats(source_rows, len(matched_ids)))
    delta = {
        key: (candidate_summary[key] - source_summary[key]
              if candidate_summary.get(key) is not None and source_summary.get(key) is not None
              else None)
        for key in RANKING_METRICS
    }
    source_entry = {"summary": source_summary,
                    **_population_stats(source_rows, len(matched_ids))}
    return {
        "matched_gt_ids": matched_ids,
        "matched_eligible_gt": len(matched_ids),
        "paired_positive_background_concordance": paired_concordance,
        "candidate": {"summary": candidate_summary,
                       **_population_stats(candidate_rows, len(matched_ids))},
        "source": source_entry,
        "S": source_entry,
        "delta": delta,
    }


def _validate_eval(path: Path, fold: str) -> dict[str, Any]:
    payload = _load_json(path, f"{fold} heldout evaluation")
    if payload.get("held_group") != fold:
        raise DiagnosticError(f"{path}: held_group does not match {fold}")
    annotation = payload.get("annotation")
    if not isinstance(annotation, str):
        raise DiagnosticError(f"{path}: annotation path is required")
    annotation_path = ensure_source_annotation(annotation)
    annotation_hash = payload.get("annotation_sha256")
    if not isinstance(annotation_hash, str) or sha256(annotation_path) != annotation_hash:
        raise DiagnosticError(f"{path}: annotation hash mismatch")
    groups = payload.get("groups")
    if not isinstance(groups, list) or set(groups) != set(GROUPS):
        raise DiagnosticError(f"{path}: groups must be exactly {list(GROUPS)}")
    metrics = payload.get("subtype_metrics")
    if not isinstance(metrics, dict) or set(metrics) != set(GROUPS):
        raise DiagnosticError(f"{path}: subtype_metrics must cover all groups")
    for group in GROUPS:
        if not isinstance(metrics[group], dict) or any(key not in metrics[group] for key in AP_METRICS):
            raise DiagnosticError(f"{path}: incomplete metrics for {group}")
    coverage = payload.get("stage_coverage")
    if not isinstance(coverage, dict) or any(group not in coverage for group in GROUPS):
        raise DiagnosticError(f"{path}: stage_coverage must cover all groups")
    for group in GROUPS:
        for threshold in ("0.5", "0.75"):
            if threshold not in coverage[group] or not isinstance(coverage[group][threshold], dict):
                raise DiagnosticError(f"{path}: missing stage coverage {group}/{threshold}")
    images = payload.get("images")
    gt = payload.get("gt")
    if not isinstance(images, int) or images <= 0 or not isinstance(gt, int) or gt <= 0:
        raise DiagnosticError(f"{path}: images and gt must be positive integers")
    return {
        "path": str(path.resolve()),
        "payload": payload,
        "annotation": str(annotation_path),
        "annotation_sha256": annotation_hash,
        "images": images,
        "gt": gt,
    }


def _manifest_for_eval(record: Mapping[str, Any], fold: str,
                       *, hash_prediction: bool) -> dict[str, Any]:
    payload = record["payload"]
    manifest_value = payload.get("manifest")
    if not isinstance(manifest_value, str):
        raise DiagnosticError(f"{record['path']}: manifest path is required")
    path = _resolve(manifest_value)
    manifest = _load_json(path, f"{fold} validation manifest")
    annotation = _resolve(record["annotation"])
    if _resolve(manifest.get("annotation", "")) != annotation:
        raise DiagnosticError(f"{path}: annotation does not match heldout evaluation")
    image_ids = manifest.get("image_ids")
    if not isinstance(image_ids, list) or len(image_ids) != record["images"]:
        raise DiagnosticError(f"{path}: image_ids/images mismatch")
    image_ids = [int(value) for value in image_ids]
    if manifest.get("images") != record["images"]:
        raise DiagnosticError(f"{path}: images mismatch")
    if not manifest.get("original_evaluator_called", False):
        raise DiagnosticError(f"{path}: original evaluator was not completed")
    prediction_path = _resolve(manifest.get("predictions", ""))
    prediction_hash = manifest.get("sha256")
    if not prediction_path.is_file() or not isinstance(prediction_hash, str):
        raise DiagnosticError(f"{path}: prediction manifest is incomplete")
    if hash_prediction and sha256(prediction_path) != prediction_hash:
        raise DiagnosticError(f"{path}: prediction hash mismatch")
    exact = payload.get("exact_vehicle")
    if isinstance(exact, dict) and exact.get("prediction_sha256") not in (None, prediction_hash):
        raise DiagnosticError(f"{path}: exact_vehicle prediction hash mismatch")
    return {
        "path": str(path),
        "annotation": str(annotation),
        "annotation_sha256": record["annotation_sha256"],
        "images": record["images"],
        "image_ids": image_ids,
        "predictions": str(prediction_path),
        "prediction_sha256": prediction_hash,
        "manifest": manifest,
    }


def _stage_manifest(record: Mapping[str, Any], prediction: Mapping[str, Any], fold: str,
                    *, hash_stage: bool) -> dict[str, Any]:
    path = _resolve(Path(record["path"]).parent / "validation_stages_export.json")
    payload = _load_json(path, f"{fold} stage manifest")
    if _resolve(payload.get("annotation", "")) != _resolve(record["annotation"]):
        raise DiagnosticError(f"{path}: annotation mismatch")
    if _resolve(payload.get("prediction_manifest", "")) != _resolve(prediction["path"]):
        raise DiagnosticError(f"{path}: prediction manifest mismatch")
    if payload.get("images") != record["images"]:
        raise DiagnosticError(f"{path}: image count mismatch")
    if not payload.get("observer_only") or not payload.get("retained_boxes_exactly_match_original_predictions"):
        raise DiagnosticError(f"{path}: stage export is not an unchanged observer export")
    stages = _resolve(payload.get("stages", ""))
    stage_hash = payload.get("sha256")
    if not stages.is_file() or not isinstance(stage_hash, str):
        raise DiagnosticError(f"{path}: stage export is incomplete")
    if hash_stage and sha256(stages) != stage_hash:
        raise DiagnosticError(f"{path}: stage hash mismatch")
    return {
        "path": str(path),
        "stages": str(stages),
        "stage_sha256": stage_hash,
        "images": record["images"],
        "annotation": record["annotation"],
        "prediction_manifest": prediction["path"],
        "payload": payload,
    }


def _metadata(record: Mapping[str, Any], prediction: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "annotation": record["annotation"],
        "annotation_sha256": record["annotation_sha256"],
        "images": record["images"],
        "image_ids": list(prediction["image_ids"]),
    }


def _annotation_rows(path: str | Path) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    path = ensure_source_annotation(path)
    data = _load_json(path, "annotation")
    images = data.get("images", [])
    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in data.get("annotations", []):
        if annotation.get("ignore", 0) or annotation.get("iscrowd", 0):
            continue
        group = group_name(annotation)
        if group not in GROUPS:
            raise DiagnosticError(f"unsupported/freight source group {group!r} in {path}")
        row = dict(annotation, group=group)
        by_image[int(annotation["image_id"])].append(row)
    return by_image, {
        "path": str(path),
        "images": len(images),
        "image_ids": [int(image["id"]) for image in images],
        "gt": sum(len(rows) for rows in by_image.values()),
    }


def _candidate_records(record: Mapping[str, Any], prediction: Mapping[str, Any],
                       stages: Mapping[str, Any], fold: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_image, annotation_info = _annotation_rows(record["annotation"])
    if annotation_info["image_ids"] != prediction["image_ids"]:
        raise DiagnosticError(f"{fold}: annotation/manifest image order mismatch")
    with Path(stages["stages"]).open("rb") as stream:
        values = pickle.load(stream)
    if len(values) != len(prediction["image_ids"]):
        raise DiagnosticError(f"{fold}: stage/image count mismatch")
    rows: list[dict[str, Any]] = []
    for image_id, stage in zip(prediction["image_ids"], values):
        annotations = by_image[image_id]
        gt = np.asarray([a["bbox"] for a in annotations], dtype=float).reshape(-1, 4)
        if len(gt):
            gt[:, 2:] += gt[:, :2]
        boxes = np.asarray(stage["boxes"], dtype=float)
        scores = np.asarray(stage["scores"], dtype=float)
        measured = image_ranking(gt, boxes, scores[:, 0])
        if len(measured) != len(annotations):
            raise DiagnosticError(f"{fold}: ranking/GT count mismatch at image {image_id}")
        for annotation, row in zip(annotations, measured):
            row = dict(row, image_id=int(image_id), gt_id=int(annotation["id"]),
                       group=annotation["group"])
            rows.append(row)
    summaries = {group: summarize([row for row in rows if row["group"] == group])
                 for group in GROUPS}
    return rows, {"summaries": summaries, "annotation": annotation_info}


def _rank_comparison(candidate_rows: list[dict[str, Any]], source_rows: list[dict[str, Any]]) -> dict[str, Any]:
    candidate_summary = summarize(candidate_rows)
    source_summary = summarize(source_rows)
    return {
        "candidate": candidate_summary,
        "S": source_summary,
        "delta_candidate_minus_S": {
            key: (candidate_summary[key] - source_summary[key]
                  if candidate_summary.get(key) is not None and source_summary.get(key) is not None
                  else None)
            for key in RANKING_METRICS
        },
        "matched_subset": matched_subset_summary(candidate_rows, source_rows),
    }


def _load_historical(path: str | Path) -> dict[str, Any]:
    payload = _load_json(path, "historical transfer report")
    arms = payload.get("arms")
    if not isinstance(arms, dict):
        raise DiagnosticError("historical transfer report has no arms")
    for fold in FOLDS:
        key = f"{fold}_S"
        if key not in arms or not isinstance(arms[key].get("records"), list):
            raise DiagnosticError(f"historical report missing {key} records")
        ensure_source_annotation(arms[key]["annotation"])
    return payload


def _metric_rows(candidate: Mapping[str, Any], source: Mapping[str, Any], dosl: Mapping[str, Any],
                 fold: str) -> dict[str, Any]:
    groups: dict[str, Any] = {}
    for group in GROUPS:
        role = "held" if group == fold else "known"
        values = {
            arm: {metric: float(record["payload"]["subtype_metrics"][group][metric])
                  for metric in AP_METRICS}
            for arm, record in (("candidate", candidate), ("S", source), ("D", dosl))}
        groups[group] = {
            "role": role,
            "candidate": values["candidate"],
            "S": values["S"],
            "D": values["D"],
            "delta_candidate_minus_S": {
                metric: values["candidate"][metric] - values["S"][metric]
                for metric in AP_METRICS},
            "delta_candidate_minus_D": {
                metric: values["candidate"][metric] - values["D"][metric]
                for metric in AP_METRICS},
        }
    return groups


def _coverage_rows(candidate: Mapping[str, Any], source: Mapping[str, Any], dosl: Mapping[str, Any],
                   fold: str) -> dict[str, Any]:
    groups: dict[str, Any] = {}
    for group in GROUPS:
        groups[group] = {"role": "held" if group == fold else "known", "thresholds": {}}
        for threshold in ("0.5", "0.75"):
            values = {arm: dict(record["payload"]["stage_coverage"][group][threshold])
                      for arm, record in (("candidate", candidate), ("S", source), ("D", dosl))}
            keys = sorted(set(values["candidate"]) & set(values["S"]) & set(values["D"]))
            groups[group]["thresholds"][threshold] = {
                "candidate": values["candidate"], "S": values["S"], "D": values["D"],
                "delta_candidate_minus_S": {
                    key: values["candidate"][key] - values["S"][key] for key in keys},
                "delta_candidate_minus_D": {
                    key: values["candidate"][key] - values["D"][key] for key in keys},
            }
    return groups


def run_diagnostic(candidate_root: str | Path, output_prefix: str | Path,
                   *, baseline_root: str | Path = BASELINE_ROOT,
                   historical_report: str | Path = HISTORICAL_REPORT) -> dict[str, Any]:
    candidate_root = _resolve(candidate_root)
    baseline_root = _resolve(baseline_root)
    historical_path = _resolve(historical_report)
    candidate_paths = require_candidate_folds(candidate_root)
    historical = _load_historical(historical_path)
    arms: dict[str, dict[str, Any]] = {}
    for fold in FOLDS:
        arms[fold] = {}
        arms[fold]["candidate"] = _validate_eval(candidate_paths[fold], fold)
        for arm in ("S", "D"):
            arms[fold][arm] = _validate_eval(
                baseline_root / f"{fold}_{arm}" / "heldout_evaluation.json", fold)

        candidate_prediction = _manifest_for_eval(arms[fold]["candidate"], fold, hash_prediction=True)
        source_prediction = _manifest_for_eval(arms[fold]["S"], fold, hash_prediction=False)
        dosl_prediction = _manifest_for_eval(arms[fold]["D"], fold, hash_prediction=False)
        candidate_meta = _metadata(arms[fold]["candidate"], candidate_prediction)
        source_meta = _metadata(arms[fold]["S"], source_prediction)
        dosl_meta = _metadata(arms[fold]["D"], dosl_prediction)
        validate_fold_metadata(candidate_meta, source_meta, fold)
        validate_fold_metadata(dosl_meta, source_meta, fold)
        candidate_stage = _stage_manifest(
            arms[fold]["candidate"], candidate_prediction, fold, hash_stage=True)
        source_stage = _stage_manifest(
            arms[fold]["S"], source_prediction, fold, hash_stage=False)
        dosl_stage = _stage_manifest(
            arms[fold]["D"], dosl_prediction, fold, hash_stage=False)
        candidate_rows, candidate_rank = _candidate_records(
            arms[fold]["candidate"], candidate_prediction, candidate_stage, fold)
        if candidate_rank["annotation"]["gt"] != arms[fold]["candidate"]["gt"]:
            raise DiagnosticError(f"{fold}: annotation/evaluation GT count mismatch")
        if candidate_rank["annotation"]["images"] != arms[fold]["candidate"]["images"]:
            raise DiagnosticError(f"{fold}: annotation/evaluation image count mismatch")
        history_arm = historical["arms"][f"{fold}_S"]
        if (history_arm["annotation"] != arms[fold]["S"]["annotation"] or
                history_arm["annotation_sha256"] != arms[fold]["S"]["annotation_sha256"]):
            raise DiagnosticError(f"{fold}: historical S annotation hash mismatch")
        if history_arm.get("stage_sha256") != source_stage["stage_sha256"]:
            raise DiagnosticError(f"{fold}: historical S stage hash mismatch")
        source_rows = list(history_arm["records"])
        rank = {
            group: _rank_comparison(
                [row for row in candidate_rows if row["group"] == group],
                [row for row in source_rows if row["group"] == group])
            for group in GROUPS}
        arms[fold].update({
            "candidate_prediction": candidate_prediction,
            "S_prediction": source_prediction,
            "D_prediction": dosl_prediction,
            "candidate_stage": candidate_stage,
            "S_stage": source_stage,
            "D_stage": dosl_stage,
            "candidate_rank": candidate_rank,
            "historical_S_summaries": history_arm["summaries"],
            "rank": rank,
        })

    dataset_identity = _canonical_dataset_identity()
    folds: dict[str, Any] = {}
    for fold in FOLDS:
        candidate, source, dosl = (arms[fold][key] for key in ("candidate", "S", "D"))
        folds[fold] = {
            "held_group": fold,
            "annotation_sources": {arm: arms[fold][arm]["annotation"]
                                    for arm in ("candidate", "S", "D")},
            "annotation_sha256": candidate["annotation_sha256"],
            "images": candidate["images"],
            "gt": candidate["gt"],
            "image_id_count": len(arms[fold]["candidate_prediction"]["image_ids"]),
            "prediction_hashes": {
                "candidate": arms[fold]["candidate_prediction"]["prediction_sha256"],
                "S": arms[fold]["S_prediction"]["prediction_sha256"],
                "D": arms[fold]["D_prediction"]["prediction_sha256"],
            },
            "stage_hashes": {
                "candidate": arms[fold]["candidate_stage"]["stage_sha256"],
                "S": arms[fold]["S_stage"]["stage_sha256"],
                "D": arms[fold]["D_stage"]["stage_sha256"],
            },
            "ap": _metric_rows(candidate, source, dosl, fold),
            "stage_coverage": _coverage_rows(candidate, source, dosl, fold),
            "ranking": arms[fold]["rank"],
            "eligibility": {
                group: {
                    "candidate": arms[fold]["candidate_rank"]["summaries"][group],
                    "S": arms[fold]["historical_S_summaries"][group],
                    "matched": arms[fold]["rank"][group]["matched_subset"],
                }
                for group in GROUPS
            },
        }

    now = datetime.now().astimezone()
    report = {
        "date": now.isoformat(),
        "command": " ".join([sys.executable, *sys.argv]),
        "candidate_root": str(candidate_root),
        "baseline_root": str(baseline_root),
        "historical_report": str(historical_path),
        "historical_report_sha256": sha256(historical_path),
        "source_hashes": _source_hashes(),
        "dataset": {
            **dataset_identity,
            "split": "OOD450 source TRAIN whole-image leave-van/truck/bus-out",
            "freight_data_used": False,
            "annotation_sources": {
                fold: folds[fold]["annotation_sources"] for fold in FOLDS},
            "gt_image_counts": {
                fold: {key: folds[fold][key] for key in ("gt", "images", "image_id_count")}
                for fold in FOLDS},
        },
        "folds": folds,
        "checks": {
            "all_three_candidate_folds": True,
            "fold_annotation_hashes_and_order_match_S": True,
            "candidate_prediction_hashes_match_manifests": True,
            "candidate_stage_hashes_match_manifests": True,
            "historical_S_reused_without_stage_replay": True,
            "freight_data_used": False,
        },
        "caveat": (
            "Conditional ranking and matched-GT summaries describe exported stage boxes and scores; "
            "they are not AP, causal decompositions, counterfactual NMS, or percentages of AP change. "
            "Only the candidate's three stage exports are computed here; existing S summaries/records "
            "come from the unchanged historical report. No original freight TEST data is used."
        ),
    }
    output_prefix = _resolve(output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path, markdown_path = output_prefix.with_suffix(".json"), output_prefix.with_suffix(".md")
    if json_path.exists() or markdown_path.exists():
        raise FileExistsError(f"refusing to overwrite {json_path} or {markdown_path}")
    report["outputs"] = {"json": str(json_path), "markdown": str(markdown_path)}
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    markdown_path.write_text(render_markdown(report) + "\n")
    return report


def _fmt(value: Any) -> str:
    return "NA" if value is None else f"{float(value):.6f}"


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# OOD450 common-geometry transfer diagnosis", "",
        f"- Date: {report['date']}",
        f"- Command: `{report['command']}`",
        f"- Dataset TRAIN root: `{report['dataset']['train_dataset_root']}`",
        f"- Split: {report['dataset']['split']}",
        "- Freight TEST data used: **no**.", "",
        "## Protocol checks", "",
        "| Check | Result |", "|---|---|",
    ]
    for key, value in report["checks"].items():
        lines.append(f"| {key} | {value} |")
    lines += ["", "## Held/known AP metrics", "",
              "Values are candidate / S / D; deltas are candidate minus the named arm.", "",
              "| Fold | Group | Role | AP | AP50 | AP75 | R50 | R75 |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for fold in FOLDS:
        for group in GROUPS:
            row = report["folds"][fold]["ap"][group]
            values = [f"{row['candidate'][metric]:.6f} / {row['S'][metric]:.6f} / {row['D'][metric]:.6f}"
                      for metric in AP_METRICS]
            lines.append(f"| {fold} | {group} | {row['role']} | " + " | ".join(values) + " |")
            for arm in ("S", "D"):
                deltas = [f"{row['delta_candidate_minus_' + arm][metric]:+.6f}" for metric in AP_METRICS]
                lines.append(f"| {fold} | {group} delta vs {arm} | {row['role']} | "
                             + " | ".join(deltas) + " |")
    lines += ["", "## Stage coverage at IoU .50/.75", "",
              "All reported coverage fields are descriptive evaluator stage fields.", "",
              "| Fold | Group | IoU | Field | Candidate | S | D | Δ vs S | Δ vs D |",
              "|---|---|---:|---|---:|---:|---:|---:|---:|"]
    for fold in FOLDS:
        for group in GROUPS:
            for threshold in ("0.5", "0.75"):
                row = report["folds"][fold]["stage_coverage"][group]["thresholds"][threshold]
                for field in sorted(row["candidate"]):
                    lines.append(
                        f"| {fold} | {group} | {threshold} | {field} | "
                        f"{_fmt(row['candidate'].get(field))} | {_fmt(row['S'].get(field))} | "
                        f"{_fmt(row['D'].get(field))} | {_fmt(row['delta_candidate_minus_S'].get(field))} | "
                        f"{_fmt(row['delta_candidate_minus_D'].get(field))} |")
    lines += ["", "## Conditional geometry ranking", "",
              "Full candidate summaries use the unchanged `image_ranking`/`summarize` helpers. "
              "Matched summaries use the intersection of eligible GT IDs with historical S. "
              "Best IoU, top-score IoU, and regret use the full matched eligible pool. "
              "Matched positive-background concordance is paired only where the key exists "
              "in both arms; its paired GT count and denominator fraction are disclosed below.", "",
              "| Fold | Group | Population | GT | Eligible GT | Eligible fraction | Best IoU | Top-score IoU | Regret | Pos/bg concordance |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for fold in FOLDS:
        for group in GROUPS:
            rank = report["folds"][fold]["ranking"][group]
            for population, summary in (("candidate", rank["candidate"]), ("S", rank["S"])):
                lines.append(
                    f"| {fold} | {group} | {population} full | {summary['gt']} | "
                    f"{summary['eligible_gt']} | {_fmt(summary['eligible_fraction'])} | "
                    f"{_fmt(summary['best_iou'])} | {_fmt(summary['top_score_iou'])} | "
                    f"{_fmt(summary['ranking_regret'])} | {_fmt(summary['positive_background_concordance'])} |")
            matched = rank["matched_subset"]
            paired = matched["paired_positive_background_concordance"]
            for population in ("candidate", "source"):
                summary = matched[population]["summary"]
                lines.append(
                    f"| {fold} | {group} | {population} matched ({matched['matched_eligible_gt']}) | "
                    f"{summary['gt']} | {summary['matched_eligible_gt']} | "
                    f"{_fmt(summary['matched_fraction_of_population_gt'])} | "
                    f"{_fmt(summary['best_iou'])} | {_fmt(summary['top_score_iou'])} | "
                    f"{_fmt(summary['ranking_regret'])} | "
                    f"{_fmt(summary['positive_background_concordance'])} "
                    f"(paired {paired['gt']}/{matched['matched_eligible_gt']}, "
                    f"{_fmt(paired['fraction_of_matched_eligible_gt'])}) |")
            lines.append("")
            lines.append(
                f"- {fold}/{group} matched paired pos/bg: candidate "
                f"{_fmt(paired['candidate'])}; S {_fmt(paired['S'])}; "
                f"delta {_fmt(paired['delta_candidate_minus_S'])}; paired concordance GT "
                f"{paired['gt']}/{matched['matched_eligible_gt']} "
                f"(fraction {_fmt(paired['fraction_of_matched_eligible_gt'])}).")
    lines += ["", "## Source hashes", ""]
    for path, digest in report["source_hashes"].items():
        lines.append(f"- `{path}`: `{digest}`")
    lines += ["", report["caveat"], "", "## Annotation sources", ""]
    for fold in FOLDS:
        for arm, path in report["folds"][fold]["annotation_sources"].items():
            lines.append(f"- {fold}_{arm}: `{path}`")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, default=BASELINE_ROOT,
                        help=argparse.SUPPRESS)
    parser.add_argument("--historical-report", type=Path, default=HISTORICAL_REPORT,
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    report = run_diagnostic(args.candidate_root, args.output_prefix,
                            baseline_root=args.baseline_root,
                            historical_report=args.historical_report)
    print(json.dumps(report.get("outputs", {}), indent=2))


if __name__ == "__main__":
    main()

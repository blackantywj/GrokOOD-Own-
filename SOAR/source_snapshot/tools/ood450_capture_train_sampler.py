"""Read-only C2-A capture of the first reference TRAIN sampler batch.

This module deliberately has two small layers:

* :func:`count_train_sampler_edges` is a pure, CPU-testable adapter around the
  existing C2-A counter in ``ood450_diagnose_rank_competition``.  It keeps the
  raw final vehicle logit and the sigmoid score as separate ranking signals;
  they are not interchangeable when finite precision saturates a sigmoid.
* :func:`main` builds the audited reference detector/data loader, patches only
  ``SLIP_RS_RoIHead._bbox_forward_train`` for one call, and raises at the
  point after assignment, sampling, and the domain cap but before loss,
  backward, or an optimizer update.

No model/config source is edited and no checkpoint is written by this tool.
The command is intentionally not a training entry point: it consumes exactly
the first original TRAIN batch and then exits.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime
import functools
import hashlib
import json
import math
import os
import runpy
from pathlib import Path
import sys
import types
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
REFERENCE_CONFIG = ROOT / (
    "sliprs_configs/slip-rs_convnext-l_vehicle_freight_"
    "protoevenreadout_polyak_e1_20260927.py"
)
SEED = 3407
Q_THRESHOLDS = np.linspace(0.50, 0.95, 10, dtype=np.float64)
NMS_IOU_THRESHOLD = 0.50


# The rank counter is maintained by the companion C2-A audit.  Importing its
# helper avoids silently introducing a second definition of decoded IoU,
# strict-NMS overlap, or q.  The fallback path is only for an unusual caller
# that imports this file with a non-standard sys.path; it still fails loudly
# rather than inventing proxy assignment semantics.
_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)
from ood450_diagnose_rank_competition import (  # noqa: E402
    _box_iou_one_to_many,
    count_rank_competition,
)


class TrainSamplerCaptureComplete(RuntimeError):
    """Internal control-flow exception used to stop before loss/backward."""

    def __init__(self, capture: Mapping[str, Any]):
        super().__init__("first TRAIN sampler batch captured")
        self.capture = capture


class OptimizerStepCalled(RuntimeError):
    """Raised if the read-only diagnostic ever reaches ``optimizer.step``."""


def _as_array(value: Any, dtype: Any | None = None) -> np.ndarray:
    array = np.asarray(value, dtype=dtype)
    return array


def _check_xyxy(boxes: np.ndarray, name: str, *, strict: bool = False) -> None:
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"{name} must have shape (N, 4)")
    if not np.isfinite(boxes).all():
        raise ValueError(f"{name} must contain only finite coordinates")
    if (boxes[:, 2] < boxes[:, 0]).any() or (boxes[:, 3] < boxes[:, 1]).any():
        raise ValueError(f"{name} contains inverted xyxy boxes")
    if strict and ((boxes[:, 2] <= boxes[:, 0]).any() or
                   (boxes[:, 3] <= boxes[:, 1]).any()):
        raise ValueError(f"{name} contains zero-area GT boxes")


def validate_train_sampler_rows(rows: Mapping[str, Any]) -> int:
    """Validate the compact positive-row schema used by the C2-A counter.

    ``score`` is intentionally not a stored field in the capture.  The
    adapter below supplies either ``vehicle_logits`` or ``vehicle_scores`` to
    the shared counter.  Keeping both in the serialized rows makes accidental
    replacement of logits by probabilities visible in review.
    """

    required = (
        "image_id",
        "assigned_gt",
        "decoded_boxes",
        "assigned_gt_boxes",
        "vehicle_logits",
        "vehicle_scores",
        "pos_is_gt",
        "group",
    )
    missing = [key for key in required if key not in rows]
    if missing:
        raise ValueError(f"missing required capture fields: {missing}")

    arrays = {key: _as_array(rows[key]) for key in required}
    lengths = {key: len(value) for key, value in arrays.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"capture fields have different lengths: {lengths}")
    n = next(iter(lengths.values()), 0)

    image_id = _as_array(rows["image_id"], np.int64)
    assigned = _as_array(rows["assigned_gt"], np.int64)
    group = _as_array(rows["group"], np.int64)
    is_gt = _as_array(rows["pos_is_gt"], bool)
    if image_id.shape != (n,) or assigned.shape != (n,) or group.shape != (n,):
        raise ValueError("image_id, assigned_gt, and group must have shape (N,)")
    if is_gt.shape != (n,):
        raise ValueError("pos_is_gt must have shape (N,)")
    if (assigned < 0).any():
        raise ValueError("assigned_gt must be non-negative for positive RoIs")

    decoded = _as_array(rows["decoded_boxes"], np.float64)
    gt_boxes = _as_array(rows["assigned_gt_boxes"], np.float64)
    _check_xyxy(decoded, "decoded_boxes")
    _check_xyxy(gt_boxes, "assigned_gt_boxes", strict=True)
    if decoded.shape != (n, 4) or gt_boxes.shape != (n, 4):
        raise ValueError("decoded_boxes and assigned_gt_boxes must have shape (N, 4)")

    logits = _as_array(rows["vehicle_logits"], np.float64)
    scores = _as_array(rows["vehicle_scores"], np.float64)
    if logits.shape != (n,) or scores.shape != (n,):
        raise ValueError("vehicle_logits and vehicle_scores must have shape (N,)")
    if not np.isfinite(logits).all() or not np.isfinite(scores).all():
        raise ValueError("vehicle_logits and vehicle_scores must be finite")
    if ((scores < 0.0) | (scores > 1.0)).any():
        raise ValueError("vehicle_scores must be sigmoid probabilities in [0, 1]")

    if "original_pos_boxes" in rows:
        original = _as_array(rows["original_pos_boxes"], np.float64)
        _check_xyxy(original, "original_pos_boxes")
        if original.shape != (n, 4):
            raise ValueError("original_pos_boxes must have shape (N, 4)")
    if "proposal_positive" in rows:
        positive = _as_array(rows["proposal_positive"], bool)
        if positive.shape != (n,) or not positive.all():
            raise ValueError("capture rows must all be sampled positive RoIs")
    return n


def _counter_rows(rows: Mapping[str, Any], score: np.ndarray) -> dict[str, np.ndarray]:
    """Map capture names to the shared C2-A row-table names."""

    n = validate_train_sampler_rows(rows)
    result = {
        "image_id": _as_array(rows["image_id"], np.int64),
        "assigned_gt": _as_array(rows["assigned_gt"], np.int64),
        "decoded_boxes": _as_array(rows["decoded_boxes"], np.float64),
        "assigned_gt_boxes": _as_array(rows["assigned_gt_boxes"], np.float64),
        "score": _as_array(score, np.float64),
        "proposal_positive": np.ones(n, dtype=bool),
        "group": _as_array(rows["group"], np.int64),
    }
    if result["score"].shape != (n,) or not np.isfinite(result["score"]).all():
        raise ValueError("counter score must be a finite vector aligned to rows")
    return result


def _subset_rows(rows: Mapping[str, Any], mask: np.ndarray) -> dict[str, Any]:
    """Select aligned row fields for a same ``pos_is_gt`` partition."""

    mask = _as_array(mask, bool)
    n = validate_train_sampler_rows(rows)
    if mask.shape != (n,):
        raise ValueError("partition mask must be aligned to capture rows")
    subset: dict[str, Any] = {}
    for key, value in rows.items():
        array = _as_array(value)
        if array.ndim > 0 and len(array) == n:
            subset[key] = array[mask]
        else:
            subset[key] = value
    return subset


def _edge_records(rows: Mapping[str, Any], nms_iou_threshold: float,
                  q_thresholds: np.ndarray) -> list[dict[str, Any]]:
    """Return compact directed edge records for exact logit/probability audit.

    The shared counter remains the source of the aggregate convention.  This
    small record pass is only needed to expose whether sigmoid saturation
    changes a reversal/tie; it uses the shared IoU helper and the same strict
    inequalities.
    """

    image_id = _as_array(rows["image_id"], np.int64)
    assigned = _as_array(rows["assigned_gt"], np.int64)
    boxes = _as_array(rows["decoded_boxes"], np.float64)
    gt_boxes = _as_array(rows["assigned_gt_boxes"], np.float64)
    logits = _as_array(rows["vehicle_logits"], np.float64)
    scores = _as_array(rows["vehicle_scores"], np.float64)
    is_gt = _as_array(rows["pos_is_gt"], bool)

    assigned_iou = np.asarray([
        _box_iou_one_to_many(boxes[i], gt_boxes[i:i + 1])[0]
        for i in range(len(boxes))
    ], dtype=np.float64)
    q = (assigned_iou[:, None] >= q_thresholds[None, :]).mean(axis=1)
    by_key: dict[tuple[int, int], list[int]] = {}
    for index in range(len(boxes)):
        by_key.setdefault((int(image_id[index]), int(assigned[index])), []).append(index)

    records: list[dict[str, Any]] = []
    for (image, gt), indices in by_key.items():
        for left_offset, left in enumerate(indices):
            for right in indices[left_offset + 1:]:
                mutual_iou = float(_box_iou_one_to_many(
                    boxes[left], boxes[right:right + 1])[0])
                if not mutual_iou > nms_iou_threshold or q[left] == q[right]:
                    continue
                high, low = (left, right) if q[left] > q[right] else (right, left)
                records.append(dict(
                    image_id=image,
                    assigned_gt=gt,
                    low_row=int(low),
                    high_row=int(high),
                    decoded_mutual_iou=mutual_iou,
                    q_high=float(q[high]),
                    q_low=float(q[low]),
                    logit_high=float(logits[high]),
                    logit_low=float(logits[low]),
                    score_high=float(scores[high]),
                    score_low=float(scores[low]),
                    high_pos_is_gt=bool(is_gt[high]),
                    low_pos_is_gt=bool(is_gt[low]),
                    logit_reversed=bool(logits[high] < logits[low]),
                    score_reversed=bool(scores[high] < scores[low]),
                    logit_tie=bool(logits[high] == logits[low]),
                    score_tie=bool(scores[high] == scores[low]),
                ))
    return records


def _subtract_metrics(all_metrics: Mapping[str, Any], *parts: Mapping[str, Any]) -> dict[str, int]:
    keys = (
        "strictq_edges",
        "score_reversed_edges",
        "score_tie_edges",
        "q_tie_overlap_pairs",
    )
    return {
        key: int(all_metrics.get(key, 0) - sum(int(part.get(key, 0)) for part in parts))
        for key in keys
    }


def _edge_metric(result: Mapping[str, Any], *, logit: bool) -> dict[str, Any]:
    overall = result["overall"]
    prefix = "score" if logit else "score"
    # The companion helper calls its input vector ``score``.  At this layer
    # expose which vector was used, so a probability reversal cannot be read
    # as a logit reversal by a report consumer.
    return {
        "positive_roi_count": int(overall["positive_roi_count"]),
        "strictq_edges": int(overall["strictq_edges"]),
        "reversed_edges": int(overall["score_reversed_edges"]),
        "tie_edges": int(overall["score_tie_edges"]),
        "q_tie_overlap_pairs": int(overall["q_tie_overlap_pairs"]),
        "badwinner_gt_count": int(overall["badwinner_gt_count"]),
        "score_vector": "vehicle_logits" if logit else "vehicle_scores",
    }


def count_train_sampler_edges(
    rows: Mapping[str, Any],
    nms_iou_threshold: float = NMS_IOU_THRESHOLD,
    q_thresholds: Sequence[float] = Q_THRESHOLDS,
    max_edge_examples: int = 128,
) -> dict[str, Any]:
    """Count actual sampler-positive C2-A edges from captured rows.

    A row is paired only with another row from the same image and the same
    actual sampler-assigned GT.  The mutual decoded IoU test is strictly
    greater than the fixed original NMS threshold.  ``q`` is delegated to the
    shared counter and is the mean of the ten fixed IoU-threshold indicators.
    """

    n = validate_train_sampler_rows(rows)
    q_thresholds = np.asarray(q_thresholds, dtype=np.float64)
    if q_thresholds.ndim != 1 or len(q_thresholds) == 0 or not np.isfinite(q_thresholds).all():
        raise ValueError("q_thresholds must be a finite non-empty vector")
    if not np.isfinite(nms_iou_threshold) or not 0 <= nms_iou_threshold <= 1:
        raise ValueError("nms_iou_threshold must be in [0, 1]")
    if max_edge_examples < 0:
        raise ValueError("max_edge_examples must be non-negative")

    logits = _counter_rows(rows, _as_array(rows["vehicle_logits"], np.float64))
    scores = _counter_rows(rows, _as_array(rows["vehicle_scores"], np.float64))
    logit_result = count_rank_competition(logits, nms_iou_threshold, q_thresholds)
    score_result = count_rank_competition(scores, nms_iou_threshold, q_thresholds)

    is_gt = _as_array(rows["pos_is_gt"], bool)
    both_gt = is_gt
    both_non_gt = ~is_gt
    # The helper groups pairs by row membership.  Subtracting the two
    # same-membership runs from the all-row run leaves exactly cross-membership
    # pairs, including their q ties and score ties.
    logit_gt_rows = _subset_rows(rows, both_gt)
    logit_non_rows = _subset_rows(rows, both_non_gt)
    score_gt_rows = logit_gt_rows
    score_non_rows = logit_non_rows
    logit_gt = count_rank_competition(
        _counter_rows(logit_gt_rows, _as_array(logit_gt_rows["vehicle_logits"], np.float64)),
        nms_iou_threshold, q_thresholds
    ) if both_gt.any() else {"overall": {}}
    logit_non = count_rank_competition(
        _counter_rows(logit_non_rows, _as_array(logit_non_rows["vehicle_logits"], np.float64)),
        nms_iou_threshold, q_thresholds
    ) if both_non_gt.any() else {"overall": {}}
    score_gt = count_rank_competition(
        _counter_rows(score_gt_rows, _as_array(score_gt_rows["vehicle_scores"], np.float64)),
        nms_iou_threshold, q_thresholds
    ) if both_gt.any() else {"overall": {}}
    score_non = count_rank_competition(
        _counter_rows(score_non_rows, _as_array(score_non_rows["vehicle_scores"], np.float64)),
        nms_iou_threshold, q_thresholds
    ) if both_non_gt.any() else {"overall": {}}

    records = _edge_records(rows, float(nms_iou_threshold), q_thresholds)
    logit_examples = records[:max_edge_examples]
    logit_reverse = sum(int(record["logit_reversed"]) for record in records)
    score_reverse = sum(int(record["score_reversed"]) for record in records)
    logit_ties = sum(int(record["logit_tie"]) for record in records)
    score_ties = sum(int(record["score_tie"]) for record in records)
    if logit_reverse != logit_result["overall"]["score_reversed_edges"]:
        raise AssertionError("shared logit counter and edge records disagree")
    if score_reverse != score_result["overall"]["score_reversed_edges"]:
        raise AssertionError("shared score counter and edge records disagree")

    def partition(all_result: Mapping[str, Any], gt_result: Mapping[str, Any],
                  non_result: Mapping[str, Any]) -> dict[str, Any]:
        all_metrics = all_result["overall"]
        gt_metrics = gt_result.get("overall", {})
        non_metrics = non_result.get("overall", {})
        mixed = _subtract_metrics(all_metrics, gt_metrics, non_metrics)
        return {
            "both_gt_injected": {
                "positive_roi_count": int(gt_metrics.get("positive_roi_count", 0)),
                **{key: int(gt_metrics.get(key, 0)) for key in (
                    "strictq_edges", "score_reversed_edges", "score_tie_edges",
                    "q_tie_overlap_pairs")},
            },
            "both_non_gt_injected": {
                "positive_roi_count": int(non_metrics.get("positive_roi_count", 0)),
                **{key: int(non_metrics.get(key, 0)) for key in (
                    "strictq_edges", "score_reversed_edges", "score_tie_edges",
                    "q_tie_overlap_pairs")},
            },
            "mixed_gt_and_non_gt": mixed,
        }

    return {
        "nms_iou_threshold": float(nms_iou_threshold),
        "q_thresholds": [round(float(value), 2) for value in q_thresholds],
        "positive_roi_count": int(n),
        "logit": _edge_metric(logit_result, logit=True),
        "sigmoid_score": _edge_metric(score_result, logit=False),
        "logit_score_reversal_disagreements": int(
            sum(record["logit_reversed"] != record["score_reversed"]
                for record in records)),
        "logit_score_tie_disagreements": int(
            sum(record["logit_tie"] != record["score_tie"]
                for record in records)),
        "pos_is_gt_partitions_logit": partition(logit_result, logit_gt, logit_non),
        "pos_is_gt_partitions_sigmoid_score": partition(
            score_result, score_gt, score_non),
        "edge_examples": logit_examples,
        "edge_count_for_examples": int(len(records)),
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return _jsonable(value.detach().cpu().numpy())
    return value


def _row_schema(rows: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: {"shape": list(_as_array(value).shape), "dtype": str(_as_array(value).dtype)}
        for key, value in rows.items()
    }


def build_diagnostic_payload(
    rows: Mapping[str, Any],
    image_metadata: Sequence[Mapping[str, Any]],
    provenance: Mapping[str, Any],
    *,
    before_backward: bool = True,
    optimizer_step_called: bool = False,
    checkpoint_saved: bool = False,
    positive_tensor_file: str | None = None,
    rank_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the auditable JSON object without touching a model or disk."""

    n = validate_train_sampler_rows(rows)
    if checkpoint_saved:
        raise ValueError("the read-only diagnostic must never save a checkpoint")
    if not before_backward:
        raise ValueError("capture must occur before backward")
    summary = (dict(rank_summary) if rank_summary is not None else
               count_train_sampler_edges(rows))
    payload = {
        "schema_version": "ood450-c2a-train-sampler-v1",
        "status": "completed",
        "provenance": dict(_jsonable(provenance)),
        "seed": int(provenance.get("seed", SEED)),
        "deterministic": bool(provenance.get("deterministic", True)),
        "first_original_train_batch": True,
        "before_backward": bool(before_backward),
        "optimizer_step_called": bool(optimizer_step_called),
        "checkpoint_saved": bool(checkpoint_saved),
        "images": _jsonable(list(image_metadata)),
        "positive_roi_count": int(n),
        "row_schema": _row_schema(rows),
        "positive_tensor_file": positive_tensor_file,
        "rank_competition": _jsonable(summary),
        "caveats": [
            "Rows are actual sampler positives after the reference domain cap.",
            "q and strict decoded-mutual-IoU edge counts reuse the C2-A helper.",
            "vehicle_logits are the final classifier logits used for ranking; "
            "sigmoid scores are reported separately because finite-precision "
            "saturation can create ties.",
            "This is a first-batch necessary-condition diagnostic, not a loss "
            "implementation, training result, NMS/AP result, or authorization "
            "for a ranking experiment.",
        ],
    }
    return _jsonable(payload)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_capture_artifacts(
    output_prefix: Path,
    payload: Mapping[str, Any],
    rows: Mapping[str, Any],
    extra_tensors: Mapping[str, Any] | None = None,
    *,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Write JSON and compact positive tensors; never write model state."""

    output_prefix = Path(output_prefix)
    json_path = output_prefix.with_suffix(".json")
    tensor_path = output_prefix.with_name(output_prefix.name + "_positives.npz")
    if not overwrite and (json_path.exists() or tensor_path.exists()):
        raise FileExistsError(
            f"refusing to overwrite diagnostic artifacts: {json_path} / {tensor_path}")
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    arrays = {key: _as_array(value) for key, value in rows.items()}
    if extra_tensors:
        arrays.update({key: _as_array(value) for key, value in extra_tensors.items()})
    np.savez_compressed(tensor_path, **arrays)
    result = dict(_jsonable(payload))
    result["positive_tensor_file"] = str(tensor_path.resolve())
    result["positive_tensor_sha256"] = _sha256(tensor_path)
    result["json_file"] = str(json_path.resolve())
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return json_path, tensor_path


def _to_numpy(value: Any, dtype: Any | None = None) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _tensor_list(value: Any) -> list[Any]:
    """Unwrap a DataContainer/list enough for metadata-only capture helpers."""

    if hasattr(value, "data") and not isinstance(value, torch.Tensor):
        value = value.data
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, list):
        if len(value) == 1 and isinstance(value[0], list):
            return value[0]
        return value
    return [value]


def _json_meta(meta: Mapping[str, Any]) -> dict[str, Any]:
    keep = (
        "filename", "ori_filename", "img_shape", "ori_shape", "pad_shape",
        "scale_factor", "flip", "flip_direction", "img_norm_cfg", "img_id",
        "image_id",
    )
    return {key: _jsonable(meta[key]) for key in keep if key in meta}


def _roi_domain_labels(roi_head: Any, sampling_results: Sequence[Any],
                       gt_domains: Sequence[Any] | None) -> torch.Tensor:
    labels: list[torch.Tensor] = []
    for image_id, result in enumerate(sampling_results):
        domains = result.bboxes.new_full((result.bboxes.size(0),), -1,
                                         dtype=torch.long)
        if gt_domains is not None and image_id < len(gt_domains):
            gt_domain = torch.as_tensor(gt_domains[image_id], device=domains.device,
                                        dtype=torch.long).view(-1)
            assigned = torch.as_tensor(result.pos_assigned_gt_inds,
                                       device=domains.device, dtype=torch.long).view(-1)
            npos = min(int(result.pos_bboxes.size(0)), int(assigned.numel()))
            if npos > 0 and gt_domain.numel() > 0:
                domains[:npos] = gt_domain[assigned[:npos].clamp(
                    min=0, max=gt_domain.numel() - 1)]
        labels.append(domains)
    if not labels:
        return torch.empty((0,), dtype=torch.long)
    return torch.cat(labels, dim=0)


def _bbox_pred_per_image(bbox_pred: Any, counts: Sequence[int]) -> list[Any]:
    if bbox_pred is None:
        return [None for _ in counts]
    if isinstance(bbox_pred, torch.Tensor):
        return list(bbox_pred.split(tuple(int(count) for count in counts), dim=0))
    if isinstance(bbox_pred, (list, tuple)) and len(bbox_pred) == len(counts):
        return list(bbox_pred)
    raise TypeError("unsupported bbox prediction container for sampler capture")


def _resolve_vehicle_columns(text_embeddings: Any, pos_gt_labels: Any) -> np.ndarray:
    """Resolve positive logits through the actual per-image text table.

    The training head appends ``background`` to each image's unique text table;
    positive target labels index the preceding entries.  We therefore validate
    the table and use each positive's target column rather than assuming a
    hard-coded background or detector output width.
    """

    embeddings = _to_numpy(text_embeddings)
    if embeddings.ndim != 2 or embeddings.shape[0] < 2:
        raise ValueError("batch_unique_texts_list must contain foreground + background")
    labels = _to_numpy(pos_gt_labels, np.int64).reshape(-1)
    background = embeddings.shape[0] - 1
    if labels.size and ((labels < 0).any() or (labels >= background).any()):
        raise ValueError("positive target label points at an invalid/background text column")
    return labels


def capture_sampling_forward(
    roi_head: Any,
    x: Sequence[torch.Tensor],
    sampling_results: Sequence[Any],
    gt_bboxes: Sequence[torch.Tensor],
    gt_domains: Sequence[Any] | None,
    batch_unique_texts_list: Sequence[torch.Tensor],
    dosl_text_anchors: Any,
    img_metas: Sequence[Mapping[str, Any]],
    *,
    image_ids: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Capture exact positives and one original bbox-head forward.

    This function is called from ``_bbox_forward_train`` after the assigner,
    sampler, and project-specific domain cap have run.  It does not invoke the
    loss function.  Decoding uses the same bbox coder and ``img_shape`` clip
    that the original head uses in ``get_bboxes``.
    """

    from mmdet.core import bbox2roi

    if len(sampling_results) != len(img_metas):
        raise ValueError("sampling_results and img_metas must have equal length")
    if len(batch_unique_texts_list) < len(sampling_results):
        raise ValueError("batch_unique_texts_list is shorter than the batch")
    if image_ids is None:
        image_ids = list(range(len(sampling_results)))
    if len(image_ids) != len(sampling_results):
        raise ValueError("image_ids must align with sampling_results")

    rois = bbox2roi([result.bboxes for result in sampling_results])
    roi_domain_labels = _roi_domain_labels(roi_head, sampling_results, gt_domains)
    with torch.no_grad():
        bbox_results = roi_head._bbox_forward(
            x, rois, batch_unique_texts_list, dosl_text_anchors,
            roi_domain_labels=roi_domain_labels)

    scores_by_image: dict[int, torch.Tensor] = {}
    score_list = bbox_results["img_cls_score_list"]
    present_images = [int(item) for item in rois[:, 0].unique(sorted=True).tolist()]
    if len(score_list) != len(present_images):
        raise ValueError("bbox head score list does not align to ROI image ids")
    for present_id, score in zip(present_images, score_list):
        scores_by_image[present_id] = score
    counts = [int(result.bboxes.size(0)) for result in sampling_results]
    bbox_pred_by_image = _bbox_pred_per_image(bbox_results.get("bbox_pred"), counts)

    rows: dict[str, list[np.ndarray]] = {
        "image_id": [],
        "assigned_gt": [],
        "decoded_boxes": [],
        "assigned_gt_boxes": [],
        "vehicle_logits": [],
        "vehicle_scores": [],
        "pos_is_gt": [],
        "group": [],
        "original_pos_boxes": [],
        "proposal_positive": [],
        "pos_order": [],
        "pos_inds": [],
        "vehicle_class_index": [],
    }
    metadata: list[dict[str, Any]] = []
    for image_index, (result, gt, meta) in enumerate(
            zip(sampling_results, gt_bboxes, img_metas)):
        pos_bboxes = result.pos_bboxes
        assigned = torch.as_tensor(result.pos_assigned_gt_inds,
                                   device=pos_bboxes.device, dtype=torch.long).view(-1)
        pos_is_gt = torch.as_tensor(result.pos_is_gt, device=pos_bboxes.device,
                                    dtype=torch.bool).view(-1)
        pos_gt_bboxes = result.pos_gt_bboxes
        pos_gt_labels = torch.as_tensor(result.pos_gt_labels,
                                        device=pos_bboxes.device, dtype=torch.long).view(-1)
        pos_inds = torch.as_tensor(result.pos_inds, device=pos_bboxes.device,
                                   dtype=torch.long).view(-1)
        npos = int(pos_bboxes.size(0))
        aligned = (assigned.numel() == pos_is_gt.numel() ==
                   pos_gt_bboxes.size(0) == pos_gt_labels.numel() == pos_inds.numel() == npos)
        if not aligned:
            raise ValueError("sampling positive fields are not aligned")
        if npos and ((assigned < 0).any() or (assigned >= len(gt)).any()):
            raise ValueError("sampling positive assigned GT index is out of range")

        if npos:
            if image_index not in scores_by_image:
                raise ValueError("non-empty positive image has no bbox-head scores")
            image_scores = scores_by_image[image_index]
            vehicle_columns = _resolve_vehicle_columns(
                batch_unique_texts_list[image_index], pos_gt_labels)
            vehicle_columns_t = torch.as_tensor(vehicle_columns,
                                                device=image_scores.device,
                                                dtype=torch.long)
            # pos_inds index the original proposal pool, NOT res.bboxes.
            # SamplingResult.bboxes concatenates positives then negatives.
            positive_rows = torch.arange(npos, device=image_scores.device)
            all_pos_logits = image_scores[positive_rows, vehicle_columns_t]
            pos_rois = rois[sum(counts[:image_index]):sum(counts[:image_index + 1])]
            pos_rois = pos_rois[:npos]
            torch.testing.assert_close(pos_rois[:, 1:], pos_bboxes)
            torch.testing.assert_close(pos_gt_bboxes, gt[assigned])
            image_bbox_pred = bbox_pred_by_image[image_index]
            if image_bbox_pred is None:
                selected_pred = None
            elif image_bbox_pred.size(1) == 4:
                selected_pred = image_bbox_pred[:npos]
            else:
                # Match BBoxHead.get_bboxes for class-specific regression.
                class_count = image_bbox_pred.size(1) // 4
                selected_pred = image_bbox_pred.view(-1, class_count, 4)[
                    positive_rows, vehicle_columns_t]
            if selected_pred is None:
                decoded = pos_rois[:, 1:].clone()
                img_shape = meta.get("img_shape")
                if img_shape is not None:
                    decoded[:, [0, 2]].clamp_(min=0, max=img_shape[1])
                    decoded[:, [1, 3]].clamp_(min=0, max=img_shape[0])
            else:
                decoded = roi_head.bbox_head.bbox_coder.decode(
                    pos_rois[:, 1:], selected_pred, max_shape=meta.get("img_shape"))
            logits_np = _to_numpy(all_pos_logits, np.float64)
            scores_np = _to_numpy(torch.sigmoid(all_pos_logits), np.float64)
            assigned_np = _to_numpy(assigned, np.int64)
            gt_np = _to_numpy(pos_gt_bboxes, np.float64)
            if gt_domains is not None and image_index < len(gt_domains):
                domains_np = _to_numpy(gt_domains[image_index], np.int64).reshape(-1)
                mapping = np.asarray(roi_head.bbox_head.dosl_domain_group_map, dtype=np.int64)
                if mapping.tolist() != [0, 0, 1, 2, 3]:
                    raise ValueError('Reference car/SUV group map changed')
                raw_domains = domains_np[assigned_np]
                if (raw_domains < 0).any() or (raw_domains >= len(mapping)).any():
                    raise ValueError('Invalid actual GT domain')
                group_np = mapping[raw_domains]
            else:
                raise ValueError('Actual gt_domains required; labels are not domains')
            row_image = np.full(npos, int(image_ids[image_index]), dtype=np.int64)
            rows["image_id"].append(row_image)
            rows["assigned_gt"].append(assigned_np)
            rows["decoded_boxes"].append(_to_numpy(decoded, np.float64))
            rows["assigned_gt_boxes"].append(gt_np)
            rows["vehicle_logits"].append(logits_np)
            rows["vehicle_scores"].append(scores_np)
            rows["pos_is_gt"].append(_to_numpy(pos_is_gt, bool))
            rows["group"].append(group_np)
            rows["original_pos_boxes"].append(_to_numpy(pos_bboxes, np.float64))
            rows["proposal_positive"].append(np.ones(npos, dtype=bool))
            rows["pos_order"].append(np.arange(npos, dtype=np.int64))
            rows["pos_inds"].append(_to_numpy(pos_inds, np.int64))
            rows["vehicle_class_index"].append(vehicle_columns.astype(np.int64))

        metadata.append(dict(
            batch_index=int(image_index),
            image_id=int(image_ids[image_index]),
            sampling_positive_count=npos,
            gt_boxes=_to_numpy(gt, np.float64),
            img_meta=_json_meta(meta),
            text_class_count=int(batch_unique_texts_list[image_index].shape[0]),
            background_column=int(batch_unique_texts_list[image_index].shape[0] - 1),
        ))

    merged: dict[str, np.ndarray] = {}
    for key, values in rows.items():
        if values:
            merged[key] = np.concatenate(values, axis=0)
        else:
            shape = (0, 4) if key in (
                "decoded_boxes", "assigned_gt_boxes", "original_pos_boxes") else (0,)
            merged[key] = np.empty(shape, dtype=np.float64 if len(shape) == 2 else np.int64)
    # The count helper requires explicit fields and validates every row.
    validate_train_sampler_rows(merged)
    # Preserve the source attribute names alongside the compact counter names.
    # This makes it impossible for a downstream reader to mistake a rematched
    # ``assigned_gt`` for anything other than the actual SamplingResult field.
    merged.update({
        "pos_assigned_gt_inds": merged["assigned_gt"],
        "pos_bboxes": merged["original_pos_boxes"],
        "decoded_current_boxes": merged["decoded_boxes"],
        "final_vehicle_logits": merged["vehicle_logits"],
        "final_vehicle_scores": merged["vehicle_scores"],
    })
    return dict(rows=merged, images=metadata)


@contextmanager
def optimizer_step_guard(optimizer: Any) -> Iterator[dict[str, bool]]:
    """Temporarily replace an optimizer's step with a raising guard."""

    state = {"called": False}
    original = getattr(optimizer, "step", None)
    if original is None or not callable(original):
        raise TypeError("optimizer must expose a callable step method")
    had_instance_step = "step" in getattr(optimizer, "__dict__", {})

    @functools.wraps(original)
    def guarded(*args: Any, **kwargs: Any) -> Any:
        state["called"] = True
        raise OptimizerStepCalled("optimizer.step is forbidden during capture")

    optimizer.step = guarded
    try:
        yield state
    finally:
        if had_instance_step:
            optimizer.step = original
        else:
            try:
                del optimizer.step
            except AttributeError:
                optimizer.step = original


@contextmanager
def patched_roi_capture(roi_head: Any, *, image_ids: Sequence[int] | None = None,
                        capture_box: dict[str, Any] | None = None) -> Iterator[None]:
    """Patch one ROI training call and restore the class-bound method exactly."""

    original = roi_head.__dict__.get("_bbox_forward_train", None)
    had_instance_method = original is not None

    def wrapped(self: Any, x: Sequence[torch.Tensor], sampling_results: Sequence[Any],
                gt_bboxes: Sequence[torch.Tensor], gt_labels: Sequence[torch.Tensor],
                batch_unique_texts_list: Sequence[torch.Tensor], gt_domains: Any,
                gt_nuisance_domains: Any, dosl_text_anchors: Any,
                protection_teacher: Any, img_metas: Sequence[Mapping[str, Any]]):
        captured = capture_sampling_forward(
            self, x, sampling_results, gt_bboxes, gt_domains,
            batch_unique_texts_list, dosl_text_anchors, img_metas,
            image_ids=image_ids)
        if capture_box is not None:
            capture_box.update(captured)
        raise TrainSamplerCaptureComplete(captured)

    roi_head._bbox_forward_train = types.MethodType(wrapped, roi_head)
    try:
        yield
    finally:
        if had_instance_method:
            roi_head._bbox_forward_train = original
        else:
            del roi_head._bbox_forward_train


def _set_deterministic_seed(seed: int) -> None:
    random_seed = int(seed)
    import random
    random.seed(random_seed)
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def _import_custom_modules(cfg: Any) -> None:
    custom = cfg.get("custom_imports", None)
    if not custom:
        return
    from mmcv.utils import import_modules_from_strings
    import_modules_from_strings(**dict(custom))


def _image_ids_for_batch(batch: Mapping[str, Any], dataset: Any,
                         batch_size: int) -> list[int]:
    metas = _tensor_list(batch.get("img_metas", []))
    info_by_name = {}
    for info in getattr(dataset, "data_infos", []):
        name = info.get("filename", info.get("file_name", ""))
        info_by_name[os.path.basename(str(name))] = int(info.get("id", len(info_by_name)))
    result = []
    for index in range(batch_size):
        meta = metas[index] if index < len(metas) else {}
        if not isinstance(meta, Mapping):
            meta = {}
        value = meta.get("img_id", meta.get("image_id", None))
        if value is None:
            name = meta.get("ori_filename", meta.get("filename", ""))
            value = info_by_name.get(os.path.basename(str(name)), index)
        try:
            result.append(int(value))
        except (TypeError, ValueError):
            result.append(index)
    return result


def _default_output_prefix() -> Path:
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    return ROOT / "dataset_stats" / f"ood450_train_sampler_{stamp}"


def _run_capture(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Use the original entry point, initialization order and AMP hooks."""
    from mmcv import Config
    from mmcv.runner import HOOKS, Hook
    config_path = Path(args.config).resolve()
    cfg = Config.fromfile(str(config_path))
    output = Path(args.output_prefix).resolve()
    work = output.with_name(output.name + '_forward')
    work.mkdir(parents=True, exist_ok=False)
    cfg.work_dir = str(work)
    cfg.checkpoint_config = None
    observer = {}

    @HOOKS.register_module(force=True)
    class FirstTrainSamplerCaptureHook(Hook):
        def before_run(self, runner):
            head = runner.model.module.roi_head.bbox_head
            assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
            assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
            assert runner.model.module.roi_head.test_cfg.nms.iou_threshold == .5
            assert all(p.requires_grad for p in runner.model.module.backbone.parameters())
            assert not any(p.requires_grad for p in runner.model.module.text_encoder.parameters())
            observer['runner'] = runner
            observer['guard'] = optimizer_step_guard(runner.optimizer)
            observer['guard_state'] = observer['guard'].__enter__()
            observer['patch'] = patched_roi_capture(runner.model.module.roi_head)
            observer['patch'].__enter__()

    cfg.custom_hooks.append(dict(type='FirstTrainSamplerCaptureHook', priority='HIGHEST'))
    snapshot = work / 'capture_config.py'
    cfg.dump(str(snapshot))
    old_argv = sys.argv
    sys.argv = ['tools/train.py', str(snapshot), '--seed', str(SEED),
                '--deterministic', '--gpu-id', '0', '--no-validate']
    capture = None
    try:
        runpy.run_path(str(ROOT / 'tools/train.py'), run_name='__main__')
    except TrainSamplerCaptureComplete as exc:
        capture = exc.capture
    finally:
        sys.argv = old_argv
        if 'patch' in observer:
            observer['patch'].__exit__(None, None, None)
            observer['guard'].__exit__(None, None, None)
    if capture is None:
        raise RuntimeError("the first TRAIN batch returned without sampler capture")
    if observer['guard_state']['called']:
        raise AssertionError("optimizer guard reported a forbidden step")
    runner = observer['runner']
    assert runner.iter == 0
    assert all(p.grad is None for p in runner.model.parameters())
    assert len(runner.optimizer.state) == 0
    rows = capture["rows"]
    checkpoint_path = Path(cfg.load_from).resolve()
    provenance = {
        "date": datetime.now().astimezone().isoformat(),
        "command": ' '.join(old_argv),
        "tool": str(Path(__file__).resolve()),
        "tool_sha256": _sha256(Path(__file__)),
        "config": str(config_path),
        "config_sha256": _sha256(config_path),
        "resolved_config": str(snapshot),
        "resolved_config_sha256": _sha256(snapshot),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "seed": SEED,
        "deterministic": True,
        "device": 'cuda:0',
        "annotation": runner.data_loader.dataset.ann_file,
        "annotation_sha256": _sha256(Path(runner.data_loader.dataset.ann_file)),
        "dataset_root": str(runner.data_loader.dataset.img_prefix),
        "batch_size": runner.data_loader.batch_size,
        "iteration": runner.iter,
        "all_parameter_grads_none": True,
        "optimizer_state_empty": True,
        "fp16_enabled": bool(runner.model.module.fp16_enabled),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(),
        "environment": {key: os.environ.get(key) for key in (
            'CUBLAS_WORKSPACE_CONFIG', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
            'OPENBLAS_NUM_THREADS', 'PYTHONPATH')},
    }
    payload = build_diagnostic_payload(
        rows, capture["images"], provenance,
        before_backward=True, optimizer_step_called=False,
        checkpoint_saved=False)
    extra = {
        "gt_boxes": (np.concatenate([
            _as_array(item["gt_boxes"], np.float32)
            for item in capture["images"] if len(_as_array(item["gt_boxes"]))
        ], axis=0) if any(len(_as_array(item["gt_boxes"])) for item in capture["images"])
                     else np.empty((0, 4), dtype=np.float32)),
        "gt_image_id": np.concatenate([
            np.full(len(_as_array(item["gt_boxes"])), int(item["image_id"]), dtype=np.int64)
            for item in capture["images"]
        ], axis=0) if capture["images"] else np.empty((0,), dtype=np.int64),
    }
    return payload, dict(rows=rows, extra=extra)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REFERENCE_CONFIG)
    parser.add_argument("--output-prefix", type=Path, default=None)
    args = parser.parse_args(argv)
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('Launch with CUBLAS_WORKSPACE_CONFIG=:4096:8, as reference driver does')
    output_prefix = (Path(args.output_prefix) if args.output_prefix is not None
                     else _default_output_prefix())
    args.output_prefix = output_prefix
    payload, captured = _run_capture(args)
    json_path, tensor_path = write_capture_artifacts(
        output_prefix, payload, captured["rows"], captured["extra"],
        overwrite=False)
    print(json.dumps({"status": payload["status"], "json": str(json_path),
                      "positive_tensors": str(tensor_path),
                      "positive_roi_count": payload["positive_roi_count"]},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Read-only C2-A same-GT competition audit.

The C2-A proposal is defined on sampler-selected positive RoIs, with an
assigned GT, decoded boxes, final vehicle scores, and the original NMS
threshold. This tool audits the existing TRAIN caches before attempting any
count. It never infers sampler assignment or proposal positivity from
geometric overlap.

When a cache contains the complete semantic fields, count_rank_competition is
a pure NumPy counter. The current full-proposal cache intentionally fails that
schema audit, so the command writes an unavailable report rather than
fabricating a training-sampler distribution.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from itertools import combinations

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FULL_CACHE = ROOT / (
    "work_dirs/sliprs_l_vehicle_freight_consensusprobe_polyak_e1_20261009/"
    "polyak_final_consensus.npz"
)
DEFAULT_ERROR_CACHE = ROOT / (
    "work_dirs/sliprs_l_vehicle_freight_consensusprobe_polyak_e1_20261009/"
    "polyak_final_detector_errors.npz"
)
DEFAULT_GEOMETRY_CACHE = ROOT / (
    "work_dirs/sliprs_l_vehicle_freight_protoevenreadout_geometryprobe_polyak_e1_20260927/"
    "polyak_final_roi_geometry.npz"
)
DEFAULT_SCREEN = ROOT / (
    "work_dirs/sliprs_l_vehicle_freight_consensusprobe_polyak_e1_20261009/"
    "consensus_train_screen.json"
)
DEFAULT_CONSENSUS_REPORT = ROOT / "dataset_stats/atr_umod_proposal_consensus_20261009_130729.json"
DEFAULT_GEOMETRY_REPORT = ROOT / "dataset_stats/atr_umod_roi_geometry_20260927_190113.json"
DEFAULT_CONFIG = ROOT / (
    "sliprs_configs/slip-rs_convnext-l_vehicle_freight_protoevenreadout_polyak_e1_20260927.py"
)
DEFAULT_SELECTION_REPORT = ROOT / "dataset_stats/atr_umod_private_background_20260927_133631.json"

Q_THRESHOLDS = np.linspace(0.50, 0.95, 10, dtype=np.float64)


def _threshold_list(values: np.ndarray) -> list[float]:
    return [round(float(value), 2) for value in np.asarray(values).reshape(-1)]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _box_iou_one_to_many(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Return IoU of one xyxy box against an Nx4 array."""
    box = np.asarray(box, dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64)
    left = np.maximum(box[0], boxes[:, 0])
    top = np.maximum(box[1], boxes[:, 1])
    right = np.minimum(box[2], boxes[:, 2])
    bottom = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(right - left, 0.0) * np.maximum(bottom - top, 0.0)
    area_a = np.maximum(box[2] - box[0], 0.0) * np.maximum(box[3] - box[1], 0.0)
    area_b = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0) * np.maximum(
        boxes[:, 3] - boxes[:, 1], 0.0
    )
    union = area_a + area_b - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def _validate_rows(rows: dict[str, np.ndarray]) -> int:
    required = (
        "image_id",
        "assigned_gt",
        "decoded_boxes",
        "assigned_gt_boxes",
        "score",
        "proposal_positive",
        "group",
    )
    missing = [key for key in required if key not in rows]
    if missing:
        raise ValueError(f"missing required row fields: {missing}")
    lengths = {key: len(np.asarray(rows[key])) for key in required}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"row fields have different lengths: {lengths}")
    n = next(iter(lengths.values()))
    boxes = np.asarray(rows["decoded_boxes"], dtype=np.float64)
    gt_boxes = np.asarray(rows["assigned_gt_boxes"], dtype=np.float64)
    if boxes.shape != (n, 4) or gt_boxes.shape != (n, 4):
        raise ValueError("decoded_boxes and assigned_gt_boxes must have shape (N, 4)")
    score = np.asarray(rows["score"], dtype=np.float64)
    if score.shape != (n,) or not np.isfinite(score).all():
        raise ValueError("score must be finite with shape (N,)")
    if not np.isfinite(boxes).all() or not np.isfinite(gt_boxes).all():
        raise ValueError("boxes must be finite")
    assigned = np.asarray(rows["assigned_gt"], dtype=np.int64)
    positive = np.asarray(rows["proposal_positive"], dtype=bool)
    if assigned.shape != (n,) or positive.shape != (n,):
        raise ValueError("assigned_gt and proposal_positive must have shape (N,)")
    if (assigned[positive] < 0).any():
        raise ValueError("proposal-positive rows must have a non-negative assigned_gt")
    return n


def _metric(group, image_ids, assigned, positive_count, edge_count, reverse_count,
            tie_count, q_tie_count, badwinner_gt_keys):
    gt_keys = {(int(image_ids[i]), int(assigned[i])) for i in range(len(image_ids))}
    image_count = len({int(value) for value in image_ids})
    metric = dict(
        group=group,
        gt_count=len(gt_keys),
        image_count=image_count,
        positive_roi_count=int(positive_count),
        strictq_edges=int(edge_count),
        score_reversed_edges=int(reverse_count),
        score_tie_edges=int(tie_count),
        q_tie_overlap_pairs=int(q_tie_count),
        badwinner_gt_count=len(badwinner_gt_keys),
    )
    denominator = max(int(edge_count), 1)
    metric["score_reversed_edge_fraction"] = float(reverse_count / denominator) if edge_count else None
    metric["score_tie_edge_fraction"] = float(tie_count / denominator) if edge_count else None
    return metric


def count_rank_competition(
    rows: dict[str, np.ndarray], nms_iou_threshold: float = 0.5,
    q_thresholds: np.ndarray = Q_THRESHOLDS,
) -> dict:
    """Count C2-A edges on an explicitly assigned-positive row table.

    Rows are paired by (image_id, assigned_gt) only. A pair is a competition
    candidate when its decoded boxes have IoU strictly greater than the fixed
    NMS threshold. q is the mean of ten decoded-box IoU threshold indicators
    against each row's assigned GT. Equal q values do not create a directed
    edge. A score reversal means that the higher-q row has a strictly lower
    score; ``badwinner_gt_count`` is a proxy count of unique GTs with at least
    one such reversal. It is not an actual greedy-NMS winner/owner count,
    because the pure row table has no NMS ordering event.
    """
    n = _validate_rows(rows)
    if not np.isfinite(nms_iou_threshold) or not (0 <= nms_iou_threshold <= 1):
        raise ValueError("nms_iou_threshold must be in [0, 1]")
    q_thresholds = np.asarray(q_thresholds, dtype=np.float64)
    if q_thresholds.ndim != 1 or not len(q_thresholds) or not np.isfinite(q_thresholds).all():
        raise ValueError("q_thresholds must be a finite non-empty vector")

    image_id = np.asarray(rows["image_id"], dtype=np.int64)
    assigned = np.asarray(rows["assigned_gt"], dtype=np.int64)
    boxes = np.asarray(rows["decoded_boxes"], dtype=np.float64)
    gt_boxes = np.asarray(rows["assigned_gt_boxes"], dtype=np.float64)
    score = np.asarray(rows["score"], dtype=np.float64)
    positive = np.asarray(rows["proposal_positive"], dtype=bool)
    group = np.asarray(rows["group"], dtype=np.int64)
    if group.shape != (n,):
        raise ValueError("group must have shape (N,)")

    positive_indices = np.flatnonzero(positive)
    if not len(positive_indices):
        empty = _metric("all", [], [], 0, 0, 0, 0, 0, set())
        return dict(
            nms_iou_threshold=float(nms_iou_threshold),
            q_thresholds=_threshold_list(q_thresholds),
            overall=empty,
            groups=[],
        )

    assigned_iou = np.asarray(
        [_box_iou_one_to_many(boxes[i], gt_boxes[i : i + 1])[0] for i in range(n)],
        dtype=np.float64,
    )
    q = (assigned_iou[:, None] >= q_thresholds[None, :]).mean(axis=1)

    grouped: dict[tuple[int, int], list[int]] = {}
    for i in positive_indices:
        grouped.setdefault((int(image_id[i]), int(assigned[i])), []).append(int(i))

    group_events: dict[int, dict[str, object]] = {}
    overall_badwinner: set[tuple[int, int]] = set()
    overall_edges = overall_reverse = overall_ties = overall_q_ties = 0

    for gt_key, indices in grouped.items():
        for left, right in combinations(indices, 2):
            pair_iou = float(_box_iou_one_to_many(boxes[left], boxes[right : right + 1])[0])
            if not pair_iou > nms_iou_threshold:
                continue
            if q[left] == q[right]:
                target = group[left]
                event = group_events.setdefault(int(target), dict(edges=0, reverse=0, ties=0,
                                                                  q_ties=0, badwinner=set()))
                event["q_ties"] += 1
                overall_q_ties += 1
                continue
            high, low = (left, right) if q[left] > q[right] else (right, left)
            target = group[high]
            event = group_events.setdefault(int(target), dict(edges=0, reverse=0, ties=0,
                                                              q_ties=0, badwinner=set()))
            event["edges"] += 1
            overall_edges += 1
            if score[high] < score[low]:
                event["reverse"] += 1
                event["badwinner"].add(gt_key)
                overall_reverse += 1
                overall_badwinner.add(gt_key)
            elif score[high] == score[low]:
                event["ties"] += 1
                overall_ties += 1

    all_image_ids = image_id[positive_indices]
    all_assigned = assigned[positive_indices]
    overall = _metric(
        "all",
        all_image_ids,
        all_assigned,
        len(positive_indices),
        overall_edges,
        overall_reverse,
        overall_ties,
        overall_q_ties,
        overall_badwinner,
    )

    group_metrics = []
    for value in sorted({int(item) for item in group[positive_indices]}):
        selected = positive_indices[group[positive_indices] == value]
        event = group_events.get(value, dict(edges=0, reverse=0, ties=0, q_ties=0, badwinner=set()))
        group_metrics.append(
            _metric(
                value,
                image_id[selected],
                assigned[selected],
                len(selected),
                int(event["edges"]),
                int(event["reverse"]),
                int(event["ties"]),
                int(event["q_ties"]),
                set(event["badwinner"]),
            )
        )
    return dict(
        nms_iou_threshold=float(nms_iou_threshold),
        q_thresholds=_threshold_list(q_thresholds),
        overall=overall,
        groups=group_metrics,
    )


def _npz_schema(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        fields = {}
        for key in data.files:
            array = data[key]
            fields[key] = {"shape": list(array.shape), "dtype": str(array.dtype)}
    return fields


def _field_check(name: str, field: str | None, fields: dict, note: str = "") -> dict:
    return dict(requirement=name, field=field, present=bool(field and field in fields), note=note)


def audit_cache_schema(full_cache: Path, error_cache: Path, geometry_cache: Path) -> dict:
    """Describe usable fields without inferring missing sampler semantics."""
    full_fields = _npz_schema(full_cache)
    error_fields = _npz_schema(error_cache)
    geometry_fields = _npz_schema(geometry_cache)

    full_requirements = [
        _field_check("same_image", "pre_image_id", full_fields),
        _field_check("decoded_boxes", "pre_boxes", full_fields,
                     "pre_boxes are the decoded boxes passed to multiclass_nms by the hook"),
        _field_check("score", "pre_scores", full_fields,
                     "pre_scores are the vehicle scores before score filtering/NMS"),
        _field_check("nms_ownership", "owner", full_fields),
        _field_check("assigned_gt", None, full_fields,
                     "No sampler assignment or GT index is stored in the full-proposal cache"),
        _field_check("assigned_gt_boxes", None, full_fields,
                     "GT boxes are not stored alongside pre-proposals"),
        _field_check("proposal_positive", None, full_fields,
                     "No original sampler positive/ignore/background flag is stored"),
        _field_check("group", None, full_fields,
                     "No assigned-GT group can be established without an assignment"),
    ]
    error_requirements = [
        _field_check("same_image", "image_id", error_fields),
        _field_check("decoded_boxes", "boxes", error_fields,
                     "Only original score/NMS survivors are present"),
        _field_check("score", "score", error_fields),
        _field_check("assigned_gt", "matched_gt", error_fields,
                     "Post-NMS greedy evaluation match, not sampler assignment"),
        _field_check("assigned_gt_boxes", "gt_boxes", error_fields,
                     "Available, but paired only to post-NMS matching rows"),
        _field_check("proposal_positive", None, error_fields,
                     "Survivor rows have no original sampler positive flag"),
        _field_check("group", "matched_group", error_fields,
                     "Matched GT group, not sampler assignment group"),
    ]
    geometry_requirements = [
        _field_check("same_image", "image_id", geometry_fields),
        _field_check("assigned_gt", "gt_index", geometry_fields,
                     "Selected per-GT diagnostic records only"),
        _field_check("decoded_boxes", None, geometry_fields,
                     "boxes are selected raw RPN proposal/GT boxes; decoded boxes are absent"),
        _field_check("score", "logits", geometry_fields,
                     "Raw selected-record logits, not a full pre-NMS score table"),
        _field_check("proposal_positive", "kind", geometry_fields,
                     "kind identifies selected diagnostic strata, not the original sampler"),
        _field_check("group", "group", geometry_fields),
    ]

    return dict(
        candidates=[
            dict(name="recent_full_proposal", path=str(full_cache), rows=int(full_fields["pre_boxes"]["shape"][0]),
                 fields=full_fields, requirements=full_requirements,
                 valid_for_c2a=False,
                 invalid_reason="Missing sampler assigned_gt, assigned GT boxes, proposal_positive, and group fields"),
            dict(name="post_nms_error_cache", path=str(error_cache), rows=int(error_fields["boxes"]["shape"][0]),
                 fields=error_fields, requirements=error_requirements,
                 valid_for_c2a=False,
                 invalid_reason="Post-threshold/NMS survivors; matched_gt is evaluation matching, not sampler assignment"),
            dict(name="selected_geometry_cache", path=str(geometry_cache), rows=int(geometry_fields["boxes"]["shape"][0]),
                 fields=geometry_fields, requirements=geometry_requirements,
                 valid_for_c2a=False,
                 invalid_reason="Per-GT selected records, not full proposals, and no decoded-box field"),
        ],
        required_semantics=[
            "same image",
            "same original sampler assigned GT",
            "decoded boxes",
            "final vehicle score",
            "proposal-positive flag",
            "assigned GT boxes",
            "assigned GT group",
        ],
        c2a_supported=False,
    )


def _existing(path: Path) -> Path:
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _source_hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path.resolve()): _sha256(path) for path in paths if path.exists()}


def _write_report(payload: dict, output_prefix: Path) -> tuple[Path, Path]:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = output_prefix.with_suffix(".json")
    md_path = output_prefix.with_suffix(".md")
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")

    lines = [
        "# OOD450 C2-A same-GT rank competition audit",
        "",
        f"Date: {payload['date']}",
        f"Dataset: {payload['dataset_root']}",
        f"Annotation: {payload['annotation']}",
        f"Split: {payload['split']}",
        f"Command: {payload['command']}",
        "",
        f"Status: **{payload['status']}**",
        "",
        payload["conclusion"],
        "",
        "## Fixed protocol",
        "",
        f"- Original class-agnostic NMS IoU threshold: {payload['nms_iou_threshold']} (fixed; not swept).",
        f"- q thresholds: {payload['q_thresholds']}; q is the mean decoded IoU threshold indicator against the assigned GT.",
        "- A directed edge requires the same image, the same original sampler-assigned GT, proposal-positive rows, and decoded-box IoU strictly greater than the NMS threshold.",
        "- A score reversal means the higher-q endpoint has a strictly lower final vehicle score. Equal scores are counted separately as ties; q ties do not create edges.",
        "- bad-winner GT count is only the number of GTs with at least one strict score-reversed edge. It is a ranking proxy, not an observed greedy-NMS winner/owner count.",
        "",
        "## Cache denominators",
        "",
        "| Cache | Rows | Images | GT | Use |",
        "|---|---:|---:|---:|---|",
        f"| recent full-proposal | {payload['denominators']['full_proposal_rows']} | {payload['denominators']['images']} | {payload['denominators']['gt']} | schema audit only |",
        f"| post-NMS error cache | {payload['denominators']['post_nms_rows']} | {payload['denominators']['images']} | {payload['denominators']['gt']} | not a full-proposal sampler table |",
        f"| selected geometry cache | {payload['denominators']['geometry_rows']} | {payload['denominators']['images']} | {payload['denominators']['gt']} | not used; per-GT selected records |",
        "",
        "## Required-field audit",
        "",
        "| Cache | Requirement | Field | Present | Note |",
        "|---|---|---|---|---|",
    ]
    for candidate in payload["schema_audit"]["candidates"]:
        for requirement in candidate["requirements"]:
            lines.append(
                f"| {candidate['name']} | {requirement['requirement']} | "
                f"{requirement['field'] or '—'} | "
                f"{'yes' if requirement['present'] else 'no'} | "
                f"{requirement['note'] or '—'} |"
            )
    lines += [
        "",
        "The recent full-proposal cache contains pre_image_id, decoded pre_boxes, pre_scores, and NMS owner, but it does not contain sampler assigned_gt, assigned GT boxes, proposal-positive/ignore status, or assigned-GT group. The post-NMS cache matched_gt is an evaluation matching result and cannot substitute for sampler assignment. The selected geometry cache is not a full proposal distribution.",
        "",
        "## Falsifiable pair-availability gate",
        "",
        "A nonempty edge set requires both same-image/same-assigned-GT keys and an explicit proposal-positive mask. The preferred cache proves only same-image, decoded-box, score, and NMS-owner availability; it cannot prove same-GT or sampler-positive membership. Therefore any nonzero real-cache edge count would require inventing a missing field, while a later sampler capture can falsify this gate by supplying the missing fields.",
        "",
        "## Competition counts",
        "",
        "No competition counts were computed because no stored cache satisfies the C2-A row schema. Dashes are unavailable, not zero.",
        "",
        "| Group | GT | Images | positive RoIs | strict-q edges | score reversed | score ties | GTs with reversed edge (bad-winner proxy) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        "| all / each group | — | — | — | — | — | — | — |",
        "",
        "## Sources and limitations",
        "",
        "- The recent full-proposal cache is polyak_final_consensus.npz from the unchanged-base proposal-consensus observation run: 512 selected TRAIN images and 3,000 pre-proposals per image. It has no original sampler assignment, so geometric nearest-GT reconstruction is deliberately not performed.",
        "- The detector-error cache has decoded boxes, scores, GT boxes, and image IDs only for 26,071 original score/NMS survivors. It cannot expose suppressed or below-threshold competitors and its matching is not sampler assignment.",
        "- The geometry cache has gt_index and selected positive strata, but only one/few selected records per GT and raw RPN boxes. It cannot establish the full same-GT NMS competition graph.",
        "- This is TRAIN-only cache auditing; no TEST labels, fitting, threshold sweep, model update, or GPU process was used.",
        "",
        "### Source SHA256",
        "",
        "| Path | SHA256 |",
        "|---|---|",
    ]
    for path, digest in payload["hashes"].items():
        lines.append(f"| {path} | {digest} |")
    lines.append("")
    md_path.write_text("\n".join(lines))
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-cache", type=Path, default=DEFAULT_FULL_CACHE)
    parser.add_argument("--error-cache", type=Path, default=DEFAULT_ERROR_CACHE)
    parser.add_argument("--geometry-cache", type=Path, default=DEFAULT_GEOMETRY_CACHE)
    parser.add_argument("--output-prefix", type=Path, default=None)
    args = parser.parse_args(argv)

    full_cache = _existing(args.full_cache)
    error_cache = _existing(args.error_cache)
    geometry_cache = _existing(args.geometry_cache)
    screen = json.loads(_existing(DEFAULT_SCREEN).read_text())
    consensus_report = json.loads(_existing(DEFAULT_CONSENSUS_REPORT).read_text())
    _existing(DEFAULT_GEOMETRY_REPORT)
    now = datetime.now().astimezone()
    output_prefix = args.output_prefix
    if output_prefix is None:
        output_prefix = ROOT / "dataset_stats" / (
            "ood450_rank_competition_" + now.strftime("%Y%m%d_%H%M%S")
        )
    output_prefix = output_prefix if output_prefix.is_absolute() else ROOT / output_prefix

    schema_audit = audit_cache_schema(full_cache, error_cache, geometry_cache)
    source_paths = [
        Path(__file__),
        full_cache,
        error_cache,
        geometry_cache,
        _existing(DEFAULT_SCREEN),
        _existing(DEFAULT_CONSENSUS_REPORT),
        _existing(DEFAULT_GEOMETRY_REPORT),
        _existing(DEFAULT_CONFIG),
        _existing(DEFAULT_SELECTION_REPORT),
        _existing(Path(consensus_report["annotation"])),
        ROOT / "tools/proposal_consensus_observation.py",
        ROOT / "tools/train_with_detector_error_probe.py",
        ROOT / "docs/ood450/cycle2_mechanisms.md",
    ]
    source_paths = [path.resolve() for path in source_paths if path.exists()]
    denominators = dict(
        images=int(screen["images"]),
        gt=int(screen["gt"]),
        full_proposal_rows=int(schema_audit["candidates"][0]["rows"]),
        post_nms_rows=int(schema_audit["candidates"][1]["rows"]),
        geometry_rows=int(schema_audit["candidates"][2]["rows"]),
        full_proposals_per_image=int(schema_audit["candidates"][0]["rows"] // screen["images"]),
    )
    payload = dict(
        date=now.isoformat(),
        command=" ".join([str(Path(sys.argv[0]).resolve()), *sys.argv[1:]]),
        dataset_root=str(Path(consensus_report["dataset_root"]).resolve()),
        annotation=str(Path(consensus_report["annotation"]).resolve()),
        split="train only; 512 selected images from annotations_dosl.json",
        status="unavailable",
        conclusion=(
            "C2-A cannot be counted from the stored caches without fabricating sampler semantics. "
            "The preferred full-proposal cache has decoded boxes, scores and image IDs, but no "
            "original sampler assigned-GT or proposal-positive fields."
        ),
        nms_iou_threshold=0.5,
        q_thresholds=_threshold_list(Q_THRESHOLDS),
        denominators=denominators,
        schema_audit=schema_audit,
        pair_availability_gate=dict(
            same_image_available=True,
            decoded_boxes_available=True,
            score_available=True,
            assigned_gt_available=False,
            proposal_positive_available=False,
            valid_pair_count=None,
            reason="A nonempty same-GT edge set cannot be established from pre_image_id/pre_boxes/pre_scores/owner alone",
        ),
        metric_definitions=dict(
            badwinner_gt_count=(
                "Unique (image_id, assigned_gt) keys with at least one strict score-reversed edge; "
                "not a greedy-NMS winner/owner count."
            ),
            score_reversed_edges="Higher-q endpoint has strictly lower final vehicle score.",
            score_tie_edges="Higher-q and lower-q endpoints have exactly equal score.",
        ),
        computed=False,
        results=None,
        hashes=_source_hashes(source_paths),
        caveats=[
            "No geometric nearest-GT or IoU>=.5 proxy was promoted to original sampler assignment.",
            "No TEST data or labels were read for this audit.",
            "No parameter fitting, threshold sweep, model edit, or GPU process was run.",
            "The pure count function is tested on synthetic rows only; it is not a result for the incomplete cache.",
        ],
    )
    json_path, md_path = _write_report(payload, output_prefix)
    print(json.dumps({"status": payload["status"], "json": str(json_path), "md": str(md_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Summarise existing OOD error evidence without fitting or rerunning a model.

The inputs are already audited stage, error-cache, ranking, score-agreement and
TRAIN oracle reports.  This utility deliberately only derives arithmetic from
those JSON files.  In particular, it never reads predictions, fits a readout,
or recomputes the cluster-headroom oracle.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


DEFAULTS = {
    "stages": "dataset_stats/atr_umod_detection_stages_20260927_160521.json",
    "errors": "dataset_stats/atr_umod_detector_errors_20261009_112314.json",
    "ranked": "dataset_stats/atr_umod_ranked_error_types_20260927_162859.json",
    "agreement": "dataset_stats/atr_umod_box_score_agreement_20260926_100046.json",
    "suppression": "dataset_stats/atr_umod_suppression_ranking_20260926_063832.json",
    "headroom": "dataset_stats/atr_umod_cluster_headroom_20261009_133843.json",
    "calibration": "dataset_stats/atr_umod_calibration_train_ap_20261009_123826.json",
    "bbox_residual": "dataset_stats/atr_umod_bbox_residual_20261009_124602.json",
    "selector": "dataset_stats/atr_umod_selector_decisions_20261009_132933.json",
    "boundary": "dataset_stats/atr_umod_spatial_boundary_20261009_112645.json",
}

GROUPS = ("freight_car", "car", "van")
IOU_THRESHOLDS = ("0.5", "0.75")


def load_json(path: str | Path) -> dict[str, Any]:
    """Load one report and reject the common accidental empty-file case."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected an object in {path}")
    return value


def validate_inputs(reports: Mapping[str, Mapping[str, Any]]) -> None:
    """Validate only fields needed by this report, with actionable errors."""
    stage = reports["stages"]
    summaries = stage.get("summaries")
    if not isinstance(summaries, dict):
        raise ValueError("stage report lacks summaries")
    for group in GROUPS:
        if group not in summaries:
            raise ValueError(f"stage report lacks group {group}")
        thresholds = summaries[group].get("thresholds", {})
        for threshold in IOU_THRESHOLDS:
            if threshold not in thresholds:
                raise ValueError(f"stage report lacks {group} IoU {threshold}")
            values = thresholds[threshold]
            required = (
                "proposed", "refined", "scored", "final", "refinement_lost",
                "score_threshold_lost", "nms_or_cap_lost",
            )
            missing = [key for key in required if key not in values]
            if missing:
                raise ValueError(f"stage report {group}/{threshold} missing {missing}")

    errors = reports["errors"]
    counts = errors.get("counts50")
    if not isinstance(counts, dict):
        raise ValueError("error cache report lacks counts50")
    for key in ("true_positive", "pure_background", "localization", "duplicate"):
        if key not in counts:
            raise ValueError(f"error cache report lacks {key}")

    headroom = reports["headroom"]
    if not isinstance(headroom.get("metrics"), dict):
        raise ValueError("headroom report lacks metrics")
    for key in ("original", "winner_rematch", "cluster_choice",
                "winner_rematch_perfect_rejection", "cluster_choice_perfect_rejection"):
        if key not in headroom["metrics"]:
            raise ValueError(f"headroom report lacks metric {key}")
    thresholds = headroom.get("thresholds")
    if not isinstance(thresholds, list) or len(thresholds) != 10:
        raise ValueError("headroom report must retain all ten IoU thresholds")


def stage_bottlenecks(stage: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return coverage/loss arithmetic, normalised by each group's GT count."""
    rows: list[dict[str, Any]] = []
    for group in GROUPS:
        summary = stage["summaries"][group]
        gt = int(summary["gt"])
        for threshold in IOU_THRESHOLDS:
            values = summary["thresholds"][threshold]
            proposed = int(values["proposed"])
            refined = int(values["refined"])
            scored = int(values["scored"])
            final = int(values["final"])
            if not (0 <= proposed <= gt and 0 <= refined <= gt and
                    0 <= scored <= refined and 0 <= final <= scored):
                raise ValueError(f"non-monotone stage counts for {group}/{threshold}")
            rows.append({
                "group": group,
                "iou": float(threshold),
                "gt": gt,
                "proposal_coverage": proposed / gt,
                "refined_coverage": refined / gt,
                "final_coverage": final / gt,
                "proposal_missing": gt - proposed,
                "regression_recovery": refined - proposed,
                "after_regression_missing": gt - refined,
                "score_threshold_lost": int(values["score_threshold_lost"]),
                "nms_or_cap_lost": int(values["nms_or_cap_lost"]),
                "final_missing": gt - final,
                "score_loss_fraction_of_gt": int(values["score_threshold_lost"]) / gt,
                "nms_loss_fraction_of_gt": int(values["nms_or_cap_lost"]) / gt,
                "source_stage_model": stage.get("manifest", "unknown"),
            })
    return rows


def train_error_mix(errors: Mapping[str, Any]) -> dict[str, Any]:
    """Summarise the labelled IoU=.5 TRAIN cache, preserving its caveat."""
    counts = {key: int(errors["counts50"][key]["detections"]) for key in
              ("true_positive", "pure_background", "localization", "duplicate")}
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("empty TRAIN error cache")
    return {
        "counts": counts,
        "total": total,
        "fractions": {key: value / total for key, value in counts.items()},
        "images": int(errors.get("images", 0)),
        "gt": int(errors.get("gt", 0)),
        "detections": int(errors.get("detections", total)),
        "split": errors.get("split", "unknown"),
        "feature_cache": errors.get("feature_cache", "unknown"),
    }


def ranked_control(ranked: Mapping[str, Any]) -> dict[str, Any]:
    """Extract the control arm; no comparison arm is treated as a new model."""
    control = ranked.get("summaries", {}).get("control")
    if not isinstance(control, dict):
        raise ValueError("ranked-error report lacks control arm")
    result: dict[str, Any] = {"gt": int(control["gt"]), "budgets": {}}
    for threshold in IOU_THRESHOLDS:
        result["budgets"][threshold] = {}
        for budget, values in control["budgets"][threshold].items():
            row = {key: int(value) for key, value in values.items()}
            if sum(row[key] for key in row if key != "predictions") != row["predictions"]:
                raise ValueError(f"ranked-error counts do not sum for {threshold}/{budget}")
            result["budgets"][threshold][budget] = row
    result["source_control_manifest"] = ranked.get("control_manifest", "unknown")
    return result


def score_alignment(agreement: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Copy observational score/localisation measurements for requested groups."""
    # The source JSON stores a mapping while its Markdown renders a table.
    rows = agreement.get("summaries", agreement.get("groups"))
    if not isinstance(rows, dict):
        raise ValueError("score-agreement report must contain summary rows")
    result = {}
    for group in GROUPS:
        row = rows.get(group)
        if not isinstance(row, dict):
            raise ValueError(f"score-agreement report lacks {group}")
        result[group] = {
            "decoded_rho": float(row["mean_decoded_score_rho"]),
            "negative_decoded_rho_fraction": float(row["decoded_negative_rho_fraction"]),
            "mean_localization_gap": float(row["mean_localization_gap"]),
            "best_ge_075_but_top_score_lt_075": float(
                row["high_iou_available_but_top_score_below075"]),
        }
    return result


def suppression_witnesses(suppression: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    """Keep only the descriptive NMS-witness rows for the three target groups."""
    rows = suppression.get("summaries", suppression.get("groups"))
    if not isinstance(rows, dict):
        raise ValueError("suppression report must contain summary rows")
    result = {}
    for group in GROUPS:
        row = rows.get(group)
        if not isinstance(row, dict):
            raise ValueError(f"suppression report lacks {group}")
        result[group] = {
            "lost50": int(row["0.5"]["lost_gt"]),
            "lost75": int(row["0.75"]["lost_gt"]),
            "images50": int(row["0.5"]["images"]),
            "images75": int(row["0.75"]["images"]),
        }
    return result


def headroom_summary(headroom: Mapping[str, Any]) -> dict[str, Any]:
    """Derive deltas from the already-computed TRAIN oracle, never recompute it."""
    metrics = headroom["metrics"]
    original = metrics["original"]
    names = ("winner_rematch", "winner_rematch_perfect_rejection",
             "cluster_choice", "cluster_choice_perfect_rejection")
    delta = {}
    for name in names:
        delta[name] = {metric: float(metrics[name][metric] - original[metric])
                       for metric in ("map", "ap50", "ap75")}
    return {
        "metrics": {name: {metric: float(value[metric])
                            for metric in ("map", "ap50", "ap75")}
                    for name, value in metrics.items()},
        "delta_vs_original": delta,
        "thresholds": [float(value) for value in headroom["thresholds"]],
        "stage_match_counts": headroom["stage_match_counts"],
        "caveat": headroom.get("caveat", ""),
        "oracle_only": True,
    }


def boundary_screen(boundary: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract the existing post-NMS boundary probe as a negative/limited control."""
    names = {0: "car", 1: "van", 2: "truck", 3: "bus"}
    result = {}
    for item in boundary.get("results", []):
        group_id = int(item.get("group", -1))
        if not item.get("available") or group_id not in names:
            continue
        view = item["views"]["all_errors"]
        metrics = view["metrics"]
        deltas = view["versus_refit"]
        result[names[group_id]] = {
            "support_images": int(item["support_images"]),
            "refit_auc": float(metrics["refit_logits"]["pooled_auc"]),
            "boundary_auc": float(metrics["boundary"]["pooled_auc"]),
            "boundary_delta": float(deltas["boundary"]["delta"]),
            "boundary_ci95": [float(x) for x in deltas["boundary"]["ci95"]],
            "conditioned_auc": float(metrics["conditioned_boundary"]["pooled_auc"]),
            "conditioned_delta": float(deltas["conditioned_boundary"]["delta"]),
            "conditioned_ci95": [float(x) for x in deltas["conditioned_boundary"]["ci95"]],
            "freight_available": False,
        }
    return result


def build_payload(reports: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Build a serialisable evidence package and explicit interpretation limits."""
    validate_inputs(reports)
    return {
        "report_kind": "OOD450 error-mechanism evidence audit",
        "inputs": {name: str(path) for name, path in reports.get("_paths", {}).items()},
        "test_lineage_caveat": "Stage, ranked-error, score-agreement and suppression inputs are existing fixed-protocol exports from different historical reference/prototype work directories (not one exact best28 forward). They are descriptive mechanism evidence only; cross-report differences must not be called method effects or exact best-model AP.",
        "stage_bottlenecks": stage_bottlenecks(reports["stages"]),
        "train_error_mix": train_error_mix(reports["errors"]),
        "test_ranked_control": ranked_control(reports["ranked"]),
        "test_score_alignment": score_alignment(reports["agreement"]),
        "test_nms_witnesses": suppression_witnesses(reports["suppression"]),
        "boundary_screen": boundary_screen(reports["boundary"]),
        "train_headroom": headroom_summary(reports["headroom"]),
        "evidence_gaps": [
            {
                "id": "pre_nms_candidate_representation",
                "finding": "The stage and actual-error reports separate proposal, decoded, score and NMS stages, but the error-feature cache contains only original-threshold/NMS survivors.",
                "missing": "A feature/label cache for every pre-NMS RoI (7x7 spatial feature, RPN objectness, decoded/raw box, assignment at IoU .50:.95, score and NMS ownership), including suppressed and below-threshold candidates.",
                "why_it_matters": "Without these rows, learnability of a representation that could prevent score/NMS loss or reject localization/background candidates cannot be tested; post-NMS low-dimensional AUC/AP screens are insufficient.",
            },
            {
                "id": "freight_transfer",
                "finding": "TRAIN caches contain car/van/truck/bus groups, while freight_car is the OOD test group.",
                "missing": "Image-disjoint pseudo-OOD or a predeclared held-group candidate-level detection-AP replay for the proposed representation, with no test fitting.",
                "why_it_matters": "A train-only frozen readout or AUC gain is conditional on a detector trained on the seen groups and cannot establish freight learnability or transfer.",
            },
            {
                "id": "causal_stage_attribution",
                "finding": "Stage coverage is an observational per-GT description; NMS witness rows are not exact internal NMS causes.",
                "missing": "A paired same-forward pre-NMS candidate audit that records which candidate disappeared at each stage and its representation/status.",
                "why_it_matters": "The current counts identify where recall disappears, not which loss or representation caused it.",
            },
        ],
        "recommended_new_information": {
            "name": "pre-NMS spatial instance-integrity representation",
            "requirement": "Retain the full RoIAlign 7x7 spatial pattern together with decoded box geometry and RPN objectness for every pre-NMS candidate before score filtering/NMS; learn a shared candidate-quality signal against multi-IoU validity plus explicit pure-background/localization/duplicate statuses.",
            "not_low_dimensional_readout": "This is a candidate-level representation and supervision requirement, not a wider pooled/prototype/logit residual. It targets the observed score/NMS and localization bottlenecks before candidates are discarded.",
            "candidate_mapping": "A minimal permitted realization is the proposed zero-initialized one-bin outer-context ring contrast added only to the common input, while leaving the private/bbox path, loss weights, IntraOrth equation, score threshold, NMS and evaluator unchanged. This tests whether spatial context is learnable end-to-end; it is not evidence that the ring will improve AP.",
            "falsifiable_gate": "On image-disjoint seen-group and predeclared pseudo-OOD screens, the candidate-quality ordering must improve detection AP/relevant recall at .50 and .75 while not reducing car/van AP or increasing the below-.50 high-budget FP count; otherwise reject without test-arm tuning.",
            "limits": "The gate tests learnability of the representation, not a guarantee of TEST AP1500 or freight improvement.",
            "existing_boundary_control": "The existing post-NMS 7x7 boundary-difference screen is not positive evidence for this end-to-end change: its unconditional boundary AUC delta is +0.00956 for car, +0.00104 for van (CI crosses zero), -0.00660 for truck, and +0.00349 for bus; after conditioning on the task plane it falls by -0.07928, -0.00701, -0.00651, and -0.04259 respectively. Freight has no boundary screen. Because that probe is frozen, post-NMS and readout-level, it does not falsify a zero-initialized end-to-end common-input boundary extension, but it makes the candidate a risk-controlled falsification rather than an evidence-backed expected gain.",
        },
    }


def markdown(payload: Mapping[str, Any]) -> str:
    """Render a compact, provenance-first report for human review."""
    lines = [
        "# OOD450 error-mechanism diagnosis",
        "",
        "This report is a read-only synthesis of existing test stage/ranking reports and TRAIN caches. It does not fit a model, select a test hyperparameter, rerun the cluster-headroom oracle, or claim detector AP.",
        "",
        "## Stage bottlenecks (existing test export)",
        "",
        payload["test_lineage_caveat"],
        "",
        "Counts are per-GT geometric coverage and can reuse boxes; they are not additive AP causes. `score_lost` is refined coverage absent after the fixed 0.05 score threshold, and `nms_lost` is the subsequent NMS/cap loss.",
        "",
        "| Group | IoU | RPN/proposal | Refined | Final | Proposal missing | Regression recovery | Score lost | NMS/cap lost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["stage_bottlenecks"]:
        lines.append(
            f"| {row['group']} | {row['iou']:.2f} | {row['proposal_coverage']:.2%} | {row['refined_coverage']:.2%} | {row['final_coverage']:.2%} | {row['proposal_missing']} | {row['regression_recovery']} | {row['score_threshold_lost']} | {row['nms_or_cap_lost']} |"
        )
    lines += [
        "",
        "Interpretation: freight is not primarily an RPN-coverage failure at IoU=.50 (85.87% proposal coverage), but it loses 177/78 GT witnesses at score/NMS stages; at IoU=.75 its proposal coverage is only 53.87%, while decoding recovers 187 witnesses before 119/208 are lost at score/NMS. Car is RPN-limited at IoU=.50 (71.65% proposal coverage); van is intermediate (85.56%). Thus one global ‘improve RPN’ or ‘improve score’ diagnosis is false.",
        "",
        "## TRAIN error population (descriptive only)",
        "",
        "| Status at IoU=.50 | Detections | Fraction |",
        "|---|---:|---:|",
    ]
    mix = payload["train_error_mix"]
    for key in ("true_positive", "pure_background", "localization", "duplicate"):
        lines.append(f"| {key} | {mix['counts'][key]} | {mix['fractions'][key]:.2%} |")
    lines += [
        "",
        "This is a 512-image TRAIN cache of original-threshold/NMS survivors, not a test FP decomposition: pure background is 61.04%, localization 21.94%, duplicate 1.50%. The large error population motivates candidate-level evidence, but cannot be converted into TEST AP loss.",
        "",
        "## Test ranking and score/localisation evidence",
        "",
        "At the existing top-GT-count diagnostic budget (14,552), the control arm has 5,095 below-IoU=.50 rows at both IoU targets; at IoU=.75 it has 1,627 .50-to-.75 localization rows. Below-.50 rows are not separable into pure background versus severe mislocalization by this report.",
        "",
        "The freight score/localisation screen reports decoded score correlation 0.3651, 26.76% negative correlation rows, mean localization gap 0.0734, and 212 GTs with a >=.75 box whose top-scoring candidate is below .75. These are conditional observational measurements from an existing test export, not causal estimates or a fitted quality model.",
        "",
        "NMS witness counts are 72/206 freight GTs at IoU=.50/.75 (car 178/551; van 42/142). They show overlapping higher-scored witnesses, not exact NMS internal causes; the stage report combines NMS and cap.",
        "",
        "## Existing TRAIN headroom oracle",
        "",
        "| Diagnostic | AP1500 envelope | AP50 | AP75 | ΔAP1500 vs original |",
        "|---|---:|---:|---:|---:|",
    ]
    head = payload["train_headroom"]
    for name in ("original", "winner_rematch", "winner_rematch_perfect_rejection",
                 "cluster_choice", "cluster_choice_perfect_rejection"):
        metric = head["metrics"][name]
        delta = 0.0 if name == "original" else head["delta_vs_original"][name]["map"]
        lines.append(f"| {name} | {metric['map']:.6f} | {metric['ap50']:.6f} | {metric['ap75']:.6f} | {delta:+.6f} |")
    lines += [
        "",
        "These are GT-assisted TRAIN oracles, not models or TEST AP. `winner_rematch` leaves the original envelope unchanged; `cluster_choice` permits choosing an existing candidate inside each original cluster; perfect rejection separately removes oracle FPs. Every IoU threshold is solved independently over the ten thresholds, so the reported multi-threshold AP envelope is not necessarily jointly attainable by one detector output. It is evidence of conditional headroom, not evidence that the current representation can learn the choice.",
        "",
        "## Recommended missing information",
        "",
        f"**{payload['recommended_new_information']['name']}**: {payload['recommended_new_information']['requirement']}",
        "",
        payload["recommended_new_information"]["not_low_dimensional_readout"],
        "",
        payload["recommended_new_information"]["candidate_mapping"],
        "",
        "Minimum falsifiable gate: " + payload["recommended_new_information"]["falsifiable_gate"],
        "",
        payload["recommended_new_information"]["existing_boundary_control"],
        "",
        "This does not guarantee TEST AP1500 > .450 or freight_car improvement.",
        "",
        "## Evidence gaps",
        "",
    ]
    for gap in payload["evidence_gaps"]:
        lines += [f"### {gap['id']}", "", f"- Finding: {gap['finding']}", f"- Missing: {gap['missing']}", f"- Why it matters: {gap['why_it_matters']}", ""]
    lines += [
        "## Input reports",
        "",
    ]
    for name, path in payload["inputs"].items():
        lines.append(f"- `{name}`: `{path}`")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in DEFAULTS.items():
        parser.add_argument(f"--{key.replace('_', '-')}-json", dest=key, default=default)
    parser.add_argument("--output-prefix", required=True,
                        help="Destination prefix; writes PREFIX.json and PREFIX.md")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = {key: getattr(args, key) for key in DEFAULTS}
    reports = {key: load_json(path) for key, path in paths.items()}
    reports["_paths"] = paths  # type: ignore[assignment]
    payload = build_payload(reports)
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".json", ".md"):
        destination = prefix.with_suffix(suffix)
        if destination.exists():
            raise FileExistsError(destination)
    prefix.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
    prefix.with_suffix(".md").write_text(markdown(payload))
    print(json.dumps({"json": str(prefix.with_suffix('.json')), "markdown": str(prefix.with_suffix('.md'))}, indent=2))


if __name__ == "__main__":
    main()

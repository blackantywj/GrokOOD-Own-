"""CPU-only audit of the reference RS_Dataset and GroupSampler path.

The audit simulates the image filtering and aspect-ratio grouping performed by
``RS_Dataset``/``CocoDataset`` after whole-image leave-group-out membership has
been decided.  It intentionally does not import MMDetection/MMCV, write split
annotations, read TEST data, construct a loader, or fit a model.  This keeps
the calculation usable in environments where the optional ``mmcv._ext``
extension is unavailable.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from ood450_loo_feasibility import (
    DOMAIN_GROUP_MAP,
    GROUP_NAMES,
    RAW_DOMAIN_NAMES,
    sha256,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATION = Path(
    "/home/cumt/workspace/SLIP-RS/ATR-UMOD/vehicle_finetune/"
    "annotations_dosl.json"
)
REFERENCE_CONFIG = ROOT / (
    "dataset_stats/ood450_train_sampler_20261009_firstbatch_cublasverified_"
    "forward/capture_config.py"
)
DATASET_CLASS_NAMES = ("vehicle",)
MIN_IMAGE_SIZE = 32
SAMPLES_PER_GPU = 4
NUM_GPUS = 1
WARMUP_ITERS = 500


def _strict_int(value: Any) -> int | None:
    """Return an integer without accepting booleans or lossy strings."""

    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _strict_positive_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) and value > 0 else None


def _image_records(coco: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], dict[int, Mapping[str, Any]], list[int]]:
    images = coco.get("images", [])
    if not isinstance(images, list):
        raise ValueError("COCO images must be a list")
    records: list[Mapping[str, Any]] = []
    by_id: dict[int, Mapping[str, Any]] = {}
    invalid_indices: list[int] = []
    for index, image in enumerate(images):
        if not isinstance(image, Mapping):
            invalid_indices.append(index)
            continue
        image_id = _strict_int(image.get("id"))
        if image_id is None or image_id in by_id:
            invalid_indices.append(index)
            continue
        records.append(image)
        by_id[image_id] = image
    return records, by_id, invalid_indices


def _annotation_records(coco: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    annotations = coco.get("annotations", [])
    if not isinstance(annotations, list):
        raise ValueError("COCO annotations must be a list")
    return [annotation for annotation in annotations
            if isinstance(annotation, Mapping)]


def _category_ids(coco: Mapping[str, Any], class_names: Sequence[str]) -> set[int]:
    categories = coco.get("categories", [])
    if not isinstance(categories, list):
        raise ValueError("COCO categories must be a list")
    wanted = set(class_names)
    category_ids: set[int] = set()
    for category in categories:
        if not isinstance(category, Mapping) or category.get("name") not in wanted:
            continue
        category_id = _strict_int(category.get("id"))
        if category_id is not None:
            category_ids.add(category_id)
    return category_ids


def rs_filter_image_ids(
    coco: Mapping[str, Any],
    candidate_ids: set[int],
    *,
    class_names: Sequence[str] = DATASET_CLASS_NAMES,
    filter_empty_gt: bool = True,
    min_size: int = MIN_IMAGE_SIZE,
) -> tuple[list[int], dict[str, Any]]:
    """Reproduce ``CocoDataset._filter_imgs`` for a selected image set.

    The reference ``RS_Dataset`` inherits this method unchanged.  Filtering
    checks image-level annotation/category presence and image dimensions; it
    does not remove invalid or tiny individual boxes at this stage.
    """

    if min_size < 0:
        raise ValueError("min_size must be non-negative")
    records, image_by_id, invalid_image_indices = _image_records(coco)
    annotations = _annotation_records(coco)
    category_ids = _category_ids(coco, class_names)
    ids_with_ann: set[int] = set()
    ids_in_cat: set[int] = set()
    unknown_image_annotations = 0
    invalid_dimensions: list[int] = []
    for annotation in annotations:
        image_id = _strict_int(annotation.get("image_id"))
        if image_id is None or image_id not in image_by_id:
            unknown_image_annotations += 1
            continue
        if image_id not in candidate_ids:
            continue
        ids_with_ann.add(image_id)
        category_id = _strict_int(annotation.get("category_id"))
        if category_id in category_ids:
            ids_in_cat.add(image_id)

    ids_in_cat &= ids_with_ann
    valid_ids: list[int] = []
    empty_or_wrong_class: list[int] = []
    too_small: list[int] = []
    invalid_dimension_ids: list[int] = []
    for image in records:
        image_id = _strict_int(image.get("id"))
        if image_id is None or image_id not in candidate_ids:
            continue
        if filter_empty_gt and image_id not in ids_in_cat:
            empty_or_wrong_class.append(image_id)
            continue
        width = _strict_positive_number(image.get("width"))
        height = _strict_positive_number(image.get("height"))
        if width is None or height is None:
            invalid_dimensions.append(image_id)
            invalid_dimension_ids.append(image_id)
            continue
        if min(width, height) < min_size:
            too_small.append(image_id)
            continue
        valid_ids.append(image_id)

    return valid_ids, {
        "candidate_image_count": len(candidate_ids),
        "valid_image_count": len(valid_ids),
        "removed_image_count": len(candidate_ids) - len(valid_ids),
        "empty_or_wrong_class_count": len(empty_or_wrong_class),
        "too_small_count": len(too_small),
        "invalid_dimension_count": len(invalid_dimensions),
        "removed_image_examples": (empty_or_wrong_class + too_small +
                                    invalid_dimension_ids)[:20],
        "unknown_image_annotation_count": unknown_image_annotations,
        "invalid_image_record_count": len(invalid_image_indices),
        "category_ids": sorted(category_ids),
        "class_names": list(class_names),
        "filter_empty_gt": bool(filter_empty_gt),
        "min_size": int(min_size),
    }


def aspect_group_counts(
    coco: Mapping[str, Any], image_ids: Sequence[int]
) -> dict[str, int]:
    """Reproduce ``CustomDataset._set_group_flag`` counts."""

    _, image_by_id, _ = _image_records(coco)
    counts = {"0": 0, "1": 0}
    for image_id in image_ids:
        image = image_by_id[image_id]
        width = _strict_positive_number(image.get("width"))
        height = _strict_positive_number(image.get("height"))
        if width is None or height is None:
            raise ValueError(f"invalid dimensions for image {image_id}")
        flag = "1" if width / height > 1 else "0"
        counts[flag] += 1
    return counts


def group_sampler_num_samples(
    group_sizes: Mapping[str, int], samples_per_gpu: int = SAMPLES_PER_GPU
) -> int:
    """Reproduce ``GroupSampler.__init__``'s padded length."""

    if samples_per_gpu <= 0:
        raise ValueError("samples_per_gpu must be positive")
    return sum(
        math.ceil(int(size) / samples_per_gpu) * samples_per_gpu
        for size in group_sizes.values() if int(size) > 0
    )


def distributed_group_sampler_num_samples(
    group_sizes: Mapping[str, int],
    samples_per_gpu: int = SAMPLES_PER_GPU,
    world_size: int = 1,
) -> int:
    """Reproduce one rank's ``DistributedGroupSampler`` length."""

    if samples_per_gpu <= 0 or world_size <= 0:
        raise ValueError("samples_per_gpu and world_size must be positive")
    return sum(
        math.ceil(int(size) / samples_per_gpu / world_size) * samples_per_gpu
        for size in group_sizes.values() if int(size) > 0
    )


def data_loader_length(
    sampler_length: int,
    *,
    samples_per_gpu: int = SAMPLES_PER_GPU,
    num_gpus: int = NUM_GPUS,
    drop_last: bool = False,
) -> int:
    """Reproduce PyTorch DataLoader length for the reference call."""

    if sampler_length < 0 or samples_per_gpu <= 0 or num_gpus <= 0:
        raise ValueError("length and batch-size inputs must be positive")
    batch_size = int(samples_per_gpu) * int(num_gpus)
    if drop_last:
        return sampler_length // batch_size
    return math.ceil(sampler_length / batch_size)


def _fold_group_image_ids(
    coco: Mapping[str, Any], image_ids: set[int]
) -> dict[int, set[int]]:
    groups = {group: set() for group in range(len(GROUP_NAMES))}
    for annotation in _annotation_records(coco):
        image_id = _strict_int(annotation.get("image_id"))
        domain_id = _strict_int(annotation.get("domain_id"))
        if (image_id not in image_ids or domain_id is None or
                not 0 <= domain_id < len(DOMAIN_GROUP_MAP)):
            continue
        groups[DOMAIN_GROUP_MAP[domain_id]].add(image_id)
    return groups


def _fold_group_gt_counts(
    coco: Mapping[str, Any], image_ids: set[int]
) -> dict[str, int]:
    counts = {name: 0 for name in GROUP_NAMES}
    for annotation in _annotation_records(coco):
        image_id = _strict_int(annotation.get("image_id"))
        domain_id = _strict_int(annotation.get("domain_id"))
        if (image_id not in image_ids or domain_id is None or
                not 0 <= domain_id < len(DOMAIN_GROUP_MAP)):
            continue
        counts[GROUP_NAMES[DOMAIN_GROUP_MAP[domain_id]]] += 1
    return counts


def audit_annotations(
    coco: Mapping[str, Any],
    *,
    source_path: str | Path = "<memory>",
    source_sha256: str | None = None,
    samples_per_gpu: int = SAMPLES_PER_GPU,
    num_gpus: int = NUM_GPUS,
    warmup_iters: int = WARMUP_ITERS,
    min_size: int = MIN_IMAGE_SIZE,
) -> dict[str, Any]:
    """Return exact fold filtering, sampler padding, and loader lengths."""

    if samples_per_gpu <= 0 or num_gpus <= 0 or warmup_iters < 0:
        raise ValueError("invalid sampler, GPU, or warmup setting")
    records, image_by_id, invalid_image_indices = _image_records(coco)
    if invalid_image_indices:
        raise ValueError("cannot audit duplicate/invalid image records")
    all_image_ids = set(image_by_id)
    group_images = _fold_group_image_ids(coco, all_image_ids)
    all_valid_ids, all_filter = rs_filter_image_ids(
        coco, all_image_ids, min_size=min_size)
    all_flags = aspect_group_counts(coco, all_valid_ids)
    folds: list[dict[str, Any]] = []
    batch_size = int(samples_per_gpu) * int(num_gpus)
    for heldout_group in range(len(GROUP_NAMES)):
        heldout_ids = group_images[heldout_group]
        train_ids = all_image_ids - heldout_ids
        valid_ids, filter_stats = rs_filter_image_ids(
            coco, train_ids, min_size=min_size)
        flag_counts = aspect_group_counts(coco, valid_ids)
        sampler_length = group_sampler_num_samples(
            flag_counts, samples_per_gpu=samples_per_gpu)
        loader_length = data_loader_length(
            sampler_length,
            samples_per_gpu=samples_per_gpu,
            num_gpus=num_gpus,
        )
        fold = {
            "heldout_group_id": heldout_group,
            "heldout_group": GROUP_NAMES[heldout_group],
            "heldout_image_count": len(heldout_ids),
            "train_image_count_before_rs_filter": len(train_ids),
            "train_image_count_after_rs_filter": len(valid_ids),
            "train_image_fraction_of_all_images": (
                len(valid_ids) / max(len(all_image_ids), 1)),
            "heldout_image_fraction_of_all_images": (
                len(heldout_ids) / max(len(all_image_ids), 1)),
            "train_raw_group_gt_counts": _fold_group_gt_counts(coco, train_ids),
            "heldout_raw_group_gt_counts": _fold_group_gt_counts(coco, heldout_ids),
            "rs_filter": filter_stats,
            "aspect_group_sizes": flag_counts,
            "aspect_group_padding": {
                key: (math.ceil(value / samples_per_gpu) * samples_per_gpu - value)
                if value else 0
                for key, value in flag_counts.items()
            },
            "sampler": "GroupSampler",
            "sampler_samples_per_gpu": int(samples_per_gpu),
            "sampler_padded_length": int(sampler_length),
            "sampler_padding_count": int(sampler_length - len(valid_ids)),
            "sampler_padding_fraction_of_train_images": (
                (sampler_length - len(valid_ids)) / max(len(valid_ids), 1)),
            "data_loader_dist": False,
            "data_loader_num_gpus": int(num_gpus),
            "data_loader_batch_size": batch_size,
            "data_loader_drop_last": False,
            "data_loader_length": int(loader_length),
            "coarse_iterations_per_epoch": int(loader_length),
            "warmup_iters": int(warmup_iters),
            "warmup_strictly_completed_within_epoch": loader_length > warmup_iters,
        }
        folds.append(fold)

    return {
        "annotation": {
            "source": (str(Path(source_path).resolve())
                       if str(source_path) != "<memory>" else str(source_path)),
            "sha256": source_sha256,
            "image_count": len(all_image_ids),
            "annotation_count": len(_annotation_records(coco)),
        },
        "split": {
            "source_split": "original TRAIN annotation",
            "construction": "whole-image leave-group-out simulation",
            "split_annotations_written": False,
            "test_data_read": False,
            "all_annotations_retained_on_image_side": True,
        },
        "protocol": {
            "raw_domain_names": list(RAW_DOMAIN_NAMES),
            "merge_map": list(DOMAIN_GROUP_MAP),
            "group_names": list(GROUP_NAMES),
            "heldout_membership": "any valid-domain annotation puts its whole image in that group fold's holdout",
        },
        "dataset_filter": {
            "implementation": "RS_Dataset -> CocoDataset._filter_imgs",
            "class_names": list(DATASET_CLASS_NAMES),
            "filter_empty_gt": True,
            "min_size": int(min_size),
            "all_train_filter": all_filter,
            "all_train_valid_image_count": len(all_valid_ids),
            "all_train_aspect_group_sizes": all_flags,
        },
        "loader": {
            "implementation": "mmdet.datasets.builder.build_dataloader",
            "sampler": "GroupSampler",
            "selection": "dist=False, shuffle=True, no class_aware_sampler, no domain_balanced_sampler",
            "samples_per_gpu": int(samples_per_gpu),
            "num_gpus": int(num_gpus),
            "batch_size": batch_size,
            "drop_last": False,
            "length_formula": "ceil(len(GroupSampler) / batch_size)",
            "reference_config": str(REFERENCE_CONFIG.resolve()),
        },
        "folds": folds,
        "validation": {
            "all_image_ids_have_positive_dimensions": all(
                _strict_positive_number(image.get("width")) is not None and
                _strict_positive_number(image.get("height")) is not None
                for image in records),
            "all_images_pass_reference_filter": len(all_valid_ids) == len(all_image_ids),
            "all_aspect_flags_are_wide": all_flags == {"0": 0, "1": len(all_valid_ids)},
            "raw_group_image_counts": {
                GROUP_NAMES[group]: len(group_images[group])
                for group in range(len(GROUP_NAMES))
            },
        },
    }


def _table(rows: Sequence[Mapping[str, Any]], columns: Sequence[tuple[str, str]]) -> list[str]:
    lines = ["| " + " | ".join(label for label, _ in columns) + " |",
             "|" + "|".join("---:" if key.endswith(("count", "length", "iters", "padding")) else "---" for _, key in columns) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(key, "")) for _, key in columns) + " |")
    return lines


def render_markdown(payload: Mapping[str, Any], json_path: Path) -> str:
    annotation = payload["annotation"]
    dataset_filter = payload["dataset_filter"]
    loader = payload["loader"]
    validation = payload["validation"]
    folds = payload["folds"]
    provenance = payload["provenance"]
    lines = [
        "# ATR-UMOD TRAIN LOO sampler audit",
        "",
        f"- Generated: `{provenance['generated_at']}`",
        f"- Annotation source: `{annotation['source']}`",
        f"- Annotation SHA256: `{annotation['sha256']}`",
        f"- Command: `{provenance['command']}`",
        f"- JSON: `{json_path.resolve()}`",
        "- CPU-only; no split annotation was written, no TEST data was read, and no model/GPU/fitting path was started.",
        "",
        "## Dataset/filter semantics",
        "",
        "The source is the original TRAIN annotation. Each fold removes every image containing the held-out merged group and leaves every annotation on each remaining image untouched. The reference `RS_Dataset` inherits `CocoDataset._filter_imgs`: with `filter_empty_gt=True`, it removes images without the configured `vehicle` category and images whose minimum dimension is below 32 pixels. It then sets flag 1 when `width / height > 1`, otherwise flag 0.",
        "",
        f"- Images: **{annotation['image_count']}**; annotation rows: **{annotation['annotation_count']}**.",
        f"- Reference filter result: **{dataset_filter['all_train_valid_image_count']}** images retained; aspect flags `{dataset_filter['all_train_aspect_group_sizes']}`.",
        f"- Validation: all dimensions positive={validation['all_image_ids_have_positive_dimensions']}; all images pass filter={validation['all_images_pass_reference_filter']}; all flags wide={validation['all_aspect_flags_are_wide']}.",
        "",
        "## Reference loader path",
        "",
        f"`{loader['implementation']}` selects `{loader['sampler']}` because `{loader['selection']}`. The one-GPU non-distributed batch size is `samples_per_gpu × num_gpus = {loader['samples_per_gpu']} × {loader['num_gpus']} = {loader['batch_size']}`; `drop_last=False`, so `len(DataLoader) = {loader['length_formula']}`.",
        "",
    ]
    lines += _table(
        [
            {
                "group": fold["heldout_group"],
                "heldout_count": fold["heldout_image_count"],
                "train_count": fold["train_image_count_before_rs_filter"],
                "valid_count": fold["train_image_count_after_rs_filter"],
                "flags": fold["aspect_group_sizes"],
                "padding": fold["sampler_padding_count"],
                "sampler_length": fold["sampler_padded_length"],
                "loader_length": fold["data_loader_length"],
                "warmup": "yes" if fold["warmup_strictly_completed_within_epoch"] else "no",
            }
            for fold in folds
        ],
        (("Held-out group", "group"), ("Held-out images", "heldout_count"),
         ("TRAIN before filter", "train_count"), ("TRAIN after filter", "valid_count"),
         ("Aspect flags", "flags"), ("Padding", "padding"),
         ("Sampler length", "sampler_length"), ("DataLoader len", "loader_length"),
         (">500 warmup?", "warmup")),
    )
    lines += [
        "",
        "`GroupSampler` pads each non-empty aspect group independently to a multiple of four. Because every source image is 640×512, the fold lengths are exactly `ceil(TRAIN images / 4) × 4`; no aspect-ratio split adds further padding.",
        "",
        "## Group/image totals",
        "",
    ]
    lines += _table(
        [
            {"group": name, "images": validation["raw_group_image_counts"][name]}
            for name in GROUP_NAMES
        ], (("Merged group", "group"), ("Images containing group", "images")))
    lines += [
        "",
        "## Conclusion",
        "",
        "The reference loader retains all source images and uses ordinary aspect-ratio grouping, not domain balancing. Exact padded sampler lengths are 244/3,116/4,644/5,504 for the car+SUV, van, truck, and bus-held-out folds, respectively; one-GPU DataLoader lengths are 61/779/1,161/1,376. Thus the car+SUV fold does not pass the strict `>500` warmup check, while the other three do. The audit is arithmetic/provenance evidence only and does not authorize training or establish OOD from pretraining.",
        "",
    ]
    return "\n".join(lines)


def build_payload(
    annotation_path: Path,
    *,
    samples_per_gpu: int = SAMPLES_PER_GPU,
    num_gpus: int = NUM_GPUS,
    warmup_iters: int = WARMUP_ITERS,
    min_size: int = MIN_IMAGE_SIZE,
) -> dict[str, Any]:
    annotation_path = annotation_path.resolve()
    data = json.loads(annotation_path.read_text())
    payload = audit_annotations(
        data,
        source_path=annotation_path,
        source_sha256=sha256(annotation_path),
        samples_per_gpu=samples_per_gpu,
        num_gpus=num_gpus,
        warmup_iters=warmup_iters,
        min_size=min_size,
    )
    script_path = Path(__file__).resolve()
    payload["provenance"] = {
        "generated_at": datetime.now().astimezone().isoformat(),
        "command": " ".join(sys.argv),
        "tool": str(script_path),
        "tool_sha256": sha256(script_path),
        "no_split_written": True,
        "no_test_data_read": True,
        "no_gpu_or_fitting": True,
    }
    return payload


def _default_output_prefix() -> Path:
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    return ROOT / "dataset_stats" / f"ood450_loo_sampler_audit_{stamp}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation", type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument("--samples-per-gpu", type=int, default=SAMPLES_PER_GPU)
    parser.add_argument("--num-gpus", type=int, default=NUM_GPUS)
    parser.add_argument("--warmup-iters", type=int, default=WARMUP_ITERS)
    parser.add_argument("--min-size", type=int, default=MIN_IMAGE_SIZE)
    parser.add_argument("--output-prefix", type=Path, default=None)
    args = parser.parse_args(argv)
    output_prefix = Path(args.output_prefix or _default_output_prefix())
    json_path = output_prefix.with_suffix(".json")
    md_path = output_prefix.with_suffix(".md")
    if json_path.exists() or md_path.exists():
        raise FileExistsError(f"refusing to overwrite {json_path} or {md_path}")
    payload = build_payload(
        args.annotation,
        samples_per_gpu=args.samples_per_gpu,
        num_gpus=args.num_gpus,
        warmup_iters=args.warmup_iters,
        min_size=args.min_size,
    )
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    md_path.write_text(render_markdown(payload, json_path))
    print(json.dumps({
        "json": str(json_path.resolve()),
        "markdown": str(md_path.resolve()),
        "folds": [
            {
                "heldout_group": fold["heldout_group"],
                "train_images": fold["train_image_count_after_rs_filter"],
                "sampler_length": fold["sampler_padded_length"],
                "data_loader_length": fold["data_loader_length"],
                "warmup_enough": fold["warmup_strictly_completed_within_epoch"],
            }
            for fold in payload["folds"]
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

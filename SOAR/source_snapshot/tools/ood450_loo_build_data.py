"""Build audited whole-image TRAIN leave-group-out data for OOD-450.

This module is deliberately independent of MMDetection.  It has two jobs:

* audit the source/provenance boundary, including the original class-bearing
  XML labels and identity overlap with known TEST annotation candidates; and
* write independent, non-overwriting whole-image ``van``, ``truck`` and
  ``bus`` folds.

The primary annotation is a COCO-shaped JSON with one detector category and a
fixed raw ``domain_id`` convention.  A held-out image is selected from the
merged global group and *all* of its annotations are kept on the held-out
side.  No original annotation field is rewritten, relabelled, or dropped by
the split; optional evaluator-only ``source_class``/``orig_class`` fields are
derived from the unchanged raw domain ID when absent.

The generated manifest is the audit boundary for later artifact builders.  It
records the source/output hashes, ordered image identities, global/raw group
semantics, counts, and validation checks.  TEST files are inspected only for
identity/provenance overlap; they are never used to construct a fold.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable, Mapping, Sequence
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_ANNOTATION = Path(
    "/home/cumt/workspace/SLIP-RS/ATR-UMOD/vehicle_finetune/"
    "annotations_dosl.json"
)
DEFAULT_XML_LABEL_DIR = Path(
    "/home/cumt/workspace/SLIP-RS/ATR-UMOD/extracted/train/labels"
)
DEFAULT_TRAIN_IMAGE_DIR = Path(
    "/home/cumt/workspace/SLIP-RS/ATR-UMOD/extracted/train/images"
)
DEFAULT_TEST_IMAGE_DIR = Path(
    "/home/cumt/workspace/SLIP-RS/ATR-UMOD/extracted/test/images"
)
DEFAULT_TEST_ANNOTATIONS = (
    Path(
        "/home/cumt/workspace/SLIP-RS/ATR-UMOD/vehicle_finetune/"
        "original_test_allclasses/annotations.json"
    ),
    Path(
        "/home/cumt/workspace/SLIP-RS/ATR-UMOD/vehicle_finetune/"
        "ood_freight_known_test/annotations.json"
    ),
    Path(
        "/home/cumt/workspace/SLIP-RS/ATR-UMOD/vehicle_finetune/"
        "ood_truck_known_test/annotations.json"
    ),
    Path(
        "/home/cumt/workspace/SLIP-RS/ATR-UMOD/vehicle_finetune/"
        "original_test/annotations.json"
    ),
    Path(
        "/home/cumt/workspace/SLIP-RS/ATR-UMOD/vehicle_finetune/"
        "merged_test/annotations.json"
    ),
)

RAW_DOMAIN_NAMES = ("car", "suv", "van", "truck", "bus")
DOMAIN_GROUP_MAP = (0, 0, 1, 2, 3)
GROUP_NAMES = ("car+suv", "van", "truck", "bus")

# Stage B explicitly pre-registers these three folds.  The car+suv fold is a
# feasibility record only and is not emitted by this builder.
FOLD_GROUP_IDS = {"van": 1, "truck": 2, "bus": 3}
FOLD_SOURCE_GROUP_IDS = {
    "van": (0, 2, 3),
    "truck": (0, 1, 3),
    "bus": (0, 1, 2),
}
FOLD_SOURCE_RAW_DOMAIN_IDS = {
    "van": (0, 1, 3, 4),
    "truck": (0, 1, 2, 4),
    "bus": (0, 1, 2, 3),
}

FREIGHT_NAMES = frozenset({"freight_car", "freight-car", "freight car"})


def sha256(path: Path) -> str:
    """Hash a file without loading the whole file into memory."""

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
    return _normal_name(value) in {"freight_car"}


def _valid_domain_id(annotation: Mapping[str, Any]) -> int | None:
    domain_id = _strict_int(annotation.get("domain_id"))
    if domain_id is None or not 0 <= domain_id < len(DOMAIN_GROUP_MAP):
        return None
    return domain_id


def _category_index(coco: Mapping[str, Any]) -> dict[int, str]:
    categories = coco.get("categories", [])
    if not isinstance(categories, list):
        return {}
    result: dict[int, str] = {}
    for category in categories:
        if not isinstance(category, Mapping):
            continue
        category_id = _strict_int(category.get("id"))
        name = category.get("name")
        if category_id is not None and isinstance(name, str):
            result[category_id] = name
    return result


def _image_index(coco: Mapping[str, Any]) -> tuple[dict[int, Mapping[str, Any]], list[str]]:
    images = coco.get("images")
    if not isinstance(images, list):
        raise ValueError("COCO payload must contain an images list")
    by_id: dict[int, Mapping[str, Any]] = {}
    errors: list[str] = []
    for index, image in enumerate(images):
        if not isinstance(image, Mapping):
            errors.append(f"images[{index}] is not a mapping")
            continue
        image_id = _strict_int(image.get("id"))
        if image_id is None:
            errors.append(f"images[{index}] has an invalid id")
            continue
        if image_id in by_id:
            errors.append(f"duplicate image id {image_id}")
        by_id[image_id] = image
    return by_id, errors


def _annotation_list(coco: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    annotations = coco.get("annotations")
    if not isinstance(annotations, list):
        raise ValueError("COCO payload must contain an annotations list")
    return [annotation for annotation in annotations
            if isinstance(annotation, Mapping)]


def _ordered_image_records(
    image_by_id: Mapping[int, Mapping[str, Any]], image_ids: Iterable[int]
) -> list[dict[str, Any]]:
    records = []
    for image_id in sorted(image_ids):
        image = image_by_id[image_id]
        records.append({"id": int(image_id), "file_name": _image_filename(image)})
    return records


def _group_image_ids(
    coco: Mapping[str, Any], image_by_id: Mapping[int, Mapping[str, Any]]
) -> dict[int, set[int]]:
    groups = {group_id: set() for group_id in range(len(GROUP_NAMES))}
    for annotation in _annotation_list(coco):
        image_id = _strict_int(annotation.get("image_id"))
        domain_id = _valid_domain_id(annotation)
        if image_id not in image_by_id or domain_id is None:
            continue
        groups[DOMAIN_GROUP_MAP[domain_id]].add(image_id)
    return groups


def _group_counts(
    coco: Mapping[str, Any], image_ids: set[int]
) -> tuple[dict[str, int], dict[str, int]]:
    gt_counts = {name: 0 for name in GROUP_NAMES}
    raw_counts = {name: 0 for name in RAW_DOMAIN_NAMES}
    for annotation in _annotation_list(coco):
        image_id = _strict_int(annotation.get("image_id"))
        domain_id = _valid_domain_id(annotation)
        if image_id not in image_ids or domain_id is None:
            continue
        raw_counts[RAW_DOMAIN_NAMES[domain_id]] += 1
        gt_counts[GROUP_NAMES[DOMAIN_GROUP_MAP[domain_id]]] += 1
    return gt_counts, raw_counts


def _freight_rows(
    coco: Mapping[str, Any], image_by_id: Mapping[int, Mapping[str, Any]] | None = None
) -> list[dict[str, Any]]:
    category_names = _category_index(coco)
    result: list[dict[str, Any]] = []
    for index, annotation in enumerate(_annotation_list(coco)):
        category_name = category_names.get(
            _strict_int(annotation.get("category_id")), "")
        fields = {
            key: annotation.get(key)
            for key in ("domain_name", "source_class", "orig_class", "class_name")
            if key in annotation
        }
        is_freight = (
            _is_freight(category_name)
            or any(_is_freight(value) for value in fields.values())
        )
        if not is_freight:
            continue
        result.append({
            "index": index,
            "annotation_id": annotation.get("id"),
            "image_id": annotation.get("image_id"),
            "category_name": category_name,
            "fields": fields,
            "domain_id": annotation.get("domain_id"),
        })
    return result


def _candidate_metadata(path: Path, payload: Mapping[str, Any]) -> dict[str, Any]:
    image_by_id, image_errors = _image_index(payload)
    annotations = _annotation_list(payload)
    freight = _freight_rows(payload, image_by_id)
    categories = payload.get("categories", [])
    category_names = [
        str(item.get("name")) for item in categories
        if isinstance(item, Mapping) and isinstance(item.get("name"), str)
    ] if isinstance(categories, list) else []
    domain_names = Counter()
    for annotation in annotations:
        for key in ("domain_name", "source_class", "orig_class"):
            value = annotation.get(key)
            if isinstance(value, str):
                domain_names[value] += 1
    metadata = payload.get("metadata")
    return {
        "path": str(path.resolve()),
        "exists": path.exists(),
        "sha256": sha256(path) if path.exists() else None,
        "image_count": len(image_by_id),
        "annotation_count": len(annotations),
        "category_names": sorted(set(category_names)),
        "freight_category_declared": any(_is_freight(name) for name in category_names),
        "domain_ids_schema": _jsonable(payload.get("domain_ids")),
        "domain_name_counts": dict(sorted(domain_names.items())),
        "freight_label_row_count": len(freight),
        "freight_image_count": len({row["image_id"] for row in freight}),
        "freight_examples": freight[:10],
        "image_record_errors": image_errors,
        "metadata": _jsonable(metadata) if isinstance(metadata, Mapping) else None,
    }


def _xml_source_audit(
    source_images: Mapping[int, Mapping[str, Any]], xml_label_dir: Path
) -> dict[str, Any]:
    """Inspect the complete class-bearing XML source without changing data."""

    xml_paths = sorted(xml_label_dir.glob("*.xml")) if xml_label_dir.exists() else []
    all_class_counts: Counter[str] = Counter()
    all_class_images: Counter[str] = Counter()
    retained_class_counts: Counter[str] = Counter()
    retained_class_images: Counter[str] = Counter()
    parse_errors: list[dict[str, str]] = []
    xml_stem_to_classes: dict[str, list[str]] = {}
    for xml_path in xml_paths:
        try:
            root = ET.parse(xml_path).getroot()
        except (ET.ParseError, OSError) as exc:
            parse_errors.append({
                "path": str(xml_path),
                "error": f"{type(exc).__name__}: {exc}",
            })
            continue
        classes = [
            str(node.text).strip()
            for node in root.findall("object/name")
            if node.text and node.text.strip()
        ]
        xml_stem_to_classes[xml_path.stem] = classes
        all_class_counts.update(classes)
        all_class_images.update(set(classes))

    retained_names = {
        _image_filename(image) for image in source_images.values()
        if _image_filename(image)
    }
    retained_stems = {
        Path(name).stem for name in retained_names
    }
    retained_xml_stems = sorted(retained_stems & set(xml_stem_to_classes))
    for stem in retained_xml_stems:
        classes = xml_stem_to_classes[stem]
        retained_class_counts.update(classes)
        retained_class_images.update(set(classes))
    freight_xml_stems = sorted(
        stem for stem, classes in xml_stem_to_classes.items()
        if any(_is_freight(value) for value in classes)
    )
    retained_freight_stems = sorted(
        stem for stem in retained_xml_stems
        if any(_is_freight(value) for value in xml_stem_to_classes[stem])
    )
    return {
        "path": str(xml_label_dir.resolve()),
        "exists": xml_label_dir.exists(),
        "xml_file_count": len(xml_paths),
        "parsed_xml_file_count": len(xml_stem_to_classes),
        "parse_error_count": len(parse_errors),
        "parse_error_examples": parse_errors[:10],
        "complete_source_class_box_counts": dict(sorted(all_class_counts.items())),
        "complete_source_class_image_counts": dict(sorted(all_class_images.items())),
        "primary_train_xml_stem_match_count": len(retained_xml_stems),
        "primary_train_class_box_counts": dict(sorted(retained_class_counts.items())),
        "primary_train_class_image_counts": dict(sorted(retained_class_images.items())),
        "complete_source_freight_box_count": int(all_class_counts.get("freight_car", 0)),
        "complete_source_freight_image_count": int(all_class_images.get("freight_car", 0)),
        "primary_train_freight_box_count": int(retained_class_counts.get("freight_car", 0)),
        "primary_train_freight_image_count": int(retained_class_images.get("freight_car", 0)),
        "complete_source_freight_stem_count": len(freight_xml_stems),
        "primary_train_freight_stem_count": len(retained_freight_stems),
        "primary_train_freight_examples": retained_freight_stems[:20],
        "freight_images_excluded_from_primary_train_by_stem": max(
            len(freight_xml_stems) - len(retained_freight_stems), 0
        ),
        "possible_freight_boxes_removed_while_image_retained": bool(
            retained_freight_stems
        ),
        "conclusion": (
            "No complete-source freight label occurs on a retained primary TRAIN image; "
            "freight-bearing images were excluded by the primary image selection."
            if not retained_freight_stems and xml_stem_to_classes
            else "The complete-source XML shows freight on at least one retained image; inspect before fitting."
            if retained_freight_stems
            else "Complete-source XML is unavailable or could not establish freight provenance."
        ),
    }


def _test_identity_audit(
    source_payload: Mapping[str, Any],
    candidate_paths: Sequence[Path],
    source_image_dir: Path | None,
    test_image_dir: Path | None,
) -> dict[str, Any]:
    source_images, source_errors = _image_index(source_payload)
    source_ids = set(source_images)
    source_names = {
        _image_filename(image) for image in source_images.values()
        if _image_filename(image)
    }
    candidates: list[dict[str, Any]] = []
    for raw_path in candidate_paths:
        path = Path(raw_path).resolve()
        record: dict[str, Any] = {
            "path": str(path),
            "exists": path.exists(),
        }
        if not path.exists():
            candidates.append(record)
            continue
        try:
            payload = json.loads(path.read_text())
            if not isinstance(payload, Mapping):
                raise ValueError("JSON root is not a mapping")
            image_by_id, errors = _image_index(payload)
            names = {
                _image_filename(image) for image in image_by_id.values()
                if _image_filename(image)
            }
            record.update({
                "sha256": sha256(path),
                "image_count": len(image_by_id),
                "image_record_errors": errors,
                "image_id_overlap_count": len(source_ids & set(image_by_id)),
                "filename_overlap_count": len(source_names & names),
                "image_id_overlap_examples": sorted(source_ids & set(image_by_id))[:20],
                "filename_overlap_examples": sorted(source_names & names)[:20],
                "identity_overlap_detected": bool(
                    source_ids & set(image_by_id) or source_names & names
                ),
                "freight_label_row_count": len(_freight_rows(payload, image_by_id)),
                "used_for_fitting": False,
            })
        except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
            record["read_error"] = f"{type(exc).__name__}: {exc}"
        candidates.append(record)

    train_files = (
        {path.name: path for path in source_image_dir.iterdir() if path.is_file()}
        if source_image_dir and source_image_dir.exists() else {}
    )
    test_files = (
        {path.name: path for path in test_image_dir.iterdir() if path.is_file()}
        if test_image_dir and test_image_dir.exists() else {}
    )
    physical: dict[str, Any] = {
        "train_image_directory": (
            str(source_image_dir.resolve()) if source_image_dir else None
        ),
        "test_image_directory": (
            str(test_image_dir.resolve()) if test_image_dir else None
        ),
        "exists": bool(train_files and test_files),
    }
    if test_files:
        physical_names = set(test_files)
        train_names = set(train_files)
        train_hashes: dict[str, list[str]] = defaultdict(list)
        test_hashes: dict[str, list[str]] = defaultdict(list)
        for name, path in train_files.items():
            train_hashes[sha256(path)].append(name)
        for name, path in test_files.items():
            test_hashes[sha256(path)].append(name)
        content_hash_overlap = set(train_hashes) & set(test_hashes)
        train_realpaths = {path.resolve() for path in train_files.values()}
        test_realpaths = {path.resolve() for path in test_files.values()}
        physical.update({
            "train_file_count": len(train_files),
            "test_file_count": len(test_files),
            "primary_train_filename_overlap_count": len(source_names & physical_names),
            "primary_train_filename_overlap_examples": sorted(
                source_names & physical_names
            )[:20],
            "all_physical_filename_overlap_count": len(train_names & physical_names),
            "all_physical_filename_overlap_examples": sorted(
                train_names & physical_names
            )[:20],
            "realpath_overlap_count": len(train_realpaths & test_realpaths),
            "content_sha256_overlap_count": len(content_hash_overlap),
            "content_sha256_overlap_examples": [
                {
                    "sha256": digest,
                    "train_names": sorted(train_hashes[digest])[:5],
                    "test_names": sorted(test_hashes[digest])[:5],
                }
                for digest in sorted(content_hash_overlap)[:20]
            ],
            "actual_content_identity_overlap_detected": bool(content_hash_overlap),
            "annotation_candidates_are_audit_only": True,
        })
    return {
        "primary_train_image_count": len(source_ids),
        "primary_train_image_record_errors": source_errors,
        "test_image_directory": physical,
        "candidates": candidates,
        "identity_overlap_must_be_reported": True,
        "test_annotations_used_for_fitting": False,
    }


def audit_source_provenance(
    source_annotation_path: Path = DEFAULT_SOURCE_ANNOTATION,
    *,
    xml_label_dir: Path | None = DEFAULT_XML_LABEL_DIR,
    source_image_dir: Path | None = DEFAULT_TRAIN_IMAGE_DIR,
    test_annotation_paths: Sequence[Path] = DEFAULT_TEST_ANNOTATIONS,
    test_image_dir: Path | None = DEFAULT_TEST_IMAGE_DIR,
) -> dict[str, Any]:
    """Audit freight provenance and TRAIN/TEST identity overlap.

    ``test_annotation_paths`` may be empty for a synthetic/unit-test payload.
    The return value is data-only and is safe to serialize as JSON.
    """

    source_annotation_path = Path(source_annotation_path).resolve()
    source_payload = json.loads(source_annotation_path.read_text())
    if not isinstance(source_payload, Mapping):
        raise ValueError("source annotation root must be a mapping")
    image_by_id, image_errors = _image_index(source_payload)
    annotations = _annotation_list(source_payload)
    freight_rows = _freight_rows(source_payload, image_by_id)
    category_names = sorted(_category_index(source_payload).values())
    source_domain_ids = source_payload.get("domain_ids")
    source_domain_name_counts = Counter()
    for annotation in annotations:
        for key in ("domain_name", "source_class", "orig_class"):
            value = annotation.get(key)
            if isinstance(value, str):
                source_domain_name_counts[value] += 1
    xml_audit = (
        _xml_source_audit(image_by_id, Path(xml_label_dir))
        if xml_label_dir is not None
        else {
            "exists": False,
            "conclusion": "Complete-source XML audit was not requested.",
        }
    )
    test_audit = _test_identity_audit(
        source_payload,
        [Path(path) for path in test_annotation_paths],
        Path(source_image_dir) if source_image_dir is not None else None,
        Path(test_image_dir) if test_image_dir is not None else None,
    )
    primary_freight_leak = bool(freight_rows)
    primary_freight_category_declared = any(
        _is_freight(name) for name in category_names
    )
    xml_retained_freight = bool(xml_audit.get("primary_train_freight_box_count", 0))
    return _jsonable({
        "source_annotation": {
            "path": str(source_annotation_path),
            "sha256": sha256(source_annotation_path),
            "image_count": len(image_by_id),
            "annotation_count": len(annotations),
            "category_names": category_names,
            "domain_ids_schema": source_domain_ids,
            "domain_name_counts": dict(sorted(source_domain_name_counts.items())),
            "image_record_errors": image_errors,
            "freight_label_row_count": len(freight_rows),
            "freight_category_declared": primary_freight_category_declared,
            "freight_image_count": len({row["image_id"] for row in freight_rows}),
            "freight_examples": freight_rows[:20],
        },
        "original_source_candidates": [
            _candidate_metadata(source_annotation_path, source_payload),
            *[
                _candidate_metadata(Path(path).resolve(), json.loads(Path(path).read_text()))
                for path in (
                    DEFAULT_SOURCE_ANNOTATION.parent / "annotations.json",
                    DEFAULT_SOURCE_ANNOTATION.parent / "ood_truck_known_train" / "annotations_dosl.json",
                )
                if Path(path).exists()
                and Path(path).resolve() != source_annotation_path
            ],
        ],
        "complete_source_xml": xml_audit,
        "train_test_identity_overlap": test_audit,
        "leakage_findings": {
            "freight_label_in_primary_train_json": primary_freight_leak,
            "freight_category_declared_in_primary_train_json": (
                primary_freight_category_declared
            ),
            "freight_label_on_primary_train_xml_image": xml_retained_freight,
            "possible_freight_boxes_removed_while_image_retained": bool(
                primary_freight_leak or xml_retained_freight
            ),
            "freight_source_traceable_to_complete_xml": bool(
                xml_audit.get("complete_source_freight_box_count", 0)
            ),
            "train_test_identity_overlap_present": any(
                candidate.get("identity_overlap_detected", False)
                for candidate in test_audit["candidates"]
            ),
            "actual_physical_content_identity_overlap_present": bool(
                test_audit["test_image_directory"].get(
                    "actual_content_identity_overlap_detected", False
                )
            ),
            "identity_overlap_is_reported_not_fixed": True,
            "test_annotations_used_for_fitting": False,
        },
        "protocol": {
            "raw_domain_names": list(RAW_DOMAIN_NAMES),
            "merge_map": list(DOMAIN_GROUP_MAP),
            "group_names": list(GROUP_NAMES),
            "freight_car_final_target_is_not_a_training_group": True,
        },
    })


def fold_spec(fold: str | int) -> dict[str, Any]:
    """Return immutable global/raw semantics for one approved fold."""

    if isinstance(fold, int):
        heldout_id = fold
        if heldout_id < 0 or heldout_id >= len(GROUP_NAMES):
            raise ValueError(f"unknown merged group id: {fold}")
        name = GROUP_NAMES[heldout_id]
    else:
        normalized = str(fold).strip().lower().replace("_", "+")
        if normalized in {"car+suv", "car/suv", "carsuv"}:
            raise ValueError("car+suv is feasibility-only and is not an emitted Stage B fold")
        name = normalized.replace("+", "") if normalized in {"van", "truck", "bus"} else normalized
        if name not in FOLD_GROUP_IDS:
            raise ValueError(f"approved emitted folds are van, truck, bus; got {fold!r}")
        heldout_id = FOLD_GROUP_IDS[name]
    return {
        "name": name,
        "heldout_group_id": int(heldout_id),
        "heldout_group": GROUP_NAMES[heldout_id],
        "source_merged_group_ids": list(FOLD_SOURCE_GROUP_IDS[name]),
        "heldout_raw_domain_ids": [
            raw_id for raw_id, group_id in enumerate(DOMAIN_GROUP_MAP)
            if group_id == heldout_id
        ],
        "source_raw_domain_ids": list(FOLD_SOURCE_RAW_DOMAIN_IDS[name]),
        "raw_domain_names": list(RAW_DOMAIN_NAMES),
        "merge_map": list(DOMAIN_GROUP_MAP),
        "group_names": list(GROUP_NAMES),
    }


def _validate_split_input(coco: Mapping[str, Any]) -> tuple[
    dict[int, Mapping[str, Any]], list[Mapping[str, Any]], list[str]
]:
    image_by_id, image_errors = _image_index(coco)
    annotations = _annotation_list(coco)
    errors = list(image_errors)
    for index, annotation in enumerate(annotations):
        image_id = _strict_int(annotation.get("image_id"))
        if image_id is None:
            errors.append(f"annotations[{index}] has an invalid image_id")
        elif image_id not in image_by_id:
            errors.append(
                f"annotations[{index}] references unknown image id {image_id}"
            )
    return image_by_id, annotations, errors


def validate_fold_annotation(
    coco: Mapping[str, Any], fold: str | int
) -> dict[str, Any]:
    """Validate a fold TRAIN annotation against global held-out semantics."""

    spec = fold_spec(fold)
    image_by_id, annotations, structural_errors = _validate_split_input(coco)
    all_ids = set(image_by_id)
    group_images = _group_image_ids(coco, image_by_id)
    heldout_rows: list[dict[str, Any]] = []
    invalid_domain_rows: list[int] = []
    freight_rows = _freight_rows(coco, image_by_id)
    for index, annotation in enumerate(annotations):
        domain_id = _valid_domain_id(annotation)
        if domain_id is None:
            invalid_domain_rows.append(index)
            continue
        if DOMAIN_GROUP_MAP[domain_id] == spec["heldout_group_id"]:
            heldout_rows.append({
                "index": index,
                "annotation_id": annotation.get("id"),
                "image_id": annotation.get("image_id"),
                "domain_id": domain_id,
            })
    gt_counts, raw_counts = _group_counts(coco, all_ids)
    return {
        "fold": spec,
        "image_count": len(all_ids),
        "annotation_count": len(annotations),
        "group_image_counts": {
            GROUP_NAMES[group_id]: len(group_images[group_id])
            for group_id in range(len(GROUP_NAMES))
        },
        "group_gt_counts": gt_counts,
        "raw_domain_gt_counts": raw_counts,
        "heldout_group_box_count": len(heldout_rows),
        "heldout_group_box_examples": heldout_rows[:20],
        "invalid_domain_count": len(invalid_domain_rows),
        "invalid_domain_examples": invalid_domain_rows[:20],
        "freight_label_row_count": len(freight_rows),
        "structural_errors": structural_errors,
        "checks": {
            "structurally_valid": not structural_errors,
            "heldout_group_absent_from_train": not heldout_rows,
            "only_approved_source_merged_groups_present": (
                set(group_id for group_id, ids in group_images.items() if ids)
                <= set(spec["source_merged_group_ids"])
            ),
            "freight_not_used_as_source_group": not freight_rows,
        },
    }


def split_whole_images(
    coco: Mapping[str, Any], fold: str | int
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Return ``(train_payload, heldout_payload, split_audit)``.

    The returned payloads are deep copies with only ``images`` and
    ``annotations`` filtered by image identity.  Every original top-level and
    record field/value is retained.  ``source_class`` and ``orig_class`` are
    added only when absent, as deterministic evaluator metadata derived from
    the unchanged raw ``domain_id``.
    """

    spec = fold_spec(fold)
    image_by_id, annotations, structural_errors = _validate_split_input(coco)
    if structural_errors:
        raise ValueError("cannot split structurally invalid COCO data: "
                         + "; ".join(structural_errors[:5]))
    all_ids = set(image_by_id)
    group_images = _group_image_ids(coco, image_by_id)
    heldout_ids = set(group_images[spec["heldout_group_id"]])
    train_ids = all_ids - heldout_ids
    train = deepcopy(dict(coco))
    heldout = deepcopy(dict(coco))
    train["images"] = [
        deepcopy(image) for image in coco["images"]
        if _strict_int(image.get("id")) in train_ids
    ]
    heldout["images"] = [
        deepcopy(image) for image in coco["images"]
        if _strict_int(image.get("id")) in heldout_ids
    ]
    train["annotations"] = [
        deepcopy(annotation) for annotation in coco["annotations"]
        if _strict_int(annotation.get("image_id")) in train_ids
    ]
    heldout["annotations"] = [
        deepcopy(annotation) for annotation in coco["annotations"]
        if _strict_int(annotation.get("image_id")) in heldout_ids
    ]
    for annotation in train["annotations"] + heldout["annotations"]:
        domain_id = _valid_domain_id(annotation)
        if domain_id is None:
            continue
        source_name = RAW_DOMAIN_NAMES[domain_id]
        annotation.setdefault("source_class", source_name)
        annotation.setdefault("orig_class", source_name)
    train_names = {
        _image_filename(image) for image in train["images"]
        if _image_filename(image)
    }
    heldout_names = {
        _image_filename(image) for image in heldout["images"]
        if _image_filename(image)
    }
    train_check = validate_fold_annotation(train, spec["name"])
    heldout_group_rows = [
        annotation for annotation in heldout["annotations"]
        if _valid_domain_id(annotation) is not None
        and DOMAIN_GROUP_MAP[_valid_domain_id(annotation)] == spec["heldout_group_id"]
    ]
    source_heldout_group_rows = [
        annotation for annotation in annotations
        if _valid_domain_id(annotation) is not None
        and DOMAIN_GROUP_MAP[_valid_domain_id(annotation)] == spec["heldout_group_id"]
    ]
    source_annotation_ids = {
        annotation.get("id") for annotation in annotations
    }
    output_annotation_ids = {
        annotation.get("id")
        for annotation in train["annotations"] + heldout["annotations"]
    }
    # Do not use ``annotation in source_annotations`` here: list membership
    # makes the otherwise linear conservation check quadratic on ATR-UMOD's
    # 53k rows.  Canonical JSON preserves every source field while remaining
    # hashable and linear.
    derived_fields = {"source_class", "orig_class"}
    source_annotation_values_without_derived = {
        json.dumps(
            {key: value for key, value in annotation.items()
             if key not in derived_fields},
            sort_keys=True,
            ensure_ascii=False,
        )
        for annotation in annotations
    }
    output_annotation_values = {
        json.dumps(
            {key: value for key, value in annotation.items()
             if key not in derived_fields},
            sort_keys=True,
            ensure_ascii=False,
        )
        for annotation in train["annotations"] + heldout["annotations"]
    }
    split_audit = {
        "fold": spec,
        "source_image_ids": sorted(all_ids),
        "heldout_image_ids": sorted(heldout_ids),
        "train_image_ids": sorted(train_ids),
        "source_filenames": sorted(
            _image_filename(image) for image in image_by_id.values()
            if _image_filename(image)
        ),
        "heldout_filenames": sorted(heldout_names),
        "train_filenames": sorted(train_names),
        "counts": {
            "source_images": len(all_ids),
            "train_images": len(train_ids),
            "heldout_images": len(heldout_ids),
            "source_annotations": len(annotations),
            "train_annotations": len(train["annotations"]),
            "heldout_annotations": len(heldout["annotations"]),
            "heldout_group_annotations": len(heldout_group_rows),
        },
        "train_group_validation": train_check,
        "checks": {
            "whole_image_exclusion": True,
            "train_heldout_image_id_overlap_count": len(train_ids & heldout_ids),
            "train_heldout_filename_overlap_count": len(train_names & heldout_names),
            "no_train_heldout_image_id_overlap": not (train_ids & heldout_ids),
            "no_train_heldout_filename_overlap": not (train_names & heldout_names),
            "all_source_images_conserved": len(train_ids | heldout_ids) == len(all_ids),
            "all_annotations_conserved": (
                source_annotation_ids == output_annotation_ids
                and source_annotation_values_without_derived == output_annotation_values
                and len(train["annotations"]) + len(heldout["annotations"]) == len(annotations)
            ),
            "heldout_group_absent_from_train": not train_check["heldout_group_box_count"],
            "heldout_group_boxes_kept_on_heldout_side": (
                len(heldout_group_rows) == len(source_heldout_group_rows)
            ),
            "top_level_keys_preserved": set(train) == set(coco) == set(heldout),
            "record_fields_not_rewritten": (
                source_annotation_values_without_derived == output_annotation_values
            ),
            "derived_eval_metadata_present": all(
                annotation.get("source_class") == annotation.get("domain_name")
                and annotation.get("orig_class") == annotation.get("domain_name")
                for annotation in train["annotations"] + heldout["annotations"]
                if _valid_domain_id(annotation) is not None
                and isinstance(annotation.get("domain_name"), str)
            ),
        },
        "derived_eval_metadata": {
            "fields": ["source_class", "orig_class"],
            "source": "raw domain_id mapped through fixed global raw domain names",
            "original_fields_preserved": True,
        },
    }
    return train, heldout, _jsonable(split_audit)


def _write_json_nonoverwriting(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return sha256(path)


def _source_record_lists(coco: Mapping[str, Any]) -> tuple[list[int], list[str]]:
    image_by_id, errors = _image_index(coco)
    if errors:
        raise ValueError("invalid image records: " + "; ".join(errors[:5]))
    return (
        sorted(image_by_id),
        sorted(_image_filename(image) for image in image_by_id.values()
               if _image_filename(image)),
    )


def build_folds(
    source_annotation_path: Path = DEFAULT_SOURCE_ANNOTATION,
    *,
    output_root: Path,
    xml_label_dir: Path | None = DEFAULT_XML_LABEL_DIR,
    source_image_dir: Path | None = DEFAULT_TRAIN_IMAGE_DIR,
    test_annotation_paths: Sequence[Path] = DEFAULT_TEST_ANNOTATIONS,
    test_image_dir: Path | None = DEFAULT_TEST_IMAGE_DIR,
    folds: Sequence[str] = ("van", "truck", "bus"),
) -> dict[str, Any]:
    """Audit and write independent fold JSONs plus one manifest/report."""

    source_annotation_path = Path(source_annotation_path).resolve()
    output_root = Path(output_root).resolve()
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite existing output root {output_root}")
    payload = json.loads(source_annotation_path.read_text())
    if not isinstance(payload, Mapping):
        raise ValueError("source annotation root must be a mapping")
    image_by_id, annotations, errors = _validate_split_input(payload)
    if errors:
        raise ValueError("source annotation is structurally invalid: "
                         + "; ".join(errors[:5]))
    requested_specs = [fold_spec(name) for name in folds]
    if len({spec["name"] for spec in requested_specs}) != len(requested_specs):
        raise ValueError("folds must be unique")
    source_ids, source_names = _source_record_lists(payload)
    source_hash = sha256(source_annotation_path)
    provenance_audit = audit_source_provenance(
        source_annotation_path,
        xml_label_dir=xml_label_dir,
        source_image_dir=source_image_dir,
        test_annotation_paths=test_annotation_paths,
        test_image_dir=test_image_dir,
    )
    leakage = provenance_audit["leakage_findings"]
    if (
        leakage["freight_label_in_primary_train_json"]
        or leakage["freight_category_declared_in_primary_train_json"]
        or leakage["freight_label_on_primary_train_xml_image"]
    ):
        raise ValueError(
            "freight_car provenance leak detected in primary TRAIN; "
            "inspect audit_source_provenance() and refuse to build a source-only fold"
        )
    manifest: dict[str, Any] = {
        "schema": "ood450_loo_data_manifest_v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "command": " ".join(sys.argv),
        "tool": str(Path(__file__).resolve()),
        "tool_sha256": sha256(Path(__file__).resolve()),
        "source": {
            "annotation_path": str(source_annotation_path),
            "annotation_sha256": source_hash,
            "image_count": len(image_by_id),
            "annotation_count": len(annotations),
            "image_ids": source_ids,
            "file_names": source_names,
            "top_level_keys": sorted(payload.keys()),
            "category_names": sorted(_category_index(payload).values()),
            "annotation_field_names": sorted({
                key for annotation in annotations for key in annotation
            }),
            "raw_domain_names": list(RAW_DOMAIN_NAMES),
            "raw_domain_map": list(DOMAIN_GROUP_MAP),
            "merged_group_names": list(GROUP_NAMES),
        },
        "protocol": {
            "construction": "whole-image leave-group-out",
            "emitted_folds": [spec["name"] for spec in requested_specs],
            "heldout_image_is_removed_in_entirety": True,
            "never_erase_boxes": True,
            "test_annotations_used_for_fitting": False,
            "test_annotations_read_for_identity_audit": True,
            "freight_car_final_target_excluded_from_all_fold_source_statistics": True,
        },
        "provenance_audit": provenance_audit,
        "folds": {},
    }
    for spec in requested_specs:
        train, heldout, split_audit = split_whole_images(payload, spec["name"])
        fold_root = output_root / spec["name"]
        train_path = fold_root / "train_annotations.json"
        heldout_path = fold_root / "heldout_annotations.json"
        train_hash = _write_json_nonoverwriting(train_path, train)
        heldout_hash = _write_json_nonoverwriting(heldout_path, heldout)
        fold_manifest = dict(split_audit)
        fold_manifest.update({
            "source_annotation": {
                "path": str(source_annotation_path),
                "sha256": source_hash,
            },
            "outputs": {
                "train_annotation": {
                    "path": str(train_path),
                    "sha256": train_hash,
                },
                "heldout_annotation": {
                    "path": str(heldout_path),
                    "sha256": heldout_hash,
                },
            },
            "global_group_ids": {
                "heldout_merged_group_id": spec["heldout_group_id"],
                "heldout_group": spec["heldout_group"],
                "source_merged_group_ids": spec["source_merged_group_ids"],
                "heldout_raw_domain_ids": spec["heldout_raw_domain_ids"],
                "source_raw_domain_ids": spec["source_raw_domain_ids"],
                "raw_domain_names": spec["raw_domain_names"],
                "merge_map": spec["merge_map"],
            },
            "source_class_fields": {
                "raw_domain_id_preserved": True,
                "preserved_fields": sorted({
                    key for annotation in annotations for key in annotation
                    if key in {"domain_id", "domain_name", "source_class", "orig_class"}
                }),
                "source_class_or_orig_class_added": True,
                "derived_fields": ["source_class", "orig_class"],
                "reason": "derived evaluator metadata; raw domain_id/domain_name and all original fields are preserved",
            },
            "checks": {
                **split_audit["checks"],
                "source_sha256_matches_manifest": source_hash == sha256(source_annotation_path),
                "train_output_sha256_matches_manifest": train_hash == sha256(train_path),
                "heldout_output_sha256_matches_manifest": heldout_hash == sha256(heldout_path),
            },
        })
        manifest["folds"][spec["name"]] = fold_manifest
    manifest_path = output_root / "manifest.json"
    manifest_hash = _write_json_nonoverwriting(manifest_path, manifest)
    manifest["manifest"] = {
        "path": str(manifest_path),
        "sha256": manifest_hash,
    }
    # The manifest hash is intentionally kept outside the self-hashed JSON;
    # rewriting it would make the recorded hash stale and violate the
    # non-overwrite contract.  ``manifest.json`` itself remains authoritative.
    return _jsonable(manifest)


def render_markdown(manifest: Mapping[str, Any]) -> str:
    """Render a compact human-readable report from a generated manifest."""

    source = manifest["source"]
    audit = manifest["provenance_audit"]
    leakage = audit["leakage_findings"]
    lines = [
        "# OOD-450 TRAIN whole-image LOO data build",
        "",
        f"- Generated: `{manifest['generated_at']}`",
        f"- Source annotation: `{source['annotation_path']}`",
        f"- Source SHA256: `{source['annotation_sha256']}`",
        "- Scope: source audit and CPU-only whole-image split construction; no GPU, fitting, or TEST-label fitting.",
        "",
        "## Fixed semantics",
        "",
        f"- Raw domains: `{source['raw_domain_names']}`",
        f"- Raw-to-merged map: `{source['raw_domain_map']}`",
        f"- Merged groups: `{source['merged_group_names']}`",
        "- Every image containing the held-out group is removed in full; all annotations on it remain held out.",
        "",
        "## Fold outputs",
        "",
        "| Fold | Train images | Held-out images | Train GT | Held-out GT | ID overlap | Filename overlap |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, fold in manifest["folds"].items():
        counts = fold["counts"]
        checks = fold["checks"]
        lines.append(
            f"| {name} | {counts['train_images']} | {counts['heldout_images']} | "
            f"{counts['train_annotations']} | {counts['heldout_annotations']} | "
            f"{checks['train_heldout_image_id_overlap_count']} | "
            f"{checks['train_heldout_filename_overlap_count']} |"
        )
    lines += [
        "",
        "## Freight provenance",
        "",
        f"- Primary TRAIN JSON freight rows: **{audit['source_annotation']['freight_label_row_count']}**.",
        f"- Complete TRAIN XML freight boxes: **{audit['complete_source_xml'].get('complete_source_freight_box_count', 'unknown')}** across **{audit['complete_source_xml'].get('complete_source_freight_image_count', 'unknown')}** images.",
        f"- Freight boxes on retained primary TRAIN images: **{audit['complete_source_xml'].get('primary_train_freight_box_count', 'unknown')}**.",
        f"- Possible freight deletion while retaining an image: **{leakage['possible_freight_boxes_removed_while_image_retained']}**.",
        f"- Trace conclusion: {audit['complete_source_xml'].get('conclusion', '')}",
        "",
        "## TRAIN/TEST identity audit",
        "",
        "TEST annotation candidates were read only for identity/provenance overlap and were not used for fitting.",
        "",
        "| Candidate | Image-ID overlap | Filename overlap | Freight rows |",
        "|---|---:|---:|---:|",
    ]
    for candidate in audit["train_test_identity_overlap"]["candidates"]:
        lines.append(
            f"| `{candidate['path']}` | {candidate.get('image_id_overlap_count', 'n/a')} | "
            f"{candidate.get('filename_overlap_count', 'n/a')} | "
            f"{candidate.get('freight_label_row_count', 'n/a')} |"
        )
    lines += [
        "",
        f"Physical image content SHA256 overlap: **{audit['train_test_identity_overlap']['test_image_directory'].get('content_sha256_overlap_count', 'unknown')}**; realpath overlap: **{audit['train_test_identity_overlap']['test_image_directory'].get('realpath_overlap_count', 'unknown')}**.",
        "Annotation ID/filename collisions are reported as provenance findings, not treated as proof of pixel identity. They do not alter the source split and do not authorize TEST use for fitting.",
        "",
    ]
    return "\n".join(lines)


def _default_output_root() -> Path:
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    return ROOT / "dataset_stats" / f"ood450_loo_data_{stamp}"


def _write_text_nonoverwriting(path: Path, value: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(value)
    return sha256(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-annotation", type=Path,
                        default=DEFAULT_SOURCE_ANNOTATION)
    parser.add_argument("--xml-label-dir", type=Path,
                        default=DEFAULT_XML_LABEL_DIR)
    parser.add_argument("--source-image-dir", type=Path,
                        default=DEFAULT_TRAIN_IMAGE_DIR)
    parser.add_argument("--test-image-dir", type=Path,
                        default=DEFAULT_TEST_IMAGE_DIR)
    parser.add_argument("--test-annotation", type=Path, action="append",
                        dest="test_annotations", default=None,
                        help="Repeat to override the default TEST audit candidates.")
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--fold", action="append", choices=tuple(FOLD_GROUP_IDS),
                        dest="folds", default=None,
                        help="Repeat for an explicit emitted fold set.")
    args = parser.parse_args(argv)
    output_root = args.output_root or _default_output_root()
    test_annotations = args.test_annotations
    if test_annotations is None:
        test_annotations = list(DEFAULT_TEST_ANNOTATIONS)
    manifest = build_folds(
        args.source_annotation,
        output_root=output_root,
        xml_label_dir=args.xml_label_dir,
        source_image_dir=args.source_image_dir,
        test_annotation_paths=test_annotations,
        test_image_dir=args.test_image_dir,
        folds=args.folds or ("van", "truck", "bus"),
    )
    report_path = Path(output_root).resolve() / "report.md"
    _write_json_nonoverwriting(report_path.with_suffix(".json"), manifest)
    _write_text_nonoverwriting(report_path, render_markdown(manifest))
    print(json.dumps({
        "manifest": str((Path(output_root).resolve() / "manifest.json")),
        "report": str(report_path),
        "folds": {
            name: fold["counts"] for name, fold in manifest["folds"].items()
        },
        "freight_primary_train_rows": manifest["provenance_audit"][
            "source_annotation"]["freight_label_row_count"],
        "test_identity_overlap_reported": manifest["provenance_audit"][
            "leakage_findings"]["train_test_identity_overlap_present"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


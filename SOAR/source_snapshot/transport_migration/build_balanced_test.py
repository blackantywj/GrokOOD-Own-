#!/usr/bin/env python3
"""Build a deterministic, image-level 50/50 seen/unseen COCO test subset."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


def load_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def dump_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3407)
    args = parser.parse_args()

    annotation_path = args.dataset_root / "annotations" / "test.json"
    data = load_json(annotation_path)
    groups = load_json(args.dataset_root / "evaluation_groups.json")
    seen_ids = set(groups["seen_leaf_category_ids"])
    unseen_ids = set(groups["unseen_leaf_category_ids"])
    if seen_ids & unseen_ids:
        raise ValueError("Seen and unseen category IDs overlap")

    image_labels = defaultdict(lambda: {"seen": False, "unseen": False})
    for ann in data["annotations"]:
        fine_id = ann.get("level2_category_id")
        if fine_id in seen_ids:
            image_labels[ann["image_id"]]["seen"] = True
        elif fine_id in unseen_ids:
            image_labels[ann["image_id"]]["unseen"] = True

    image_by_id = {image["id"]: image for image in data["images"]}
    seen_only, unseen_only, mixed, unlabeled = [], [], [], []
    for image_id in image_by_id:
        labels = image_labels[image_id]
        if labels["seen"] and labels["unseen"]:
            mixed.append(image_id)
        elif labels["seen"]:
            seen_only.append(image_id)
        elif labels["unseen"]:
            unseen_only.append(image_id)
        else:
            unlabeled.append(image_id)

    # Assign mixed-label images to the unseen stratum, which is the minority.
    # This maximizes the disjoint 50/50 sample without duplicating images.
    unseen_stratum = unseen_only + mixed
    sample_count = min(len(seen_only), len(unseen_stratum))
    if not sample_count:
        raise ValueError("Cannot form both seen-only and unseen-only strata")
    rng = random.Random(args.seed)
    selected_seen = sorted(rng.sample(seen_only, sample_count))
    selected_unseen = sorted(rng.sample(unseen_stratum, sample_count))
    selected_ids = set(selected_seen) | set(selected_unseen)
    selected_images = [image for image in data["images"] if image["id"] in selected_ids]
    selected_annotations = [
        ann for ann in data["annotations"] if ann["image_id"] in selected_ids
    ]
    output_data = dict(data)
    output_data["images"] = selected_images
    output_data["annotations"] = selected_annotations
    dump_json(args.output, output_data)

    annotations_by_image = defaultdict(list)
    for ann in selected_annotations:
        annotations_by_image[ann["image_id"]].append(ann)

    def annotation_summary(image_ids):
        counts = Counter()
        for image_id in image_ids:
            for ann in annotations_by_image[image_id]:
                fine_id = ann.get("level2_category_id")
                if fine_id in seen_ids:
                    counts["seen"] += 1
                elif fine_id in unseen_ids:
                    counts["unseen"] += 1
                else:
                    counts["other_or_missing"] += 1
        return dict(counts)

    audit = {
        "source_annotations": str(annotation_path),
        "output_test_set": str(args.output),
        "seed": args.seed,
        "sampling_unit": "image",
        "label_field": "level2_category_id",
        "stratum_policy": (
            "Mutually exclusive image strata based on level2_category_id. "
            "Seen-only images form the seen stratum; unseen-only and mixed-label "
            "images form the unseen stratum. Mixed images are assigned once to "
            "the unseen stratum. All annotations for selected images are retained."
        ),
        "source_image_counts": {
            "total": len(data["images"]),
            "seen_only": len(seen_only),
            "unseen_only": len(unseen_only),
            "both_seen_and_unseen_assigned_to_unseen_stratum": len(mixed),
            "neither_or_missing_fine_label": len(unlabeled),
        },
        "selected_image_counts": {
            "total": len(selected_images),
            "seen_stratum": len(selected_seen),
            "unseen_stratum": len(selected_unseen),
            "seen_fraction": len(selected_seen) / len(selected_images),
            "unseen_fraction": len(selected_unseen) / len(selected_images),
        },
        "selected_annotation_counts": {
            "total": len(selected_annotations),
            "seen_stratum": annotation_summary(selected_seen),
            "unseen_stratum": annotation_summary(selected_unseen),
        },
        "selected_image_ids": {
            "seen_stratum": selected_seen,
            "unseen_stratum": selected_unseen,
        },
    }
    dump_json(args.audit, audit)

    # Reload the artifact to verify exact balance and annotation preservation.
    written = load_json(args.output)
    if len(written["images"]) != 2 * sample_count:
        raise AssertionError("Output image count does not match the balanced sample")
    if len({image["id"] for image in written["images"]}) != len(written["images"]):
        raise AssertionError("Duplicate image IDs in output")
    expected_annotations = [ann for ann in data["annotations"] if ann["image_id"] in selected_ids]
    if written["annotations"] != expected_annotations:
        raise AssertionError("Selected image annotations were not preserved exactly")
    print(json.dumps({
        "output": str(args.output),
        "audit": str(args.audit),
        "images": len(written["images"]),
        "annotations": len(written["annotations"]),
        "seen_images": len(selected_seen),
        "unseen_images": len(selected_unseen),
    }, indent=2))


if __name__ == "__main__":
    main()

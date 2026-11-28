"""Prepare deterministic 10% train and 500-image unseen-containing test sets."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
DATA = Path("/storage/disk1/ywj/data/transport_open_set/transport_open_set")
OUT = ASSETS / "hbb_benchmark_10pct_seed3407"
SEED = 3407
TRAIN_FRACTION = 0.10
TEST_IMAGES = 500


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train_path = ASSETS / "train.json"
    test_path = ASSETS / "test.json"
    train = json.loads(train_path.read_text())
    test = json.loads(test_path.read_text())
    groups = json.loads((DATA / "evaluation_groups.json").read_text())
    unseen = set(groups["unseen_leaf_category_ids"])

    rng = random.Random(SEED)
    selected_train = sorted(rng.sample(train["images"], round(len(train["images"]) * TRAIN_FRACTION)), key=lambda x: x["id"])
    selected_train_ids = {image["id"] for image in selected_train}
    train_subset = {
        **train,
        "images": selected_train,
        "annotations": [ann for ann in train["annotations"] if ann["image_id"] in selected_train_ids],
    }

    anns_by_image = {image["id"]: [] for image in test["images"]}
    for ann in test["annotations"]:
        anns_by_image.setdefault(ann["image_id"], []).append(ann)
    eligible = [image for image in test["images"] if any(ann.get("level2_category_id") in unseen for ann in anns_by_image[image["id"]])]
    if len(eligible) < TEST_IMAGES:
        raise RuntimeError(f"Only {len(eligible)} unseen-containing test images are available")
    selected_test = sorted(rng.sample(eligible, TEST_IMAGES), key=lambda x: x["id"])
    selected_test_ids = {image["id"] for image in selected_test}
    test_subset = {
        **test,
        "images": selected_test,
        "annotations": [ann for ann in test["annotations"] if ann["image_id"] in selected_test_ids],
    }

    train_out, test_out = OUT / "train_10pct.json", OUT / "test_unseen500.json"
    write_json(train_out, train_subset)
    write_json(test_out, test_subset)
    target_counts = Counter(
        ann["category_id"] for ann in test_subset["annotations"]
        if ann.get("level2_category_id") in unseen and not ann.get("iscrowd", 0)
    )
    unseen_image_counts = Counter(
        ann["category_id"] for ann in test_subset["annotations"]
        if ann.get("level2_category_id") in unseen
    )
    audit = {
        "seed": SEED,
        "sampling": "uniform random without replacement; train 10% of train images; test sampled from images containing >=1 unseen leaf target",
        "train_source": str(train_path),
        "test_source": str(test_path),
        "train_source_sha256": sha256(train_path),
        "test_source_sha256": sha256(test_path),
        "train_images": len(selected_train),
        "train_boxes": len(train_subset["annotations"]),
        "train_sha256": sha256(train_out),
        "test_eligible_images": len(eligible),
        "test_images": len(selected_test),
        "test_annotations_all": len(test_subset["annotations"]),
        "test_target_unseen_boxes_by_major_id": dict(sorted(target_counts.items())),
        "test_target_unseen_boxes": sum(target_counts.values()),
        "test_target_unseen_images_by_major_id": dict(sorted(unseen_image_counts.items())),
        "test_sha256": sha256(test_out),
        "test_image_ids": sorted(selected_test_ids),
        "unseen_leaf_category_ids": sorted(unseen),
        "evaluation": "Use transport_migration.evaluate.evaluate_id_ood_subsets.evaluate_model; OOD is unseen-only GT, other GT ignored at ordinary IoU.",
        "image_root_train": str(DATA / "train" / "images"),
        "image_root_test": str(DATA / "test" / "images"),
    }
    write_json(OUT / "audit.json", audit)
    print(json.dumps({key: value for key, value in audit.items() if key != "test_image_ids"}, indent=2))


if __name__ == "__main__":
    main()

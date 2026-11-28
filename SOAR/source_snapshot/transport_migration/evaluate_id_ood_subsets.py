#!/usr/bin/env python3
"""Evaluate strict image-level ID and OOD subsets from cached predictions.

ID is the seen-only image stratum and scores seen fine-label targets.
OOD is the unseen-containing image stratum and scores unseen fine-label targets.
Non-target annotations are ignored with ordinary IoU, matching evaluate.py.
"""

import argparse
import copy
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

DATA = Path("/storage/disk1/ywj/data/transport_open_set/transport_open_set")


class GroupEval(COCOeval):
    def _prepare(self):
        super()._prepare()
        for rows in self._gts.values():
            for gt in rows:
                gt["ignore"] = bool(gt.get("iscrowd", 0) or gt.get("group_ignore", False))


def average(values):
    values = np.asarray(values)
    return float(values[values >= 0].mean()) if np.any(values >= 0) else None


def load_protocol(annotation_path):
    dataset = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    groups = json.loads((DATA / "evaluation_groups.json").read_text(encoding="utf-8"))
    seen = set(groups["seen_leaf_category_ids"])
    unseen = set(groups["unseen_leaf_category_ids"])
    by_image = {image["id"]: [] for image in dataset["images"]}
    for ann in dataset["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)
    strata = {"ID": [], "OOD": []}
    for image in dataset["images"]:
        labels = {ann.get("level2_category_id") for ann in by_image[image["id"]]}
        labels.discard(None)
        if labels & unseen:
            strata["OOD"].append(image["id"])
        elif labels & seen:
            strata["ID"].append(image["id"])
    return dataset, seen, unseen, strata, by_image


def evaluate_model(predictions, annotation_path, output_path):
    dataset, seen, unseen, strata, by_image = load_protocol(annotation_path)
    image_index = {image["id"]: i for i, image in enumerate(dataset["images"])}
    assert len(predictions) == len(dataset['images'])
    assert not (set(strata['ID']) & set(strata['OOD']))
    report = {
        "protocol": "Strict image-level ID/OOD. ID=seen-only images and seen targets; "
        "OOD=unseen-containing images and unseen targets. Non-target GT ignored.",
        "annotation": str(annotation_path),
        "image_counts": {key: len(value) for key, value in strata.items()},
        "groups": {},
    }
    for split, image_ids in strata.items():
        image_ids = set(image_ids)
        target_labels = seen if split == "ID" else unseen
        split_rows = {}
        for ci, name in enumerate(("vehicle", "ship", "plane"), 1):
            truth = [
                ann for ann in dataset["annotations"]
                if ann["image_id"] in image_ids
                and ann["category_id"] == ci
            ]
            target_truth = [
                ann for ann in truth
                if ann.get("level2_category_id") in target_labels
            ]
            detections = []
            for image_id in image_ids:
                pred = predictions[image_index[image_id]]
                for x1, y1, x2, y2, score in pred[ci - 1]:
                    detections.append({
                        "image_id": image_id,
                        "category_id": ci,
                        "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        "score": float(score),
                    })
            gt = COCO()
            gt.dataset = {
                "images": [image for image in dataset["images"] if image["id"] in image_ids],
                "categories": [dataset["categories"][ci - 1]],
                "annotations": copy.deepcopy(truth),
                "info": {},
            }
            gt.createIndex()
            dt = gt.loadRes(detections) if detections else COCO()
            if not detections:
                dt.dataset = {"images": gt.dataset["images"], "categories": gt.dataset["categories"], "annotations": []}
                dt.createIndex()
            for ann in gt.dataset["annotations"]:
                ann["group_ignore"] = ann.get('level2_category_id') not in target_labels
            count = sum(not ann.get("iscrowd", 0) for ann in target_truth)
            if not count:
                split_rows[name] = {"gt": 0, "AP": None, "AP50": None, "AP75": None, "AR": None}
                continue
            ev = GroupEval(gt, dt, "bbox")
            ev.params.catIds = [ci]
            ev.params.areaRng = [[0, 1e10]]
            ev.params.areaRngLbl = ["all"]
            ev.params.maxDets = [1500]
            ev.evaluate()
            ev.accumulate()
            precision = ev.eval["precision"][:, :, 0, 0, 0]
            recall = ev.eval["recall"][:, 0, 0, 0]
            split_rows[name] = {
                "gt": int(count),
                "AP": average(precision),
                "AP50": average(precision[0]),
                "AP75": average(precision[5]),
                "AR": average(recall),
                "recall50": average(recall[:1]),
                "AP_by_IoU": [average(p) for p in precision],
                "precision50": precision[0].tolist(),
                "precision75": precision[5].tolist(),
            }
        split_rows["macro"] = {
            key: float(np.mean([row[key] for name, row in split_rows.items() if name != "macro" and row[key] is not None]))
            for key in ("AP", "AP50", "AP75", "AR")
        }
        report["groups"][split] = split_rows
    Path(output_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--intraorth", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset, seen, unseen, strata, by_image = load_protocol(args.annotation)
    audit = {}
    for split, ids in strata.items():
        ids = set(ids)
        labels = seen if split == 'ID' else unseen
        subset = {**dataset, 'images': [im for im in dataset['images'] if im['id'] in ids],
                  'annotations': [a for a in dataset['annotations'] if a['image_id'] in ids]}
        for ann in subset['annotations']:
            ann['group_ignore'] = ann.get('level2_category_id') not in labels
        (args.output_dir / f'test_{split.lower()}.json').write_text(json.dumps(subset), encoding='utf-8')
        audit[split] = dict(images=len(ids), annotations=len(subset['annotations']),
                           targets=sum(not a['group_ignore'] and not a.get('iscrowd', 0) for a in subset['annotations']),
                           ignored=sum(a['group_ignore'] for a in subset['annotations']))
    (args.output_dir / 'dataset_audit.json').write_text(json.dumps(audit, indent=2))
    reports = {}
    for name, prediction_path in (("baseline", args.baseline), ("intraorth", args.intraorth)):
        manifest = json.loads((prediction_path.parent / 'manifest.json').read_text())
        assert manifest['image_ids'] == [im['id'] for im in dataset['images']]
        assert manifest['annotation_sha256'] == hashlib.sha256(args.annotation.read_bytes()).hexdigest()
        with prediction_path.open("rb") as stream:
            predictions = pickle.load(stream)
        reports[name] = evaluate_model(predictions, args.annotation, args.output_dir / f"{name}_metrics_id_ood.json")
    comparison = {
        "metric": "bbox AP over IoU 0.50:0.95; delta is IntraOrth minus baseline",
        "image_counts": reports["baseline"]["image_counts"],
        "groups": {},
    }
    for split in ("ID", "OOD"):
        rows = {}
        for name in ("vehicle", "ship", "plane", "macro"):
            b = reports["baseline"]["groups"][split][name]
            o = reports["intraorth"]["groups"][split][name]
            rows[name] = {
                "baseline_AP": b["AP"],
                "intraorth_AP": o["AP"],
                "delta_AP": o["AP"] - b["AP"],
                "delta_percentage_points": (o["AP"] - b["AP"]) * 100,
                **{f"baseline_{k}": b[k] for k in ("AP50", "AP75", "AR")},
                **{f"intraorth_{k}": o[k] for k in ("AP50", "AP75", "AR")},
                **{f"delta_{k}": o[k] - b[k] for k in ("AP50", "AP75", "AR")},
            }
        comparison["groups"][split] = rows
    (args.output_dir / "comparison_id_ood.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()

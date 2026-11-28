"""Evaluate coarse HBB predictions against seen or unseen leaf targets.

The annotation file contains all objects in each selected image. Objects outside
the selected level-2 split are marked ignored.
"""
import argparse
import copy
import json
import pickle
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

DATA = Path("/storage/disk1/ywj/data/transport_open_set/transport_open_set")
NAMES = ("vehicle", "ship", "plane")


class IgnoreEval(COCOeval):
    def _prepare(self):
        super()._prepare()
        for rows in self._gts.values():
            for gt in rows:
                gt["ignore"] = bool(gt.get("iscrowd", 0) or gt.get("group_ignore", False))


def mean_valid(values):
    values = np.asarray(values)
    return float(values[values >= 0].mean()) if np.any(values >= 0) else None


def load_predictions(path):
    with Path(path).open("rb") as f:
        predictions = pickle.load(f)
    if isinstance(predictions, dict):
        predictions = predictions.get("predictions", predictions.get("results"))
    if predictions is None:
        raise ValueError(f"Unsupported prediction pickle: {path}")
    return predictions


def normalize_image_prediction(row):
    """Return three lists of x1,y1,x2,y2,score rows from common MMDet forms."""
    if isinstance(row, tuple):
        row = list(row)
    if len(row) == 2 and isinstance(row[0], (list, tuple)):
        row = row[0]
    out = []
    for cls_rows in row[:3]:
        arr = np.asarray(cls_rows)
        if arr.size == 0:
            out.append([])
            continue
        arr = arr.reshape((-1, arr.shape[-1]))
        if arr.shape[1] < 5:
            raise ValueError("Each detection must contain x1,y1,x2,y2,score")
        out.append(arr[:, :5].astype(float).tolist())
    while len(out) < 3:
        out.append([])
    return out


def evaluate(predictions, annotation_path, split="unseen", target_ids_override=None, protocol_label=None):
    dataset = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    groups = json.loads((DATA / "evaluation_groups.json").read_text(encoding="utf-8"))
    target_ids = (set(target_ids_override) if target_ids_override is not None
                  else set(groups[f"{split}_leaf_category_ids"]))
    image_ids = [im["id"] for im in dataset["images"]]
    if len(predictions) != len(image_ids):
        raise ValueError(f"prediction count {len(predictions)} != image count {len(image_ids)}")
    rows = {}
    for ci, name in enumerate(NAMES, 1):
        truth = [a for a in dataset["annotations"] if a["category_id"] == ci]
        target = [a for a in truth if a.get("level2_category_id") in target_ids and not a.get("iscrowd", 0)]
        gt = COCO()
        gt.dataset = {"images": dataset["images"], "categories": [dataset["categories"][ci - 1]],
                      "annotations": copy.deepcopy(truth), "info": {}}
        gt.createIndex()
        for ann in gt.dataset["annotations"]:
            ann["group_ignore"] = ann.get("level2_category_id") not in target_ids
        detections = []
        for image_id, pred in zip(image_ids, predictions):
            for x1, y1, x2, y2, score in normalize_image_prediction(pred)[ci - 1]:
                detections.append({"image_id": image_id, "category_id": ci,
                                   "bbox": [x1, y1, x2 - x1, y2 - y1], "score": score})
        dt = gt.loadRes(detections) if detections else COCO()
        if not detections:
            dt.dataset = {"images": dataset["images"], "categories": [dataset["categories"][ci - 1]], "annotations": []}
            dt.createIndex()
        if not target:
            rows[name] = {"gt": 0, "AP": None, "AP50": None, "AP75": None, "AR": None}
            continue
        ev = IgnoreEval(gt, dt, "bbox")
        ev.params.catIds = [ci]
        ev.params.imgIds = image_ids
        ev.params.areaRng = [[0, 1e10]]
        ev.params.areaRngLbl = ["all"]
        ev.params.maxDets = [1500]
        ev.evaluate(); ev.accumulate()
        precision = ev.eval["precision"][:, :, 0, 0, 0]
        recall = ev.eval["recall"][:, 0, 0, 0]
        rows[name] = {"gt": len(target), "AP": mean_valid(precision), "AP50": mean_valid(precision[0]),
                      "AP75": mean_valid(precision[5]), "AR": mean_valid(recall),
                      "recall50": mean_valid(recall[:1]), "AP_by_IoU": [mean_valid(x) for x in precision]}
    rows["macro"] = {k: float(np.mean([rows[n][k] for n in NAMES if rows[n][k] is not None]))
                     for k in ("AP", "AP50", "AP75", "AR")}
    valid_groups = [n for n in NAMES if rows[n]["AP"] is not None]
    return {"protocol": protocol_label or f"{split} leaf GT only; other GT ignored; HBB COCOeval IoU=.50:.95 maxDets=1500",
            "annotation": str(annotation_path), "images": len(image_ids), "target_boxes": sum(rows[n]["gt"] for n in NAMES),
            "macro_classes": valid_groups,
            "groups": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotation", required=True, type=Path)
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--split", choices=("seen", "unseen"), default="unseen")
    ap.add_argument("--target-ids-json", type=Path, default=None,
                    help="Optional JSON audit with target_leaf_categories, used for LAE-1M-label-unseen protocol.")
    args = ap.parse_args()
    target_ids = None
    protocol_label = None
    if args.target_ids_json:
        audit = json.loads(args.target_ids_json.read_text(encoding="utf-8"))
        target_ids = [row["level2_category_id"] for row in audit["target_leaf_categories"]]
        protocol_label = ("LAE-1M public training-label-uncovered fine leaves only; all other GT ignored; "
                         "fine prompt detections mapped to vehicle/ship/plane; HBB COCOeval IoU=.50:.95 maxDets=1500")
    report = evaluate(load_predictions(args.predictions), args.annotation, args.split, target_ids, protocol_label)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

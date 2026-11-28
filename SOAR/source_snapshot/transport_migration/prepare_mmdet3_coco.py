"""Convert the benchmark compact annotations to standard COCO JSON."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "assets" / "hbb_benchmark_10pct_seed3407"
OUT = SRC / "mmdet3"
TRAIN_ROOT = Path("/storage/disk1/ywj/data/transport_open_set/transport_open_set/train/images")
TEST_ROOT = Path("/storage/disk1/ywj/data/transport_open_set/transport_open_set/test/images")
CATEGORIES = [{"id": 1, "name": "vehicle"}, {"id": 2, "name": "ship"}, {"id": 3, "name": "plane"}]


def convert(name, root):
    src = json.loads((SRC / name).read_text())
    images = []
    for image in src["images"]:
        image = dict(image)
        image["file_name"] = str(root / image["file_name"])
        images.append(image)
    anns = []
    for ann in src["annotations"]:
        ann = dict(ann)
        ann["bbox"] = [float(x) for x in ann["bbox"]]
        ann["area"] = float(ann.get("area", ann["bbox"][2] * ann["bbox"][3]))
        ann["iscrowd"] = int(ann.get("iscrowd", 0))
        anns.append(ann)
    out = {"images": images, "annotations": anns, "categories": CATEGORIES, "info": {"source": str(SRC / name)}}
    path = OUT / name
    path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    return path


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    print(convert("train_10pct.json", TRAIN_ROOT))
    print(convert("test_unseen500.json", TEST_ROOT))

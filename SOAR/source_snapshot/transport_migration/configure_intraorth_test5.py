"""Create matched full-train / fixed 5%-test baseline and IntraOrth-only runs."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

from mmcv import Config

ROOT = Path(__file__).resolve().parent


def main():
    source = ROOT / 'assets/test.json'
    target = ROOT / 'assets/test5_seed3407.json'
    data = json.loads(source.read_text())
    count = math.ceil(len(data['images']) * 0.05)
    ids = sorted(image['id'] for image in data['images'])
    selected = set(random.Random(3407).sample(ids, count))
    subset = dict(data)
    subset['images'] = [i for i in data['images'] if i['id'] in selected]
    subset['annotations'] = [a for a in data['annotations'] if a['image_id'] in selected]
    payload = json.dumps(subset, separators=(',', ':'))
    if target.exists():
        assert target.read_text() == payload, 'Existing subset differs; do not overwrite'
    else:
        target.write_text(payload)
    groups = json.loads(Path('/storage/disk1/ywj/data/transport_open_set/transport_open_set/evaluation_groups.json').read_text())
    seen, unseen = (set(groups[k + '_leaf_category_ids']) for k in ('seen', 'unseen'))
    counts = Counter()
    for ann in subset['annotations']:
        fine = ann.get('level2_category_id')
        group = ('seen' if fine in seen else 'unseen' if fine in unseen
                 else 'coarse_only' if fine is None else 'intermediate')
        counts[f"{ann['category_id']}/{group}"] += 1
    audit = dict(seed=3407, sampling='uniform random image sample without replacement; ceil(5%)',
                 source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 subset=str(target), subset_sha256=hashlib.sha256(payload.encode()).hexdigest(),
                 source_images=len(ids), images=count, annotations=len(subset['annotations']),
                 image_ids=sorted(selected), annotation_counts=dict(sorted(counts.items())),
                 train='Full original training set; test images used only for evaluation')
    (ROOT / 'assets/test5_seed3407_audit.json').write_text(json.dumps(audit, indent=2))
    for name, base in [('intraorth_only_test5', 'train'), ('baseline_test5', 'baseline')]:
        cfg = Config.fromfile(str(ROOT / (base + '.py')))
        path = ROOT / (name + '.py')
        cfg.work_dir = str(ROOT.parent / 'work_dirs' / ('transport_' + name + '_eval1000_20261019'))
        assert not Path(cfg.work_dir).exists(), 'Use a new output directory'
        for split in ('val', 'test'):
            cfg.data[split].ann_file = str(target)
        for roi in [cfg.model.roi_head, *cfg.model.extra_roi_heads]:
            roi.bbox_head.dosl_lambda_con = 0.0
            if base == 'train':
                assert roi.bbox_head.use_dosl
                assert roi.bbox_head.dosl_lambda_intraorth == 0.1
            else:
                assert not roi.bbox_head.use_dosl
        for hook in cfg.custom_hooks:
            if hook.type == 'TransportPairedAxisHook':
                hook.config = str(path)
        cfg.resume_from = None
        cfg.auto_resume = False
        cfg.transport_subset_audit = str(ROOT / 'assets/test5_seed3407_audit.json')
        cfg.dump(str(path))
        print(name, cfg.work_dir, 'CON=0', 'test_images=', count)
    print('Subset annotation counts:', dict(counts))


if __name__ == '__main__':
    main()

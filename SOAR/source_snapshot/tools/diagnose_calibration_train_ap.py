"""Does matched TRAIN AUC screening translate to detection AP on held images?

No new method or hyperparameter selection. Frozen detector trained on these
images: this is conditional readout validation, not independent detector OOD.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from final_prototype_calibration import private_vectors
from probe_multimodal_private_prototypes import image_group_bank, mixture_evidence
from probe_multimodal_seen_preservation import image_fold
from probe_loso_prototype_evidence import balanced_weights
from probe_matched_mixture_objective import fit_offset
from diagnose_prototype_predictions import sha256


def detection_ap(data, scores):
    images = sorted(int(v) for v in np.unique(data['gt_image_id']))
    annotations = []
    for i, (image_id, box) in enumerate(zip(data['gt_image_id'], data['gt_boxes']), 1):
        x1, y1, x2, y2 = map(float, box)
        assert x2 > x1 and y2 > y1
        annotations.append(dict(id=i, image_id=int(image_id), category_id=1,
            bbox=[x1, y1, x2-x1, y2-y1], area=(x2-x1)*(y2-y1), iscrowd=0))
    coco = COCO()
    coco.dataset = dict(images=[dict(id=i) for i in images], annotations=annotations,
                        categories=[dict(id=1, name='vehicle')])
    coco.createIndex()
    results = []
    for image_id, box, score in zip(data['image_id'], data['boxes'], scores):
        x1, y1, x2, y2 = map(float, box)
        results.append(dict(image_id=int(image_id), category_id=1, score=float(score),
                            bbox=[x1, y1, x2-x1, y2-y1]))
    evaluator = COCOeval(coco, coco.loadRes(results), 'bbox')
    evaluator.params.maxDets = [100, 300, 1500]
    evaluator.params.imgIds = images
    evaluator.evaluate(); evaluator.accumulate()
    p = evaluator.eval['precision'][:, :, 0, 0, -1]
    mean = lambda a: float(a[a > -1].mean())
    return dict(map=mean(p), ap50=mean(p[0]), ap75=mean(p[5]))


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('work_dir', type=Path)
    args = parser.parse_args(); work = args.work_dir.resolve()
    audit = json.loads((work/'protocol_audit.json').read_text())
    assert audit['status'] == 'completed'
    report = json.loads((work/'polyak_final_calibration.json').read_text())
    path = Path(report['cache']); data = dict(np.load(path, allow_pickle=False))
    ids, status = data['image_id'], data['status'][:, 0]
    x = private_vectors(data['private_raw'], np.asarray(data['task_basis'], dtype=float))
    fold_ids = image_fold(ids); corrected = np.full(len(ids), np.nan); fits = []
    for fold in (0, 1):
        query = fold_ids == fold; support = ~query
        positive = support & (status == 0); negative = support & np.isin(status, [1, 2])
        fg = image_group_bank(x[positive], ids[positive], data['matched_group'][positive, 0])
        bg = image_group_bank(x[negative], ids[negative])
        assert not set(ids[query]) & (set(fg['images']) | set(bg['images']))
        evidence, _ = mixture_evidence(x, ids, fg, bg, float(data['logit_scale']))
        wp, wn = balanced_weights(data['matched_group'][positive, 0], ids[positive], ids[negative])
        ix = np.r_[np.flatnonzero(positive), np.flatnonzero(negative)]
        fitted, fit = fit_offset(evidence[ix], data['logits'][ix, 0], (status[ix] == 0).astype(float),
            np.r_[wp, wn], evidence[query], data['logits'][query, 0])
        corrected[query] = expit(fitted)
        fits.append(dict(fold=fold, **fit))
    assert np.isfinite(corrected).all()
    # Two predictions per identical candidate population; rematch GT for AP.
    metrics = dict(original=detection_ap(data, data['score']), crossfit=detection_ap(data, corrected))
    now = datetime.now().astimezone()
    prefix = Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_calibration_train_ap_'+now.strftime('%Y%m%d_%H%M%S'))
    from mmcv import Config
    config = Config.fromfile(str(work/'slip-rs_convnext-l_vehicle_freight_finalcalibration_polyak_e1_20261009.py'))
    caveat = ('Frozen final detector TRAIN candidates on512images. Detector already trained on these '
        'images. Two fixed sha256 image folds; bank and fit exclude query fold, support evidence '
        'excludes own image. Exact COCO matching rerun at .50:.05:.95, maxDets1500, identical original '
        'post-NMS candidates. Recorded resized-image coordinates used for GT and predictions alike; '
        'all-area AP only, NOT small/medium area metrics. No added cutoff. No test fitting or new '
        'parameter search. Crossfit pooled calibration offsets differ between folds; this is the '
        'same crossfit screening procedure, not a deployed ensemble or independent detector test.')
    counts = {name:dict(gt=int((data['gt_group']==group).sum()),
        images=len(np.unique(data['gt_image_id'][data['gt_group']==group])))
        for group,name in enumerate(('car','van','truck','bus'))}
    payload = dict(date=now.isoformat(), command=' '.join(sys.argv), dataset_root=config.data.train.img_prefix,
        annotation=config.data.train.ann_file, split='512 selected training images',
        images=len(np.unique(data['gt_image_id'])), gt=len(data['gt_group']),
        detections=len(ids), counts=counts, metrics=metrics, fits=fits, caveat=caveat,
        hashes={str(p):sha256(p) for p in (path, Path(__file__))})
    prefix.with_suffix('.json').write_text(json.dumps(payload, indent=2))
    lines = ['# Conditional train-image calibration AP', '', 'Date: '+payload['date'],
        'Dataset: '+payload['dataset_root'], 'Annotation: '+payload['annotation'],
        'Command: '+payload['command'], 'Split: '+payload['split'], caveat,
        f'Images: {payload["images"]}; GT: {payload["gt"]}; detections: {len(ids)}.', '',
        '| Method | AP1500 | AP50 | AP75 |', '|---|---:|---:|---:|']
    for name,m in metrics.items():
        lines.append(f'| {name} | {m["map"]:.6f} | {m["ap50"]:.6f} | {m["ap75"]:.6f} |')
    lines += ['', '| Group | GT (% total) | Images (% selected) |', '|---|---:|---:|']
    for name,c in counts.items():
        lines.append(f'| {name} | {c["gt"]} ({c["gt"]/payload["gt"]:.2%}) | {c["images"]} ({c["images"]/payload["images"]:.2%}) |')
    lines += ['', 'car includes SUV. Image-group counts overlap. This tests the screening metric, not a new detector.', '']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(prefix.with_suffix('.md')),metrics=metrics),indent=2))


if __name__ == '__main__': main()

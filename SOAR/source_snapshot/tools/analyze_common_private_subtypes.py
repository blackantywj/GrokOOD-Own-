"""Vehicle-only subtype-isolated AP plus existing common/private ablations.

Matches the repository's evaluate_vehicle_subtypes.isolated_metrics semantics,
but computes all IoU thresholds together. Not a multiclass classifier score.
"""
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from evaluate_vehicle_subtypes import load_predictions
from diagnose_prototype_predictions import group_name, sha256


def overlaps_xywh(a, b):
    a, b = np.asarray(a, dtype=float).reshape(-1, 4), np.asarray(b, dtype=float).reshape(-1, 4)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, :2]+a[:, None, 2:], b[None, :, :2]+b[None, :, 2:])
    inter = np.maximum(hi-lo, 0).prod(2)
    return inter/(a[:, None, 2:].prod(2)+b[None, :, 2:].prod(2)-inter+1e-12)


def isolated_fast(records, predictions, subtype):
    thresholds = np.linspace(.5, .95, 10)
    anns = defaultdict(list)
    for row in records:
        anns[row['image_id']].append(row)
    total = sum(row['subtype'] == subtype for row in records)
    scores, outcomes = [], []
    for image_id, detections in predictions.items():
        if not detections:
            continue
        boxes = [d[0] for d in detections]
        score = np.array([d[1] for d in detections])
        targets = [r['bbox'] for r in anns[image_id] if r['subtype'] == subtype]
        others = [r['bbox'] for r in anns[image_id] if r['subtype'] != subtype]
        target_iou, other_iou = overlaps_xywh(boxes, targets), overlaps_xywh(boxes, others)
        best = target_iou.argmax(1) if targets else np.zeros(len(boxes), dtype=int)
        best_iou = target_iou.max(1) if targets else np.zeros(len(boxes))
        ignore_iou = other_iou.max(1) if others else np.zeros(len(boxes))
        used = np.zeros((10, len(targets)), dtype=bool)
        flags = np.zeros((10, len(boxes)), dtype=np.int8)
        for index in np.argsort(-score, kind='stable'):
            hit = ((best_iou[index] >= thresholds) & ~used[:, best[index]]
                   if targets else np.zeros(10, dtype=bool))
            flags[hit, index] = 1
            if targets:
                used[hit, best[index]] = True
            flags[~hit & (ignore_iou[index] >= thresholds), index] = -1
        scores.append(score)
        outcomes.append(flags)
    if not scores:
        return dict(map=0., ap50=0., ap75=0., recall50=0., recall75=0., gt=int(total),
                    ignored_predictions50=0, predictions=0)
    scores, flags = np.concatenate(scores), np.concatenate(outcomes, axis=1)
    flags = flags[:, np.argsort(-scores, kind='stable')]
    result = []
    for row in flags:
        tp = np.cumsum(row == 1)
        fp = np.cumsum(row == 0)
        recall = tp/max(total, 1)
        precision = tp/np.maximum(tp+fp, 1)
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        lookup = np.searchsorted(recall, np.linspace(0., 1., 101), side='left')
        samples = np.zeros(101)
        valid = lookup < len(envelope)
        samples[valid] = envelope[lookup[valid]]
        result.append((float(samples.mean()) if total else 0., float(recall[-1])))
    return dict(map=float(np.mean([r[0] for r in result])), ap50=result[0][0], ap75=result[5][0],
                recall50=result[0][1], recall75=result[5][1], gt=int(total),
                ignored_predictions50=int((flags[0] == -1).sum()), predictions=len(scores))


def main():
    root = Path(__file__).resolve().parents[1]
    wd = root/'work_dirs'
    paths = {
        'reference_conintraorth': ('sliprs_l_vehicle_freight_protosplit_control_stagediag_polyak_e1_20260926', 'validation_export.json'),
        'best28': ('sliprs_l_vehicle_freight_protoevenreadout_polyak_e1_20260927', 'validation_export.json'),
        'repeat28': ('sliprs_l_vehicle_freight_protoevenreadout_counterfactual_repeat_polyak_e1_20260927', 'validation_export.json'),
        'repeat28_no_even_readout': ('sliprs_l_vehicle_freight_protoevenreadout_counterfactual_repeat_polyak_e1_20260927', 'validation_no_private_readout_export.json'),
        'white33': ('sliprs_l_vehicle_freight_protowhitenedbilinear_polyak_e1_20260927', 'validation_export.json'),
        'white33_no_interaction': ('sliprs_l_vehicle_freight_protowhitenedbilinear_polyak_e1_20260927', 'validation_no_bilinear_readout_export.json'),
    }
    manifests = {name: json.loads((wd/folder/file).read_text()) for name, (folder, file) in paths.items()}
    ref = next(iter(manifests.values()))
    ann_path = Path(ref['annotation'])
    dataset = json.loads(ann_path.read_text())
    images = sorted(dataset['images'], key=lambda r:r['id'])
    assert [i['id'] for i in images] == ref['image_ids']
    assert len(dataset['categories']) == 1 and dataset['categories'][0]['name'] == 'vehicle'
    records = []
    for a in dataset['annotations']:
        if a.get('ignore', 0) or a.get('iscrowd', 0):
            raise ValueError('This isolated-AP protocol requires no crowd/ignored GT')
        records.append(dict(image_id=a['image_id'], bbox=a['bbox'], subtype=group_name(a)))
    groups = ['car', 'van', 'truck', 'bus', 'freight_car']
    assert set(r['subtype'] for r in records) == set(groups)
    counts = {g:dict(gt=sum(r['subtype'] == g for r in records),
                    images=len({r['image_id'] for r in records if r['subtype'] == g})) for g in groups}
    arms = {}
    for name, manifest in manifests.items():
        assert manifest['annotation'] == str(ann_path) and manifest['image_ids'] == ref['image_ids']
        assert manifest['original_evaluator_called'] and sha256(manifest['predictions']) == manifest['sha256']
        predictions = load_predictions(manifest['predictions'], images)
        metrics = {g:isolated_fast(records, predictions, g) for g in groups}
        arms[name] = dict(manifest=str(wd/paths[name][0]/paths[name][1]),
            prediction_sha256=manifest['sha256'], official_vehicle_metrics=manifest['original_metrics'],
            metrics=metrics, counterfactual=manifest.get('counterfactual'))
        print(name, json.dumps(metrics), flush=True)
    # Existing stage report describes the exact original best28 predictions.
    stage_path = root/'dataset_stats/atr_umod_detection_stages_20260927_131337.json'
    stages = json.loads(stage_path.read_text())
    stage_manifest = json.loads(Path(stages['manifest']).read_text())
    assert stage_manifest['prediction_manifest'] == arms['best28']['manifest']
    assert sha256(stage_manifest['stages']) == stage_manifest['sha256']
    assert stages['annotation_sha256'] == sha256(ann_path)
    now = datetime.now().astimezone()
    base = root/'dataset_stats'/('atr_umod_common_private_subtypes_'+now.strftime('%Y%m%d_%H%M%S'))
    payload = dict(date=now.isoformat(), command=' '.join(sys.argv), annotation=str(ann_path),
        dataset_root=str(ann_path.parent), split='original freight-known test, unified vehicle',
        images=len(images), gt=len(records), counts=counts, arms=arms,
        stage_report=str(stage_path), best28_stages=stages['summaries'],
        source_hashes={str(p):sha256(p) for p in (Path(__file__), ann_path, stage_path)},
        protocol='For target subtype, other-subtype detections with IoU >= current threshold '
        'are ignored; real-background FPs remain. Matching/AP reproduces evaluate_vehicle_subtypes.py. '
        'Car and SUV merged before matching. AP50:95 uses10 IoUs and101 recall points. '
        'All original predictions/thresholds retained. Subtype AP is isolated diagnostic, '
        'not subtype classification AP and not an additive decomposition of unified vehicle AP. '
        'Non-target poor-localization predictions can still be FPs; ambiguous boxes cannot be '
        'perfectly attributed by a single-class detector. Same-weight ablations are not retrained baselines.')
    base.with_suffix('.json').write_text(json.dumps(payload, indent=2))
    lines = ['# Vehicle-only common/private subtype diagnosis', '',
        'Date: '+payload['date'], 'Dataset: '+payload['dataset_root'], 'Annotation: '+str(ann_path),
        'Split: '+payload['split'], 'Command: '+payload['command'],
        f'Images: {len(images)}; GT: {len(records)}.', '', payload['protocol'], '',
        'reference_conintraorth is the original CON+IntraOrth+Polyak model (.437), NOT a no-CON/no-IntraOrth baseline.', '',
        '| Group | Seen | GT (% of total) | Images (% of split) | Ref CON+IntraOrth AP/R50 | Best28 AP/R50 | White33 AP/R50 | Same33 no interaction AP/R50 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        c = counts[g]
        row = f'| {g} | {"unseen" if g == "freight_car" else "seen"} | {c["gt"]} ({c["gt"]/len(records):.2%}) | {c["images"]} ({c["images"]/len(images):.2%}) |'
        for a in ('reference_conintraorth', 'best28', 'white33', 'white33_no_interaction'):
            m = arms[a]['metrics'][g]
            row += f' {m["map"]:.4f}/{m["recall50"]:.4f} |'
        lines.append(row)
    lines += ['', '## Best28 geometric coverage (counts / subtype GT)', '',
        'Coverage may reuse a box across GT; these counts are not one-to-one recall or additive AP attribution.', '',
        '| Group | IoU | Proposed | Refined | Above score threshold | Final | Score-threshold loss | NMS/cap loss |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for g in groups:
        for t in ('0.5', '0.75'):
            s = stages['summaries'][g]['thresholds'][t]
            lines.append(f'| {g} | {t} | '+' | '.join(f'{s[k]}/{counts[g]["gt"]}' for k in
                ('proposed','refined','scored','final','score_threshold_lost','nms_or_cap_lost'))+' |')
    lines += ['', '## Same-weight original even-readout ablation', '',
        '| Group | Repeat28 AP | Without even readout AP | AP contribution |', '|---|---:|---:|---:|']
    for g in groups:
        a, b = [arms[n]['metrics'][g]['map'] for n in ('repeat28','repeat28_no_even_readout')]
        lines.append(f'| {g} | {a:.6f} | {b:.6f} | {a-b:+.6f} |')
    lines += ['', 'Conclusion: use same-weight ablations to measure direct readout effects; '
        'cross-trained-model differences also contain representation/optimizer/numerical effects. '
        'Stage losses identify candidate bottlenecks but do not establish that more invariance or '
        'more individuality will fix them. No model was trained or changed for this report.', '']
    base.with_suffix('.md').write_text('\n'.join(lines))
    print('REPORT '+str(base.with_suffix('.md')))


if __name__ == '__main__':
    main()

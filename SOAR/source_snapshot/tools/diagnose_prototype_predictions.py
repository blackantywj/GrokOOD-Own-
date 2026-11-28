"""Read-only diagnosis of exported original validation predictions.

Use the installed evaluator's original vehicle matching; group its matched
GT by source subtype afterwards. These are subtype recall/IoU diagnostics,
not subclass classification AP or RPN proposal recall. car and SUV are car.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def group_name(annotation):
    name = annotation.get('source_class') or annotation.get('orig_class')
    if not name:
        raise ValueError(f"Missing source subtype for GT {annotation['id']}")
    return 'car' if name.lower() in ('car', 'suv') else name.lower()


def extract_gt_diagnostics(evaluator):
    """Extract one record per non-ignored GT from all-area vehicle matching."""
    records = {}
    params = evaluator.params
    indices = [int(np.flatnonzero(np.isclose(params.iouThrs, t))[0]) for t in (.5, .75)]
    for item in evaluator.evalImgs:
        if item is None or list(item['aRng']) != list(params.areaRng[0]):
            continue
        image_id, category_id = item['image_id'], item['category_id']
        original_gts = evaluator._gts[(image_id, category_id)]
        gt_positions = {gt['id']: j for j, gt in enumerate(original_gts)}
        ious = np.asarray(evaluator.ious[(image_id, category_id)])
        for j, gt_id in enumerate(item['gtIds']):
            if item['gtIgnore'][j]:
                continue
            assert gt_id not in records, 'Repeated all-area GT'
            ann = evaluator.cocoGt.anns[gt_id]
            col = gt_positions[gt_id]
            best_iou = float(ious[:, col].max()) if ious.size else 0.
            dt_ids = [int(item['gtMatches'][t, j]) for t in indices]
            records[gt_id] = dict(image_id=int(image_id), group=group_name(ann),
                area=float(ann['area']), best_postnms_iou=best_iou,
                matched50=bool(dt_ids[0]), matched75=bool(dt_ids[1]),
                matched50_score=float(evaluator.cocoDt.anns[dt_ids[0]]['score'])
                    if dt_ids[0] else None)
    return records


def decode_predictions(predictions, ids, category_ids):
    """Mirror CocoDataset._det2json including empty trailing class slots."""
    detections = []
    for image_id, output in zip(ids, predictions):
        if isinstance(output, tuple):
            output = output[0]
        assert isinstance(output, list) and len(output) >= len(category_ids)
        for label, array in enumerate(output):
            values = np.asarray(array)
            assert values.ndim == 2 and values.shape[1] == 5 and np.isfinite(values).all()
            # SLIP-RS retains a trailing empty background slot; the original
            # converter never dereferences its absent category ID when empty.
            if not len(values):
                continue
            if label >= len(category_ids):
                raise ValueError('Unexpected nonempty background output')
            for row in values:
                x1,y1,x2,y2,score = row.tolist()
                detections.append(dict(image_id=image_id, category_id=category_ids[label],
                    bbox=[x1,y1,x2-x1,y2-y1], score=score))
    return detections


def evaluate_export(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    assert manifest['original_evaluator_called'], 'Original evaluation incomplete'
    assert sha256(manifest['predictions']) == manifest['sha256'], 'Prediction hash mismatch'
    coco = COCO(manifest['annotation'])
    ids = manifest['image_ids']
    assert ids == coco.getImgIds(), 'Export image order differs from dataset order'
    category_ids = coco.getCatIds(catNms=['vehicle'])
    assert len(category_ids) == len(coco.getCatIds()) == 1
    with Path(manifest['predictions']).open('rb') as stream:
        predictions = pickle.load(stream)
    assert len(predictions) == len(ids) == manifest['images']
    detections = decode_predictions(predictions, ids, category_ids)
    if not detections:
        raise ValueError('No detections; cannot reproduce a completed nonempty result')
    evaluator = COCOeval(coco, coco.loadRes(detections), 'bbox')
    evaluator.params.catIds = category_ids
    evaluator.params.imgIds = ids
    evaluator.params.maxDets = [100, 300, 1500]
    evaluator.params.iouThrs = np.linspace(.5, .95, 10)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    precision = evaluator.eval['precision'][:, :, 0, 0, -1]
    ap = float(precision[precision > -1].mean())
    reproduced = dict(bbox_mAP=float(f'{ap:.3f}'),
        bbox_mAP_50=float(f'{evaluator.stats[1]:.3f}'),
        bbox_mAP_75=float(f'{evaluator.stats[2]:.3f}'))
    for key, value in reproduced.items():
        assert value == manifest['original_metrics'][key], (key, value, manifest['original_metrics'][key])
    records = extract_gt_diagnostics(evaluator)
    assert len(records) == sum(not(a.get('iscrowd',0) or a.get('ignore',0))
        for a in coco.dataset['annotations'])
    return dict(manifest=str(Path(manifest_path).resolve()),
        annotation=manifest['annotation'], prediction_sha256=manifest['sha256'],
        images=len(ids), detections=len(detections),
        metrics=manifest['original_metrics'], ap1500_unrounded=ap,
        ap100_unrounded=float(evaluator.stats[0]), records=records)


def summarize_records(records):
    rows = list(records.values())
    by_group = defaultdict(list)
    for row in rows:
        by_group[row['group']].append(row)
    by_group['all_vehicle'] = rows
    summary = {}
    for group, members in by_group.items():
        count = len(members)
        matched_scores = [r['matched50_score'] for r in members if r['matched50']]
        summary[group] = dict(gt=count, images=len({r['image_id'] for r in members}),
            instance_fraction=count/len(rows), recall50=sum(r['matched50'] for r in members)/count,
            recall75=sum(r['matched75'] for r in members)/count,
            mean_best_postnms_iou=float(np.mean([r['best_postnms_iou'] for r in members])),
            postnms_coverage50=sum(r['best_postnms_iou']>=.5 for r in members)/count,
            postnms_coverage75=sum(r['best_postnms_iou']>=.75 for r in members)/count,
            matched50_mean_score=float(np.mean(matched_scores)) if matched_scores else None,
            localized50_not75=sum(r['matched50'] and not r['matched75'] for r in members))
    return summary


def paired_changes(control, method):
    assert control.keys() == method.keys(), 'GT populations differ'
    groups = defaultdict(list)
    for gt_id, old in control.items():
        new = method[gt_id]
        assert (old['image_id'],old['group']) == (new['image_id'],new['group'])
        groups[old['group']].append((old,new))
        groups['all_vehicle'].append((old,new))
    return {group:dict(gt=len(pairs),
        recovered50=sum(not a['matched50'] and b['matched50'] for a,b in pairs),
        lost50=sum(a['matched50'] and not b['matched50'] for a,b in pairs),
        recovered75=sum(not a['matched75'] and b['matched75'] for a,b in pairs),
        lost75=sum(a['matched75'] and not b['matched75'] for a,b in pairs),
        mean_best_iou_delta=float(np.mean([b['best_postnms_iou']-a['best_postnms_iou'] for a,b in pairs])))
        for group,pairs in groups.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--control-manifest', required=True)
    parser.add_argument('--method-manifest', required=True)
    parser.add_argument('--method-label', default='private_radius')
    parser.add_argument('--output-prefix')
    args = parser.parse_args()
    method_name = args.method_label
    if method_name == 'control':
        raise ValueError('Method label must distinguish the comparison arm')
    arms = {name:evaluate_export(path) for name,path in
        [('control',args.control_manifest),(method_name,args.method_manifest)]}
    assert arms['control']['annotation'] == arms[method_name]['annotation']
    summaries = {name:summarize_records(arm['records']) for name,arm in arms.items()}
    changes = paired_changes(arms['control']['records'],arms[method_name]['records'])
    now = datetime.now().astimezone()
    output = Path(args.output_prefix) if args.output_prefix else Path(__file__).resolve().parents[1]/(
        'dataset_stats/atr_umod_prototype_repeat_diagnosis_'+now.strftime('%Y%m%d_%H%M%S'))
    output.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('.json','.md'):
        if output.with_suffix(suffix).exists():
            raise FileExistsError(output.with_suffix(suffix))
    payload = dict(generated_at=now.isoformat(), command=' '.join(sys.argv),
        annotation=arms['control']['annotation'],
        annotation_sha256=sha256(arms['control']['annotation']),
        split='original freight-known test, six source subtypes merged to five groups',
        protocol='Original one-class vehicle COCO matching, maxDets=1500; group matched GT afterwards. '
                 'Post-NMS coverage is not RPN recall. No added confidence threshold. car/SUV displayed as car.',
        arms=arms, summaries=summaries, paired_changes=changes)
    output.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# ATR-UMOD paired prototype diagnosis','',
        f'- Date: {payload["generated_at"]}', f'- Dataset: {Path(payload["annotation"]).parent}',
        f'- Annotation: {payload["annotation"]}', f'- Split: {payload["split"]}',
        f'- Command: {payload["command"]}', '', payload['protocol'], '',
        f'| Group | GT | Images | GT fraction | Control R50 | {method_name} R50 | Control R75 | {method_name} R75 | Recovered/lost @50 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for group in ('car','van','truck','bus','freight_car','all_vehicle'):
        a,b=[summaries[k][group] for k in ('control',method_name)]
        c=changes[group]
        lines.append(f'| {group} | {a["gt"]} | {a["images"]} | {a["instance_fraction"]:.2%} | '
            f'{a["recall50"]:.4f} | {b["recall50"]:.4f} | {a["recall75"]:.4f} | '
            f'{b["recall75"]:.4f} | {c["recovered50"]}/{c["lost50"]} |')
    lines += ['', 'Group image counts overlap and must not be summed. GT fractions use all test GT as denominator.', '',
        f'| Group | Control mean best post-NMS IoU | {method_name} mean best post-NMS IoU | Control coverage75 | {method_name} coverage75 |',
        '|---|---:|---:|---:|---:|']
    for group in ('car','van','truck','bus','freight_car','all_vehicle'):
        a,b=[summaries[k][group] for k in ('control',method_name)]
        lines.append(f'| {group} | {a["mean_best_postnms_iou"]:.4f} | {b["mean_best_postnms_iou"]:.4f} | '
            f'{a["postnms_coverage75"]:.4f} | {b["postnms_coverage75"]:.4f} |')
    da=arms[method_name]['ap1500_unrounded']-arms['control']['ap1500_unrounded']
    lines += ['', f'Original AP was reproduced from both exported prediction sets. Unrounded AP1500 difference: {da:+.6f}.',
        'These paired measurements localize changed detections; they do not establish a causal training mechanism, '
        'prove significance, or measure proposal quality before the RoI head.']
    output.with_suffix('.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(report=str(output.with_suffix('.md')), summaries=summaries,
                         paired_changes=changes, ap1500_delta=da),indent=2))


if __name__ == '__main__':
    main()

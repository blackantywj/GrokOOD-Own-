"""Render original high-score false positives; no prediction/label edits."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
import diagnose_prototype_predictions as core


def collect(evaluator):
    p = evaluator.params
    threshold = int(np.flatnonzero(np.isclose(p.iouThrs,.5))[0])
    examples = []
    for row in evaluator.evalImgs:
        if row is None or list(row['aRng']) != list(p.areaRng[0]):
            continue
        key = row['image_id'],row['category_id']
        original_gt = evaluator._gts[key]
        keep = [i for i,g in enumerate(original_gt) if not(g.get('ignore',0) or g.get('iscrowd',0))]
        matrix = np.asarray(evaluator.ious[key])
        for i,dt_id in enumerate(row['dtIds']):
            if row['dtIgnore'][threshold,i] or row['dtMatches'][threshold,i] > 0:
                continue
            overlap = matrix[i,keep] if keep and matrix.size else np.array([])
            best = float(overlap.max()) if len(overlap) else 0.
            if best >= .5:
                continue
            dt = evaluator.cocoDt.anns[dt_id]
            image = evaluator.cocoGt.imgs[row['image_id']]
            gt = [dict(id=g['id'],bbox=g['bbox'],group=core.group_name(g)) for g in original_gt]
            examples.append(dict(image_id=int(row['image_id']),filename=image['file_name'],
                detection_id=int(dt_id),score=float(dt['score']),bbox=dt['bbox'],
                best_iou=best,gt=gt))
    selected,seen = [],set()
    for r in sorted(examples,key=lambda x:-x['score']):
        if r['image_id'] not in seen:
            selected.append(r)
            seen.add(r['image_id'])
        if len(selected)==6:
            break
    return selected


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--image-root',required=True)
    args=parser.parse_args()
    captured=[]
    original=core.COCOeval
    class Observer(original):
        def accumulate(self,*a,**kw):
            value=super().accumulate(*a,**kw)
            captured.extend(collect(self))
            return value
    core.COCOeval=Observer
    try:
        run=core.evaluate_export(args.manifest)
    finally:
        core.COCOeval=original
    now=datetime.now().astimezone()
    base=Path(__file__).resolve().parents[1]/('dataset_stats/atr_umod_high_score_error_examples_'+now.strftime('%Y%m%d_%H%M%S'))
    root=Path(args.image_root).resolve()
    canvas=Image.new('RGB',(1280,552*3),'white')
    for k,row in enumerate(captured):
        path=root/row['filename']
        im=Image.open(path).convert('RGB')
        draw=ImageDraw.Draw(im)
        for g in row['gt']:
            x,y,w,h=g['bbox']
            draw.rectangle((x,y,x+w,y+h),outline=(0,255,0),width=2)
        x,y,w,h=row['bbox']
        draw.rectangle((x,y,x+w,y+h),outline=(255,0,0),width=3)
        im.thumbnail((640,512))
        left,top=(k%2)*640,(k//2)*552
        canvas.paste(im,(left,top+40))
        ImageDraw.Draw(canvas).text((left+8,top+5),
            f'{row["filename"]} score={row["score"]:.6f} best IoU={row["best_iou"]:.3f}',fill='black')
        ImageDraw.Draw(canvas).text((left+8,top+21),'RED: original detection; GREEN: original evaluated GT',fill='black')
    canvas.save(base.with_suffix('.png'))
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset=str(root),
        annotation=run['annotation'],annotation_sha256=core.sha256(run['annotation']),
        manifest=run['manifest'],prediction_sha256=run['prediction_sha256'],
        split='Original freight-known vehicle test',images=run['images'],gt=len(run['records']),
        selected_images=len(captured),examples=captured,
        caveat='Six highest-score low-overlap false positives on distinct images; selected examples are not representative rates. GT and predictions unchanged. Visual appearance alone cannot settle annotation completeness.')
    with base.with_suffix('.json').open('x') as stream:
        json.dump(payload,stream,indent=2)
    lines=['# High-confidence error examples','', 'Date: '+payload['date'],
        'Dataset: '+payload['dataset'],'Annotation: '+payload['annotation'],
        'Split: '+payload['split'],'Command: '+payload['command'],'',
        f'Total images: {run["images"]}; GT: {len(run["records"])}; displayed distinct images: {len(captured)}.',
        '', '| Image | Score | Best IoU |', '|---|---:|---:|']
    lines += [f'| {r["filename"]} | {r["score"]:.6f} | {r["best_iou"]:.4f} |' for r in captured]
    lines += ['',payload['caveat'],'',f'![Original prediction examples]({base.name}.png)']
    with base.with_suffix('.md').open('x') as stream:
        stream.write(chr(10).join(lines)+chr(10))
    print(json.dumps(dict(report=str(base.with_suffix('.md')),image=str(base.with_suffix('.png'))),indent=2))


if __name__=='__main__':
    main()

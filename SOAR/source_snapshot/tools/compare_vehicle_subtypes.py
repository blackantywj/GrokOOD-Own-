"""Reuse the established isolated vehicle-subtype evaluator for named exports.

car/SUV are merged before matching. Real background false positives remain;
other-subtype overlaps are ignored per IoU threshold. Not a multiclass score
and not an additive decomposition of vehicle AP.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from analyze_common_private_subtypes import isolated_fast
from evaluate_vehicle_subtypes import load_predictions
from diagnose_prototype_predictions import group_name,sha256


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',nargs=2,action='append',required=True,metavar=('LABEL','PATH'))
    parser.add_argument('--output-prefix',type=Path,required=True)
    args=parser.parse_args()
    names=[name for name,path in args.manifest]
    assert len(set(names))==len(names),'Labels must be unique'
    manifests={name:json.loads(Path(path).read_text()) for name,path in args.manifest}
    reference=manifests[names[0]]
    ann=Path(reference['annotation'])
    dataset=json.loads(ann.read_text())
    assert len(dataset['categories'])==1 and dataset['categories'][0]['name']=='vehicle'
    images=sorted(dataset['images'],key=lambda r:r['id'])
    ids=[r['id'] for r in images]
    assert ids==reference['image_ids']
    rows=[]
    for row in dataset['annotations']:
        assert not row.get('iscrowd',0) and not row.get('ignore',0)
        rows.append(dict(image_id=row['image_id'],bbox=row['bbox'],subtype=group_name(row)))
    groups=['car','van','truck','bus','freight_car']
    assert set(r['subtype'] for r in rows)==set(groups)
    counts={g:dict(gt=sum(r['subtype']==g for r in rows),
                   images=len({r['image_id'] for r in rows if r['subtype']==g})) for g in groups}
    arms={}
    for name,path in args.manifest:
        m=manifests[name]
        assert m['annotation']==str(ann) and m['image_ids']==ids and m['original_evaluator_called']
        assert sha256(m['predictions'])==m['sha256']
        predictions=load_predictions(m['predictions'],images)
        arms[name]=dict(manifest=str(Path(path).resolve()),prediction_hash=m['sha256'],
            vehicle_metrics=m['original_metrics'],counterfactual=m.get('counterfactual'),
            metrics={g:isolated_fast(rows,predictions,g) for g in groups})
        print(name,flush=True)
    now=datetime.now().astimezone()
    prefix=args.output_prefix.resolve()
    assert not prefix.with_suffix('.json').exists() and not prefix.with_suffix('.md').exists()
    prefix.parent.mkdir(parents=True,exist_ok=True)
    caveat=('Same single-vehicle predictions and original thresholds. Car includes SUV. '
        'Subtype AP uses the repository isolated-rematching protocol: matching other-subtype '
        'overlaps are ignored; real-background false positives remain. Poorly localized other '
        'subtypes cannot be perfectly attributed and may remain false positives. '
        'Compare methods WITHIN each row, not AP between groups; not an additive vehicle AP '
        'decomposition. R50/R75 use this isolated protocol, not unified matching. '
        'Counterfactual arms are same weights, not independently retrained baselines. '
        'Cross-run differences include representation and numerical training variation.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),annotation=str(ann),
        dataset_root=str(ann.parent),split='original freight-known test, single vehicle',
        images=len(images),gt=len(rows),counts=counts,arms=arms,protocol=caveat,
        hashes={str(p.resolve()):sha256(p) for p in
            [ann,Path(__file__),Path(__file__).with_name('analyze_common_private_subtypes.py')]+
            [Path(p) for _,p in args.manifest]})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Single-vehicle subclass comparison','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+str(ann),
        'Split: '+payload['split'],'Command: '+payload['command'],caveat,'',
        f'Images: {len(images)}; GT: {len(rows)}.','',
        '| Method | Vehicle mAP | AP50 | AP75 |','|---|---:|---:|---:|']
    for name in names:
        m=arms[name]['vehicle_metrics']
        lines.append(f'| {name} | {m["bbox_mAP"]:.3f} | {m["bbox_mAP_50"]:.3f} | {m["bbox_mAP_75"]:.3f} |')
    lines += ['', '| Subtype | GT (% total) | Images (% split) | '+' | '.join(name+' AP / R50 / R75' for name in names)+' |',
              '|---|---:|---:|'+'---:|'*len(names)]
    for g in groups:
        c=counts[g]
        line=f'| {g} | {c["gt"]} ({c["gt"]/len(rows):.2%}) | {c["images"]} ({c["images"]/len(images):.2%}) |'
        for name in names:
            m=arms[name]['metrics'][g]
            line+=f' {m["map"]:.6f} / {m["recall50"]:.6f} / {m["recall75"]:.6f} |'
        lines.append(line)
    lines += ['', 'Only freight_car is held out of fine-tuning. Aggregate gains must be checked '
        'against its results and the seen-group tradeoff; this table alone cannot attribute '
        'changes to semantic commonality or individuality.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':
    main()

"""Coarse-category AP with non-target annotations ignored at ordinary IoU.

All predictions are retained. There is no filtering by image GT categories.
A non-target fine label can absorb detections, but never creates true positives.
"""
import argparse,copy,json,pickle,contextlib,io,os
from pathlib import Path
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
ROOT=Path(__file__).resolve().parent
DATA=Path('/storage/disk1/ywj/data/transport_open_set/transport_open_set')
REPO_GROUPS=ROOT.parents[1]/'reference/evaluation_groups.json'
class GroupEval(COCOeval):
    def _prepare(self):
        super()._prepare()
        for rows in self._gts.values():
            for g in rows:
                g['ignore']=bool(g.get('iscrowd',0) or g.get('group_ignore',False))

def evaluate(results,annotation,output,selected_groups=None):
    dataset=json.loads(Path(annotation).read_text())
    groups_path=os.environ.get('SOAR_EVAL_GROUPS') or (
        REPO_GROUPS if REPO_GROUPS.is_file() else DATA/'evaluation_groups.json')
    groups=json.loads(Path(groups_path).read_text())
    seen=set(groups['seen_leaf_category_ids']); unseen=set(groups['unseen_leaf_category_ids'])
    assert len(results)==len(dataset['images'])
    report=dict(protocol='Three coarse outputs. AP at IoU .50:.95; maxDets=1500; all images and predictions retained. Out-of-group GT ignored using ordinary IoU, not crowd IoA. No GT-assisted prediction filtering.',groups={})
    targets={
        'all':lambda a:True,
        'seen':lambda a:a.get('level2_category_id') in seen,
        'unseen':lambda a:a.get('level2_category_id') in unseen,
        'coarse_only':lambda a:a.get('level2_category_id') is None,
        'intermediate':lambda a:a.get('level2_category_id') is not None and a.get('level2_category_id') not in seen|unseen}
    if selected_groups is not None:
        targets={name:targets[name] for name in selected_groups}
    # Bound memory by evaluating one coarse class at a time.
    for ci,name in enumerate(('vehicle','ship','plane'),1):
        truth=[a for a in dataset['annotations'] if a['category_id']==ci]
        detections=[]
        for image,pred in zip(dataset['images'],results):
            assert len(pred)==3
            for x1,y1,x2,y2,score in pred[ci-1]:
                detections.append(dict(image_id=image['id'],category_id=ci,bbox=[float(x1),float(y1),float(x2-x1),float(y2-y1)],score=float(score)))
        gt=COCO()
        gt.dataset=dict(images=dataset['images'],categories=[dataset['categories'][ci-1]],annotations=copy.deepcopy(truth),info={})
        gt.createIndex()
        if detections:
            dt=gt.loadRes(detections)
        else:
            dt=COCO();dt.dataset=dict(images=dataset['images'],categories=gt.dataset['categories'],annotations=[]);dt.createIndex()
        for group,belongs in targets.items():
            for a in gt.dataset['annotations']: a['group_ignore']=not belongs(a)
            count=sum(belongs(a) and not a.get('iscrowd',0) for a in truth)
            if not count:
                report['groups'].setdefault(group,{})[name]=dict(gt=0,AP=None,AP50=None,AP75=None,AR=None)
                continue
            ev=GroupEval(gt,dt,'bbox')
            ev.params.catIds=[ci]
            ev.params.areaRng=[[0,1e10]];ev.params.areaRngLbl=['all']
            ev.params.maxDets=[1500]
            ev.evaluate();ev.accumulate()
            p=ev.eval['precision'][:,:,0,0,0]
            r=ev.eval['recall'][:,0,0,0]
            avg=lambda a:float(a[a>=0].mean()) if (a>=0).any() else None
            row=dict(gt=int(count),AP=avg(p),AP50=avg(p[0]),AP75=avg(p[5]),AR=avg(r),recall50=avg(r[:1]))
            report['groups'].setdefault(group,{})[name]=row
            print('GROUP_METRIC',group,name,json.dumps(row),flush=True)
            del ev
        del dt,gt,detections
    for group,rows in report['groups'].items():
        rows['macro']={k:float(np.mean([r[k] for r in rows.values() if r[k] is not None])) for k in ('AP','AP50','AP75','AR') if any(r[k] is not None for r in rows.values())}
    Path(output).write_text(json.dumps(report,indent=2))
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument('predictions');p.add_argument('--annotation',default=str(ROOT/'assets/test.json'));p.add_argument('--output',required=True);a=p.parse_args()
    with open(a.predictions,'rb') as f:results=pickle.load(f)
    evaluate(results,a.annotation,a.output)
if __name__=='__main__':main()

import unittest,json,copy
from pathlib import Path
import numpy as np
import torch
from mmcv import Config
from pycocotools.coco import COCO
from transport_migration.evaluate import GroupEval
from transport_migration.model import TransportDataset,TransportEvenHead
from mmdet.models.SLIP_RS.slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead
ROOT=Path(__file__).resolve().parent
class ProtocolTests(unittest.TestCase):
    def test_non_target_is_ignore_without_crowd_ioa(self):
        gt=COCO();gt.dataset=dict(info={},images=[dict(id=1,width=100,height=100)],categories=[dict(id=1,name='vehicle')],annotations=[
            dict(id=1,image_id=1,category_id=1,bbox=[0,0,10,10],area=100,iscrowd=0,group_ignore=False),
            dict(id=2,image_id=1,category_id=1,bbox=[20,20,50,50],area=2500,iscrowd=0,group_ignore=True)])
        gt.createIndex()
        dt=gt.loadRes([dict(image_id=1,category_id=1,bbox=b,score=s) for b,s in [([20,20,50,50],.99),([0,0,10,10],.9),([30,30,5,5],.8)]])
        ev=GroupEval(gt,dt,'bbox');ev.params.areaRng=[[0,1e10]];ev.params.maxDets=[1500];ev.evaluate();ev.accumulate()
        e=ev.evalImgs[0]
        self.assertEqual(e['dtIgnore'][0].tolist(),[True,False,False])
        self.assertEqual(int((e['dtMatches'][0]>0).sum()),2)
        self.assertEqual(gt.anns[2]['iscrowd'],0)

    def test_dataset_coarse_only_preserved_and_fine_unknown(self):
        cfg=Config.fromfile(str(ROOT/'train.py'))
        d=TransportDataset(ann_file=str(ROOT/'assets/smoke_train.json'),pipeline=[],classes=('vehicle','ship','plane'),filter_empty_gt=False)
        seen_labels=set();unknown=0
        for i in range(len(d)):
            info=d.get_ann_info(i)
            seen_labels.update(info['labels'].tolist());unknown+=int((info['domains']<0).sum())
        self.assertEqual(seen_labels,{0,1,2});self.assertGreater(unknown,0)

    def make_head(self):
        cfg=Config.fromfile(str(ROOT/'train.py'))
        kw=cfg.model.roi_head.bbox_head.copy();kw.pop('type')
        return TransportEvenHead(**kw)

    def test_reference_loss_parity_and_missing_fine_mask(self):
        torch.manual_seed(3407)
        h=self.make_head()
        embeddings=[torch.randn(6,512,requires_grad=True)]
        labels=[torch.tensor([0,0,0,0,1,1])]
        assigned=[torch.tensor([0,1,2,3])]
        domains=[torch.tensor([0,1,2,3])]
        quality=[torch.ones(4)]
        texts=torch.nn.functional.normalize(torch.randn(12,512),dim=-1)
        anchors=dict(generic=texts[0],background=texts[1],domain=texts[2:],domain_residual=texts[2:],domain_group_map=torch.arange(10))
        scores=[torch.randn(6,2)]
        kwargs=dict(intraorth_embedding_list=embeddings)
        expected=SLIP_RS_FCBBoxHead.loss_dosl(h,embeddings,scores,labels,assigned,domains,anchors,None,embeddings,quality,**kwargs)
        actual=h.loss_dosl(embeddings,scores,labels,assigned,domains,anchors,None,embeddings,quality,**kwargs)
        torch.testing.assert_close(actual['loss_dosl_con'],expected['loss_dosl_con'])
        torch.testing.assert_close(actual['loss_dosl_intraorth'],expected['loss_dosl_intraorth'])
        unknown=h.loss_dosl(embeddings,scores,labels,assigned,[torch.full((4,),-1)],anchors,None,embeddings,quality,**kwargs)
        self.assertEqual(float(unknown['loss_dosl_intraorth']),0)
        torch.testing.assert_close(unknown['loss_dosl_con'],actual['loss_dosl_con'])
        self.assertGreater(float(unknown['loss_dosl_con']),0)
        # Mixed fine/coarse targets: the positive-box list must never receive
        # background indices when some positive fine labels are missing.
        mixed=h.loss_dosl(embeddings,scores,labels,assigned,
            [torch.tensor([0,-1,2,-1])],anchors,None,embeddings,quality,
            pos_gt_bboxes_list=[torch.randn(4,4)],**kwargs)
        torch.testing.assert_close(mixed['loss_dosl_con'],actual['loss_dosl_con'])
        self.assertTrue(torch.isfinite(mixed['loss_dosl_intraorth']))
if __name__=='__main__':unittest.main()

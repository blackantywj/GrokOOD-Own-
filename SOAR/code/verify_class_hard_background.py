"""Regression checks for class ranking and full-image paired axis refresh."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import numpy as np
import torch
from class_hard_background import background_candidates, select_per_class
import singlehead_class_axis_hook as hook_module


def main():
    torch.set_num_threads(1)
    checks = []
    boxes = torch.tensor([[0.,0.,2.,2.], [5.,5.,7.,7.], [10.,10.,12.,12.], [20.,20.,22.,22.]])
    gt = boxes[[0,2]]  # Exclude annotations of ANY coarse category.
    torch.testing.assert_close(background_candidates(boxes, gt), boxes[[1,3]])
    torch.testing.assert_close(background_candidates(boxes, gt[:0]), boxes)
    assert background_candidates(boxes[:0], gt).shape == (0,4)
    checks.append('background excludes overlap with every annotated class; empty inputs supported')
    logits = torch.tensor([[1.,9.,3.,100.], [7.,2.,4.,-50.], [6.,1.,8.,0.]])
    ids = select_per_class(logits, 1)
    assert [v.item() for v in ids] == [1,0,2]
    assert [v.tolist() for v in select_per_class(torch.zeros(3,4),2)] == [[0,1]]*3
    assert all(len(v)==0 for v in select_per_class(logits[:0]))
    checks.append('three class logits independently choose distinct hard negatives; no RPN/background-logit ranking')

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp); cache = root/'old'; hard = root/'hard'
        cache.mkdir();hard.mkdir()
        torch.manual_seed(3407)
        vectors = torch.nn.functional.normalize(torch.randn(12,512),dim=-1)
        rows, hard_rows = [], []
        expected = [torch.zeros(512,512,dtype=torch.float64) for _ in range(3)]
        for i in range(3):
            pos_id = i
            neg_ids = [3+3*i+c for c in range(3)]
            box = lambda idx: torch.tensor([[float(idx),0.,float(idx)+1,1.]])
            rows.append(dict(info={'id':i},labels=torch.tensor([i+1]),boxes=box(pos_id),positive_features=vectors[[pos_id]]))
            hard_rows.append(dict(image_id=i,class_negatives=[box(j) for j in neg_ids],class_negative_features=[vectors[[j]] for j in neg_ids]))
            for c in range(3):
                v=vectors[neg_ids[c]].double();expected[c] += torch.outer(v,v)/6
                if c==i:
                    v=vectors[pos_id].double();expected[c] += torch.outer(v,v)/2
        torch.save(rows,cache/'rows.pth');torch.save(hard_rows,hard/'rows.pth')
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.dummy=torch.nn.Parameter(torch.zeros(1))
                self.roi_head=torch.nn.Module();self.roi_head.bbox_head=torch.nn.Module()
        model=Model();head=model.roi_head.bbox_head
        for key in ['pos_protos','neg_protos','axes']:
            head.register_buffer('frozen_visual_class_'+key,torch.nn.functional.normalize(torch.randn(3,512),dim=-1))
        head.register_buffer('frozen_visual_class_scales',torch.tensor([.2,.3,.4]))
        original_scales=head.frozen_visual_class_scales.clone()
        hook=hook_module.SingleHeadClassAxisRefreshHook(str(cache),'unused','unused',str(hard),500)
        hook.audit={'shards':['rows.pth'],'positive_images':[1,1,1]}
        hook.axis_payload={'background_images':[3,3,3]};hook.cfg=None;hook.roi=model.roi_head;hook.head=head
        captured=[]
        hook_module.image_features=lambda *args:(None,None,None)
        hook_module.embeddings=lambda roi,features,boxes:vectors[boxes[:,0].long()]
        def rotation(cross):
            captured.append(torch.from_numpy(cross.copy()))
            return np.eye(512),512
        hook_module.rotation_from_cross=rotation
        runner=SimpleNamespace(model=model,iter=498,work_dir=str(root),logger=SimpleNamespace(info=lambda *args:None))
        hook.after_train_iter(runner);assert not captured
        runner.iter=499;hook.after_train_iter(runner)
        assert len(captured)==3
        for actual,wanted in zip(captured,expected):torch.testing.assert_close(actual,wanted)
        assert model.training
        torch.testing.assert_close(head.frozen_visual_class_scales,original_scales)
        runner.iter=500;hook.after_train_iter(runner);assert len(captured)==3
        hook.after_run(runner)
        saved=json.loads((root/'single_head_class_axis_refresh.json').read_text())
        assert saved['background_images']==[3,3,3]
        checks.append('actual refresh hook includes backgrounds on images WITHOUT class GT; independent per-class boxes; foreground/background each weight 0.5')
        checks.append('refresh runs only at step500, preserves scales, restores training mode, and writes correct background counts')
    work=Path(__file__).resolve().parents[1]
    record={'status':'passed','checks':checks}
    (work/'hard_background_tests.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()

"""Threshold, competing background score, NMS order and empty-image regression checks."""
from pathlib import Path
import json
import torch
from class_hard_background import select_highconfidence_per_class, background_candidates


def main():
    torch.set_num_threads(1)
    boxes=torch.tensor([[0.,0.,10.,10.], [1.,1.,11.,11.], [30.,0.,40.,10.],
                        [50.,0.,60.,10.], [70.,0.,80.,10.], [90.,0.,100.,10.]])
    logits=torch.tensor([[4.,-2.,-2.,0.], [3.,-2.,-2.,0.], [0.,-2.,-2.,-1.],
                         [5.,-2.,-2.,6.], [-.001,-2.,-2.,-5.], [-2.,2.,2.,0.]])
    ids=select_highconfidence_per_class(boxes,logits)
    assert [v.tolist() for v in ids]==[[0,2],[5],[5]]
    checks=['probability=0.5 accepted, below 0.5 excluded, background-winning high class score excluded',
            'NMS removes overlapping duplicate before cap; no low-score fill',
            'same ROI may qualify independently for multiple foreground classes']
    tied=logits.clone();tied[2,3]=0
    assert select_highconfidence_per_class(boxes,tied)[0].tolist()==[0]
    assert all(len(v)==0 for v in select_highconfidence_per_class(boxes,torch.full((6,4),-1.)))
    assert all(len(v)==0 for v in select_highconfidence_per_class(boxes[:0],logits[:0]))
    many=torch.tensor([[float(i*20),0.,float(i*20+10),10.] for i in range(20)])
    scores=torch.zeros(20,4);scores[:,:3]=1;scores[:,3]=-1
    assert [v.tolist() for v in select_highconfidence_per_class(many,scores)]==[list(range(16))]*3
    # Qualification and NMS occur on the FULL candidate pool, before truncation.
    duplicate=boxes[[0]].repeat(18,1);tail=boxes[[2]]
    pool=torch.cat([duplicate,tail]);ls=torch.full((19,4),-1.);ls[:,0]=torch.arange(19,0,-1.)
    assert select_highconfidence_per_class(pool,ls)[0].tolist()==[0,18]
    checks.extend(['strict class>background handles equality; empty inputs/no eligible image remain empty',
                   'stable ties and max16 cap; qualified lower-ranked candidate survives duplicate suppression'])
    filtered=background_candidates(boxes,boxes[[0,5]])
    assert len(filtered)==3
    checks.append('IoU-zero against all annotated classes remains required')
    record={'status':'passed','checks':checks}
    (Path(__file__).resolve().parents[1]/'highconfidence_background_tests.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record,indent=2))


if __name__=='__main__':main()

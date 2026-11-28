"""Reuse the audited partition observer with explicit FIXED IntraOrth provenance.

Partition geometry still moves; its rotated prototypes must never be labeled
as actual IntraOrth targets. No changes to training outputs or optimizer protocol.
"""
import json
from pathlib import Path
import sys
import torch


def main():
    from mmcv import Config
    from mmdet.models.SLIP_RS.prototype_adaptive_partition_head import PrototypeAdaptivePartitionBBoxHead
    from train_with_partition_export import main as unchanged_export
    cfg=Config.fromfile(sys.argv[1])
    forward=PrototypeAdaptivePartitionBBoxHead.forward_test
    saved=[]
    def provenance(head,*args,**kwargs):
        assert type(head).__name__=='PrototypePartitionFixedAxisBBoxHead'
        anchors=torch.stack((head.frozen_visual_pos_proto,head.frozen_visual_neg_proto,
                             head.frozen_visual_task_axis)).detach().cpu()
        if not saved:
            saved.append(anchors.clone())
        else:
            torch.testing.assert_close(anchors,saved[0],atol=0,rtol=0)
        return forward(head,*args,**kwargs)
    PrototypeAdaptivePartitionBBoxHead.forward_test=provenance
    try:
        unchanged_export()
    finally:
        PrototypeAdaptivePartitionBBoxHead.forward_test=forward
    assert len(saved)==1
    path=Path(cfg.work_dir)/'partition_counterfactual.json'
    result=json.loads(path.read_text())
    result['partition_prototypes']=result.pop('effective_prototypes')
    result['intraorth_target_prototypes']=saved[0].tolist()
    result['intraorth_target_provenance']='fixed original visual anchors; not partition prototypes'
    path.write_text(json.dumps(result,indent=2))
    print('FIXED_INTRAORTH_TARGET_PROVENANCE_EXPORTED',flush=True)


if __name__=='__main__':
    main()

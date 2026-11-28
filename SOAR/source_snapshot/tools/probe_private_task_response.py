"""Actual-head task-coordinate sensitivity; not an AP or semantic proof."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import torch


def measure(candidate=False):
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(root/'tests'))
    from test_prototype_head_integration import PrototypeHeadIntegrationTest
    from mmdet.models.SLIP_RS.prototype_common_upstream_head import PrototypeCommonUpstreamBBoxHead
    if candidate:
        from mmdet.models.SLIP_RS.prototype_anchored_increment_head import PrototypeAnchoredIncrementBBoxHead
        head_type = PrototypeAnchoredIncrementBBoxHead
    else:
        head_type = PrototypeCommonUpstreamBBoxHead
    f = PrototypeHeadIntegrationTest()
    f.setUp()
    try:
        f.text[1] = f.text[0].clone()
        torch.manual_seed(3407)
        head = head_type(**f.arguments)
        before = head(f.feature,f.text,f.rois)
        ref_before = f.reference(f.feature,f.text,f.rois)
        direction = torch.nn.functional.normalize(f.text[0][0],dim=0)
        with torch.no_grad():
            head.fc_cls.bias.add_(.02*direction)
            f.reference.fc_cls.bias.add_(.02*direction)
        after = head(f.feature,f.text,f.rois)
        ref_after = f.reference(f.feature,f.text,f.rois)
        return dict(head=head_type.__name__,private_bias_task_perturbation=.02,
            max_score_change=float((torch.cat(after[0])-torch.cat(before[0])).abs().max()),
            original_unsplit_max_score_change=float((torch.cat(ref_after[0])-torch.cat(ref_before[0])).abs().max()),
            max_embedding_change=float((torch.cat(after[2])-torch.cat(before[2])).abs().max()),
            bbox_identical=bool(torch.equal(before[1],after[1])),
            scope='Tiny deterministic actual-head fixture, frozen common branch during perturbation. Tests path visibility, not whether a direction is useful or AP causality.')
    finally:
        f.doCleanups()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate',action='store_true')
    parser.add_argument('--require-response',action='store_true')
    args = parser.parse_args()
    result = measure(args.candidate)
    root = Path(__file__).resolve().parents[1]
    path = root/'docs'/('private_task_response_'+('anchored' if args.candidate else 'replacement')+'_20260927.json')
    payload = dict(date=datetime.now().astimezone().isoformat(),command=' '.join(sys.argv),result=result)
    with path.open('x') as f:
        json.dump(payload,f,indent=2)
    print(json.dumps(payload,indent=2))
    if args.require_response and result['max_score_change'] < 1e-5:
        raise SystemExit('Task-coordinate perturbation was removed by composition')


if __name__ == '__main__':
    main()

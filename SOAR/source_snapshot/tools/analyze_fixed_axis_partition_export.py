"""Audit the actual IntraOrth targets separately from learned partition geometry."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from analyze_adaptive_anchor_export import anchor_geometry
from diagnose_prototype_predictions import sha256


def verify_geometry(original, exported):
    if exported['intraorth_target_provenance'] != 'fixed original visual anchors; not partition prototypes':
        raise ValueError('Missing explicit fixed-target provenance')
    target = np.asarray(exported['intraorth_target_prototypes'], dtype=np.float32)
    original = np.asarray(original, dtype=np.float32)
    if target.shape != original.shape or not np.array_equal(target, original):
        raise ValueError('Actual IntraOrth target differs from original frozen prototype bank')
    return dict(actual_intraorth_targets_bitwise_original=True,
        actual_intraorth_targets=anchor_geometry(original, target),
        partition_geometry=anchor_geometry(original, exported['partition_prototypes']))


def main():
    import torch
    from torch.nn import functional as F
    from mmcv import Config
    parser=argparse.ArgumentParser()
    parser.add_argument('work_dir',type=Path)
    args=parser.parse_args()
    work=args.work_dir.resolve()
    audit_path=work/'protocol_audit.json'
    audit=json.loads(audit_path.read_text())
    assert audit['status']=='completed'
    configs=list(work.glob('slip-rs*.py'))
    assert len(configs)==1
    cfg=Config.fromfile(str(configs[0]))
    bank=Path(cfg.model.roi_head.bbox_head.dosl_visual_axis_path)
    assert audit['hashes'][str(bank)]==sha256(bank)
    source=torch.load(bank,map_location='cpu',weights_only=False)
    original=torch.stack([F.normalize(source[k].float().reshape(-1),dim=0,eps=1e-6)
                          for k in ('pos_proto','neg_proto','axis')]).numpy()
    cf_path=work/'partition_counterfactual.json'
    cf=json.loads(cf_path.read_text())
    assert cf['images']==1503 and cf['parameters_never_mutated'] and cf['factual_pre_nms_and_nms_exact']
    geometry=verify_geometry(original,cf)
    ann=Path(cfg.data.train.ann_file)
    data=json.loads(ann.read_text())
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_fixed_axis_partition_geometry_'+now.strftime('%Y%m%d_%H%M%S'))
    result=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=cfg.data.train.img_prefix,
        annotation=str(ann),split='train prototype bank',images=len(data['images']),gt=len(data['annotations']),
        work_dir=str(work),geometry=geometry,factual_metrics=cf['factual_metrics'],
        fixed_partition_counterfactual_metrics=cf['disabled_metrics'],
        hashes={str(p):sha256(p) for p in (Path(__file__),configs[0],ann,bank,cf_path,audit_path)},
        caveat='Partition prototypes are learned geometric anchors, not empirical updated means or actual IntraOrth targets. No test labels are used to fit them. Movement is not evidence of improved generalization.')
    prefix.with_suffix('.json').write_text(json.dumps(result,indent=2))
    lines=['# Fixed IntraOrth targets versus learned partition geometry','',
        'Date: '+result['date'],'Dataset: '+result['dataset_root'],'Annotation: '+str(ann),
        'Split: '+result['split'],'Command: '+result['command'],
        f'Training images: {result["images"]}; annotations: {result["gt"]}.',result['caveat'],'',
        'Actual IntraOrth target tensors are bitwise identical to the normalized original bank.','',
        '| Anchor | Partition angle to original | Partition cosine to original |',
        '|---|---:|---:|']
    for name,row in geometry['partition_geometry']['anchors'].items():
        lines.append(f'| {name} | {row["angle_degrees"]:.6f} | {row["cosine"]:.10f} |')
    lines += ['',f'Factual AP1500 (rounded): {cf["factual_metrics"]["bbox_mAP"]}.',
        f'Same weights with fixed original partition: {cf["disabled_metrics"]["bbox_mAP"]}.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(prefix.with_suffix('.md'))


if __name__=='__main__':
    main()

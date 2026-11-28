"""Full-precision geometry of saved, actually evaluated adaptive anchors."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from diagnose_prototype_predictions import sha256


def anchor_geometry(initial,final):
    initial,final=np.asarray(initial,dtype=float),np.asarray(final,dtype=float)
    if initial.shape!=final.shape or initial.ndim!=2 or initial.shape[0]!=3:
        raise ValueError('Require foreground/background/axis rows with identical shapes')
    if not np.isfinite(initial).all() or not np.isfinite(final).all():
        raise ValueError('Finite anchors required')
    a=initial/np.maximum(np.linalg.norm(initial,axis=1,keepdims=True),1e-12)
    b=final/np.maximum(np.linalg.norm(final,axis=1,keepdims=True),1e-12)
    cosine=np.clip(np.sum(a*b,axis=1),-1,1)
    return dict(anchors={name:dict(cosine=float(cosine[i]),
        angle_degrees=float(np.degrees(np.arccos(cosine[i]))),
        normalized_chord=float(np.linalg.norm(a[i]-b[i])),
        initial_norm=float(np.linalg.norm(initial[i])),final_norm=float(np.linalg.norm(final[i])))
        for i,name in enumerate(('foreground','background','axis'))},
        initial_fg_bg_cosine=float(a[0]@a[1]),final_fg_bg_cosine=float(b[0]@b[1]),
        gram_max_error=float(np.abs(initial@initial.T-final@final.T).max()))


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
    source=torch.load(bank,map_location='cpu')
    original=torch.stack([F.normalize(source[k].float().reshape(-1),dim=0,eps=1e-6)
                          for k in ('pos_proto','neg_proto','axis')]).numpy()
    counterfactual=work/'partition_counterfactual.json'
    if not counterfactual.exists():
        counterfactual=work/'transport_counterfactual.json'
    exported=json.loads(counterfactual.read_text())
    assert exported['images']==1503 and exported['parameters_never_mutated']
    values=anchor_geometry(original,exported['effective_prototypes'])
    annotations=Path(cfg.data.train.ann_file)
    data=json.loads(annotations.read_text())
    now=datetime.now().astimezone()
    base=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_adaptive_anchor_geometry_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Geometry of original TRAINING prototype bank versus anchors exported from the '
        'actual Polyak-evaluated model. No test labels fit the anchors. The final trained '
        'features are not the same as the earlier drift-repeat cache; the angle cannot '
        'be interpreted as residual drift correction or a predicted AP gain. '
        'Learned geometric anchors are not re-estimated data means. Gram preservation '
        'does not imply semantic preservation or better ranking.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),work_dir=str(work),
        dataset_root=cfg.data.train.img_prefix,annotation=str(annotations),split='train prototype bank',
        train_images=len(data['images']),train_annotations=len(data['annotations']),
        prototype_source=str(bank),evaluated_images=exported['images'],geometry=values,
        factual_metrics=exported['factual_metrics'],counterfactual_metrics=exported['disabled_metrics'],
        caveat=caveat,hashes={str(p):sha256(p) for p in (Path(__file__),bank,counterfactual,audit_path,annotations,configs[0])})
    base.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Evaluated adaptive prototype geometry','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Split: '+payload['split'],'Command: '+payload['command'],
        f'Training annotations: {payload["train_annotations"]}; images: {payload["train_images"]}.',caveat,'',
        '| Anchor | Cosine to initial | Angle (degrees) | Unit chord | Initial/final norm |',
        '|---|---:|---:|---:|---:|']
    for name,r in values['anchors'].items():
        lines.append(f'| {name} | {r["cosine"]:.10f} | {r["angle_degrees"]:.6f} | {r["normalized_chord"]:.8f} | '
                     f'{r["initial_norm"]:.8f}/{r["final_norm"]:.8f} |')
    lines += ['',f'FG/BG cosine: {values["initial_fg_bg_cosine"]:.10f} -> {values["final_fg_bg_cosine"]:.10f}.',
        f'Max Gram error: {values["gram_max_error"]:.10g}.','',
        'Read alongside the same-weight AP ablation: nonzero anchor movement only confirms '
        'that the module was active, not that its direction was useful.','']
    base.with_suffix('.md').write_text('\n'.join(lines))
    print(base.with_suffix('.md'),flush=True)


if __name__=='__main__':
    main()

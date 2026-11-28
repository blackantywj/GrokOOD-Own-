"""Reuse identical class hard-background axes and full-training RMS scales."""
import hashlib
import json
from pathlib import Path
import torch
from mmcv import Config
from transport_migration.full_train_axes import digest, atomic_json

WORK=Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(1)
    request=json.loads((WORK/'request.json').read_text())
    producer=Path(request['background_producer'])
    source=Path(request['source_experiment'])
    audit=json.loads((Path(request['hard_background_cache'])/'complete.json').read_text())
    payload=torch.load(producer/'class_visual_axes.pth',map_location='cpu',weights_only=False)
    old=torch.load(source/'class_visual_axes.pth',map_location='cpu',weights_only=False)
    producer_source=Path(json.loads((producer/'request.json').read_text())['source_experiment'])
    producer_old=torch.load(producer_source/'class_visual_axes.pth',map_location='cpu',weights_only=False)
    cfg=Config.fromfile(str(WORK/'config.py'))
    assert cfg.model.roi_head.bbox_head.get('class_scale_policy','full_train')=='full_train'
    assert cfg.model.roi_head.bbox_head.dosl_lambda_intraorth==.05
    assert not cfg.model.roi_head.bbox_head.dosl_intraorth_local_gradient_protection
    assert audit['annotation_sha256']==payload['annotation_sha256']==old['annotation_sha256']==digest(cfg.data.train.ann_file)
    assert audit['checkpoint_sha256']==payload['checkpoint_sha256']==old['checkpoint_sha256']==digest(cfg.load_from)
    assert payload['background_images']==audit['background_images']
    assert payload['positive_images']==old['positive_images']
    assert torch.equal(payload['pos_proto'],old['pos_proto'])
    for key in ['pos_proto','axes','scales']:
        assert torch.equal(old[key],producer_old[key]), key
    assert payload['scale_policy']==old['scale_policy']
    assert payload['scales'].shape==(3,) and torch.isfinite(payload['scales']).all() and (payload['scales']>0).all()
    payload['axis_source_experiment']=str(producer)
    torch.save(payload,WORK/'class_visual_axes.pth')
    meta={k:v for k,v in payload.items() if not torch.is_tensor(v)}
    meta.update(scales=payload['scales'].tolist(),axis_norms=payload['axes'].norm(dim=-1).tolist(),
        sha256=hashlib.sha256((WORK/'class_visual_axes.pth').read_bytes()).hexdigest(),
        foreground_bitwise_equal=True,hard_background_axes_shared_with=str(producer))
    atomic_json(WORK/'class_visual_axes.json',meta)
    print(json.dumps(meta,indent=2),flush=True)


if __name__=='__main__':main()

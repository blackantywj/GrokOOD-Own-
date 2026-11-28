"""Evaluate the unmodified foundation weights with the matched three binary prompts."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from mmcv import Config
from mmcv.runner import load_checkpoint, wrap_fp16_model, set_random_seed
from mmdet.datasets import build_dataset, build_dataloader
from mmdet.models import build_detector
from mmdet.utils import build_dp, setup_multi_processes
from transport_migration.compat import install
from transport_migration.evaluate import evaluate

ROOT = Path(__file__).resolve().parent

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    install()
    cfg = Config.fromfile(str(ROOT/'baseline_test5.py'))
    work = ROOT.parent/'work_dirs/sliprs_original_test5_20261019'
    work.mkdir(exist_ok=True)
    assert not (work/'predictions.pkl').exists(), 'Do not overwrite previous predictions'
    audit = json.loads((ROOT/'assets/test5_seed3407_audit.json').read_text())
    assert digest(cfg.data.test.ann_file) == audit['subset_sha256']
    cfg.work_dir = str(work)
    cfg.custom_hooks = []
    cfg.evaluation = dict(metric='bbox')
    cfg.dump(str(work/'config.py'))
    setup_multi_processes(cfg)
    set_random_seed(3407, deterministic=True)
    dataset = build_dataset(cfg.data.test)
    expected_ids = [i['id'] for i in json.loads(Path(cfg.data.test.ann_file).read_text())['images']]
    assert dataset.img_ids == expected_ids
    assert len(dataset) == 1070 and sorted(dataset.img_ids) == audit['image_ids']
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=2, dist=False, shuffle=False)
    model = build_detector(cfg.model)
    model.init_weights()
    checkpoint = load_checkpoint(model, cfg.load_from, map_location='cpu')
    source = checkpoint['state_dict']
    source = {k.removeprefix('module.'): v for k,v in source.items()}
    # The wrapper clones the original binary head for three coarse prompts;
    # no tuned detector parameters or new inference modules are permitted.
    checked = 0
    for name,param in model.named_parameters():
        key = name
        for index in (0,1):
            prefix = f'extra_roi_heads.{index}.'
            if key.startswith(prefix): key = 'roi_head.' + key[len(prefix):]
        if key.startswith(('backbone.','neck.','rpn_head.')) or any(
                piece in key for piece in ('bbox_head.shared_fcs.','bbox_head.fc_cls.',
                                          'bbox_head.fc_reg.','bbox_head.logit_scale')):
            assert key in source, key
            torch.testing.assert_close(param.detach().cpu(), source[key], atol=0, rtol=0)
            checked += 1
    for head in model.branches:
        assert type(head.bbox_head).__name__ == 'SLIP_RS_FCBBoxHead'
        assert not head.bbox_head.use_dosl
    del checkpoint,source
    wrap_fp16_model(model)
    model = build_dp(model, 'cuda', device_ids=[0]).eval()
    results = []
    started = time.time()
    with torch.no_grad():
        for index,data in enumerate(loader,1):
            results.extend(model(return_loss=False,rescale=True,**data))
            if index%100 == 0 or index==len(loader):
                print('ORIGINAL_TEST5',index,'/',len(dataset),'seconds',round(time.time()-started,1),flush=True)
    with (work/'predictions.pkl').open('xb') as stream:
        pickle.dump(results,stream,protocol=4)
    report = evaluate(results,cfg.data.test.ann_file,work/'metrics.json')
    provenance = dict(checkpoint=cfg.load_from, checkpoint_sha256=digest(cfg.load_from),
        annotation=cfg.data.test.ann_file, annotation_sha256=audit['subset_sha256'],
        image_ids=dataset.img_ids,images=len(dataset),trained=False,
        verified_original_parameter_tensors=checked,
        protocol='Original foundation weights; independent vehicle/ship/plane binary prompts, identical to baseline evaluation; no IntraOrth, CON, Polyak or fine tuning',
        score_thr=cfg.model.test_cfg.rcnn.score_thr,nms=cfg.model.test_cfg.rcnn.nms,
        status='completed',metrics=str(work/'metrics.json'))
    (work/'completed.json').write_text(json.dumps(provenance,indent=2))
    print('ORIGINAL_TEST5_COMPLETE',json.dumps(report['groups']['all']),flush=True)

if __name__ == '__main__':
    main()

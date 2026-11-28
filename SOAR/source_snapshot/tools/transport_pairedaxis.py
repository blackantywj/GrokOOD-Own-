"""Dataset-specific configuration and training-only prototype construction."""
import copy
import json
from pathlib import Path
import pprint
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config
from mmcv.runner import load_checkpoint, set_random_seed
from mmdet.models import build_detector
from build_hard_negative_visual_axis import resize_norm_pad, select_hard_background
from mmdet.core import bbox2roi
from prepare_transport_open_set import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'work_dirs/sliprs_l_vehicle_freight_pairedaxis_polyak_e1_20261009/slip-rs_convnext-l_vehicle_freight_pairedaxis_polyak_e1_20261009.py'


def dump_config(cfg, path):
    Path(path).write_text('\n'.join(k + ' = ' + pprint.pformat(v, width=100)
                                  for k, v in cfg._cfg_dict.to_dict().items()) + '\n')


def make_config(work, task, artifacts, output):
    work, artifacts, output = map(lambda p: Path(p).resolve(), (work, artifacts, output))
    protocol = json.loads((work / 'data/protocol.json').read_text())
    spec = next(v for v in protocol['tasks'].values() if v['name'] == task)
    cfg = Config.fromfile(str(REFERENCE))
    cfg.load_from = str(ROOT.parent / 'SLIP_RS_L.pth')
    cfg.text_encoder_checkpoint = str(ROOT / 'model_weights/vehicle_text_init.pth')
    cfg.model.text_encoder.checkpoint = cfg.text_encoder_checkpoint
    head = cfg.model.roi_head.bbox_head
    head.type = 'TransportEvenReadoutBBoxHead'
    head.dosl_generic_prompt = task
    head.dosl_domain_prompts = spec['domain_prompts']
    head.dosl_group_prompts = spec['domain_prompts']
    head.dosl_domain_group_map = list(range(len(spec['seen_ids'])))
    head.dosl_visual_axis_path = str(artifacts / 'visual_axis.pth')
    head.private_group_basis_path = str(artifacts / 'private_group_basis.json')
    for split in ('train', 'val', 'test'):
        disk_split = 'train' if split == 'train' else 'test'
        data = cfg.data[split]
        data.classes = (task,)
        data.ann_file = str(work / 'data' / task / (disk_split + '.json'))
        data.img_prefix = str(Path(protocol['source']) / disk_split / 'images')
        data.type = 'TransportCoarseDataset'
        if split != 'train':
            data.result_dir = str(output / 'evaluation')
    cfg.dataset, cfg.dataset_test = copy.deepcopy(cfg.data.train), copy.deepcopy(cfg.data.test)
    cfg._ood_test_ann = cfg.data.test.ann_file
    cfg.work_dir = str(output)
    cfg.custom_imports = dict(imports=['mmdet.models.SLIP_RS.transport_even_readout_head',
        'transport_runtime'], allow_failed_imports=False)
    cfg.custom_hooks[-1] = dict(type='TransportPairedAxisHook', priority='LOWEST',
                               bank_path=str(artifacts / 'observation_boxes.pth'),
                               config_path=str(output / 'config.py'))
    # The source experiment did not save weights. Save the averaged endpoint
    # here so the much larger new-dataset experiment can be evaluated/reused.
    cfg.checkpoint_config = dict(interval=1, max_keep_ckpts=1)
    cfg.evaluation = dict(interval=1, metric='bbox')
    cfg.data.workers_per_gpu = 2
    cfg.gpu_ids = [0]
    output.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, output / 'config.py')
    return cfg


def annotations(cfg):
    from collections import defaultdict
    data = json.loads(Path(cfg.data.train.ann_file).read_text())
    rows = defaultdict(list)
    for a in data['annotations']:
        x, y, w, h = a['bbox']
        if not a.get('iscrowd') and w >= 1 and h >= 1 and a['area'] > 0:
            rows[a['image_id']].append(a)
    return data['images'], rows


def choose_images(images, rows, count, groups):
    pools = [[] for _ in range(groups)]
    for info in images:
        for g in sorted({a['domain_id'] for a in rows[info['id']] if a['domain_id'] >= 0}):
            pools[g].append(info['id'])
    if any(not p for p in pools):
        raise ValueError('Missing training fine groups')
    chosen, used = [], set()
    for index in range(max(map(len, pools))):
        for pool in pools:
            if index < len(pool) and pool[index] not in used:
                chosen.append(pool[index]); used.add(pool[index])
                if len(chosen) == count:
                    return chosen
    return chosen


def image_inputs(cfg, info, rows, device):
    import mmcv
    image = mmcv.imread(str(Path(cfg.data.train.img_prefix) / info['file_name']))
    if image is None:
        raise FileNotFoundError(info['file_name'])
    tensor, scale, shape, padded = resize_norm_pad(image, cfg)
    boxes = torch.tensor([[a['bbox'][0], a['bbox'][1], a['bbox'][0] + a['bbox'][2],
                           a['bbox'][1] + a['bbox'][3]] for a in rows], device=device) * scale
    meta = dict(img_shape=(*shape, 3), pad_shape=(*padded, 3), ori_shape=image.shape,
                scale_factor=np.array([scale] * 4, dtype=np.float32), flip=False)
    return tensor.to(device), boxes, meta


def embedding(model, feats, boxes, factual=False, texts=None):
    head, ext = model.roi_head.bbox_head, model.roi_head.bbox_roi_extractor
    values = []
    for chunk in boxes.split(256):
        rois = bbox2roi([chunk])
        roi = ext(feats[:ext.num_inputs], rois)
        if factual:
            capture = []
            handle = head.fc_cls.register_forward_hook(lambda m, i, o: capture.append(o.detach()))
            try:
                head.forward_test(roi, texts, rois)
                assert len(capture) == 2 and torch.equal(capture[0], capture[1])
                z = capture[0]
            finally:
                handle.remove()
        else:
            z = roi.flatten(1)
            for fc in head.shared_fcs:
                z = head.relu(fc(z))
            z = head.fc_cls(z)
        values.append(F.normalize(z.float(), dim=-1, eps=1e-6).cpu())
    return torch.cat(values) if values else torch.empty(0, head.fc_cls.out_features)


def build_artifacts(cfg, destination, smoke=False):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    set_random_seed(3407, deterministic=True)
    boot = copy.deepcopy(cfg.model)
    head = boot.roi_head.bbox_head
    head.type = 'SLIP_RS_FCBBoxHead'
    head.pop('private_group_basis_path')
    head.dosl_visual_axis_path = None
    head.dosl_intraorth_mode = 'matched_square'
    head.use_dosl = False
    model = build_detector(boot)
    model.init_weights()
    load_checkpoint(model, cfg.load_from, map_location='cpu')
    model.cuda().eval().requires_grad_(False)
    images, rows = annotations(cfg)
    groups = len(head.dosl_group_prompts)
    wanted = choose_images(images, rows, 128 if smoke else 512, groups)
    wanted_set = set(wanted)
    selected = [i for i in images if i['id'] in wanted_set]
    sums, counts = torch.zeros(groups, 512, dtype=torch.float64), torch.zeros(groups, dtype=torch.long)
    neg_sum, neg_count = torch.zeros(512, dtype=torch.float64), 0
    boxes_bank = {}
    with torch.no_grad():
        texts = F.normalize(model.extract_text_embedding([head.dosl_generic_prompt], 'cuda', False).float(), dim=-1)
        for step, info in enumerate(selected, 1):
            anns = rows[info['id']]
            if not anns:
                continue
            image, boxes, meta = image_inputs(cfg, info, anns, 'cuda')
            feats = model.extract_feat(image)
            valid = torch.tensor([a['domain_id'] >= 0 for a in anns], device='cuda')
            z = embedding(model, feats, boxes[valid])
            labels = torch.tensor([a['domain_id'] for a in anns if a['domain_id'] >= 0])
            for g in labels.unique().tolist():
                sums[g] += z[labels == g].double().sum(0)
                counts[g] += int((labels == g).sum())
            negatives, _ = select_hard_background(model, feats, meta, boxes, None,
                SimpleNamespace(score_mode='rpn-objectness', bg_iou_thr=0., hard_background_per_image=16), 'cuda')
            if len(negatives):
                n = embedding(model, feats, negatives)
                neg_sum += F.normalize(n.mean(0), dim=0).double()
                neg_count += 1
                if info['id'] in wanted and valid.any():
                    boxes_bank[info['id']] = negatives.cpu()
            if step % 32 == 0 or step == len(selected):
                print(f'ARTIFACT {step}/{len(selected)} fine_boxes={int(counts.sum())} bg_images={neg_count}', flush=True)
    if not counts.gt(0).all() or not neg_count:
        raise ValueError('Insufficient training evidence for prototypes')
    means = sums / counts[:, None]
    pos = F.normalize(F.normalize(means, dim=-1).mean(0), dim=0).float()
    neg = F.normalize(neg_sum / neg_count, dim=0).float()
    axis = F.normalize(pos - neg, dim=0)
    u = torch.linalg.qr(torch.stack((axis.double(), (pos + neg).double(),
                                    texts[0].double().cpu(), texts[1].double().cpu()), 1)).Q
    contrast = (means - means.mean(0)).T
    residual = contrast - u @ (u.T @ contrast)
    left, singular, _ = torch.linalg.svd(residual, full_matrices=False)
    rank = min(groups - 1, int(torch.linalg.matrix_rank(residual)))
    q = left[:, :rank]
    q *= torch.sign(q[q.abs().argmax(0), torch.arange(rank)])[None]
    provenance = dict(split='train only', smoke=smoke, images=len(selected),
        annotation=cfg.data.train.ann_file, checkpoint=cfg.load_from,
        hashes={p: sha256(p) for p in (cfg.data.train.ann_file, cfg.load_from)},
        fine_counts=counts.tolist(), background_images=neg_count,
        observation_images=len(boxes_bank), group_map=head.dosl_domain_group_map,
        group_ids=list(range(groups)), rank=rank)
    torch.save(dict(axis=axis, pos_proto=pos, neg_proto=neg), destination / 'visual_axis.pth')
    write_json(destination / 'private_group_basis.json', dict(provenance,
        basis=q.tolist(), task_basis=u.tolist(), group_means=means.tolist()))
    torch.save(boxes_bank, destination / 'observation_boxes.pth')
    write_json(destination / 'artifact_audit.json', provenance)
    del model
    torch.cuda.empty_cache()

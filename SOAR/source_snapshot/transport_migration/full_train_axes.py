"""All-training-image visual anchors and streaming paired refresh for plain heads."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import mmcv
from mmcv import Config
from mmcv.runner import HOOKS, Hook, load_checkpoint, set_random_seed
from mmdet.models import build_detector
from mmdet.core import bbox2roi, bbox_overlaps
from build_hard_negative_visual_axis import resize_norm_pad

ROOT = Path(__file__).resolve().parent
NAMES = ('vehicle', 'ship', 'plane')

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def atomic_json(path, payload):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)

def valid_annotations(info, annotations):
    result = []
    for ann in annotations:
        x, y, w, h = ann['bbox']
        if (not ann.get('ignore', False) and not ann.get('iscrowd', False)
                and ann['area'] > 0 and w >= 1 and h >= 1
                and min(x+w, info['width']) > max(x, 0)
                and min(y+h, info['height']) > max(y, 0)):
            result.append(ann)
    return result

def boxes_for(annotations, device):
    return torch.tensor([[a['bbox'][0], a['bbox'][1], a['bbox'][0]+a['bbox'][2],
                          a['bbox'][1]+a['bbox'][3]] for a in annotations],
                        device=device, dtype=torch.float32).reshape(-1, 4)

def embeddings(roi_head, features, boxes):
    values = []
    for chunk in boxes.split(128):
        if not len(chunk):
            continue
        ext, head = roi_head.bbox_roi_extractor, roi_head.bbox_head
        value = ext(features[:ext.num_inputs], bbox2roi([chunk]))
        value, _ = head._object_style_normalize(value)
        value = value.flatten(1)
        for layer in head.shared_fcs:
            value = head.relu(layer(value))
        values.append(F.normalize(head.fc_cls(value).float(), dim=-1, eps=1e-6))
    return torch.cat(values) if values else boxes.new_empty((0, 512))

def image_features(model, cfg, info):
    image = mmcv.imread(str(Path(cfg.data.train.img_prefix) / info['file_name']))
    if image is None:
        raise FileNotFoundError(info['file_name'])
    tensor, scale, shape, padded = resize_norm_pad(image, cfg)
    device = next(model.parameters()).device
    meta = dict(ori_shape=image.shape, img_shape=(*shape, 3), pad_shape=(*padded, 3),
                scale_factor=np.array([scale]*4, dtype=np.float32), flip=False)
    return model.extract_feat(tensor.to(device)), scale, meta

def build(output, annotation):
    output.mkdir(parents=True, exist_ok=True)
    cfg = Config.fromfile(str(ROOT / 'base_extract.py'))
    data = json.loads(annotation.read_text())
    identity = dict(annotation=str(annotation.resolve()), annotation_sha256=digest(annotation),
                    checkpoint=cfg.load_from, checkpoint_sha256=digest(cfg.load_from),
                    images=len(data['images']), precision='fp32', version=1,
                    weighting='Each positive image one vote per coarse class; each background image one vote',
                    positives='All valid coarse GT including missing fine labels',
                    background='Up to 16 highest-RPN proposals per image, zero overlap with all annotated boxes',
                    split='train only', image_sampling=False)
    identity_path = output / 'identity.json'
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity, 'Cache provenance changed'
    else:
        atomic_json(identity_path, identity)
    if (output / 'complete.json').exists():
        print('FULL_AXES_ALREADY_COMPLETE', flush=True)
        return
    set_random_seed(3407, deterministic=True)
    model = build_detector(cfg.model)
    model.init_weights()
    load_checkpoint(model, cfg.load_from, map_location='cpu')
    model.cuda().eval().requires_grad_(False)
    by_image = defaultdict(list)
    for ann in data['annotations']:
        by_image[ann['image_id']].append(ann)
    positive_sum = torch.zeros(3, 512, dtype=torch.float64)
    negative_sum = torch.zeros(512, dtype=torch.float64)
    counts, box_counts = np.zeros(3, dtype=np.int64), np.zeros(3, dtype=np.int64)
    negative_images = 0
    shard_names = []
    with torch.no_grad():
        for start in range(0, len(data['images']), 128):
            shard = output / f'rows_{start:06d}.pth'
            if shard.exists():
                rows = torch.load(shard, map_location='cpu', weights_only=False)
            else:
                rows = []
                for info in data['images'][start:start+128]:
                    anns = by_image[info['id']]
                    valid = valid_annotations(info, anns)
                    features, scale, meta = image_features(model, cfg, info)
                    boxes = boxes_for(valid, 'cuda') * scale
                    labels = torch.tensor([a['category_id'] for a in valid], dtype=torch.long)
                    proposals = model.rpn_head.simple_test_rpn(features, [meta])[0][:, :4]
                    allboxes = boxes_for(anns, 'cuda') * scale
                    maximum = proposals.new_zeros(len(proposals))
                    for chunk in allboxes.split(256):
                        if len(chunk):
                            maximum = torch.maximum(maximum, bbox_overlaps(proposals, chunk).max(1).values)
                    negatives = proposals[maximum == 0][:16]
                    values = embeddings(model.roi_head, features, torch.cat((boxes, negatives)))
                    rows.append(dict(info=info, boxes=boxes.cpu(), labels=labels,
                        negatives=negatives.cpu(), positive_features=values[:len(boxes)].cpu(),
                        negative_features=values[len(boxes):].cpu()))
                tmp = shard.with_suffix('.tmp')
                torch.save(rows, tmp)
                tmp.replace(shard)
            assert [r['info']['id'] for r in rows] == [i['id'] for i in data['images'][start:start+128]]
            for row in rows:
                for ci in range(3):
                    p = row['positive_features'][row['labels'] == ci+1]
                    if len(p):
                        positive_sum[ci] += p.double().mean(0)
                        counts[ci] += 1
                        box_counts[ci] += len(p)
                n = row['negative_features']
                if len(n):
                    negative_sum += n.double().mean(0)
                    negative_images += 1
            shard_names.append(shard.name)
            atomic_json(output / 'progress.json', dict(processed_images=min(start+128, len(data['images'])),
                        total_images=len(data['images']), positive_images=counts.tolist(), boxes=box_counts.tolist()))
            print('FULL_AXES', min(start+128, len(data['images'])), '/', len(data['images']), flush=True)
    assert (counts > 0).all() and negative_images > 0
    neg = F.normalize(negative_sum, dim=0).float()
    for ci, name in enumerate(NAMES):
        pos = F.normalize(positive_sum[ci], dim=0).float()
        axis = F.normalize(pos-neg, dim=0)
        assert torch.isfinite(axis).all() and float((pos-neg).norm()) > 1e-6
        torch.save(dict(axis=axis, pos_proto=pos, neg_proto=neg, split='train only'), output / f'{name}_axis.pth')
    atomic_json(output / 'complete.json', dict(**identity, shards=shard_names,
        positive_images=counts.tolist(), positive_boxes=box_counts.tolist(), background_images=negative_images))

def rotation_from_cross(cross):
    u, singular, vt = np.linalg.svd(cross, full_matrices=True)
    rank = int((singular > np.finfo(float).eps * cross.shape[0] * singular[0]).sum())
    rotation = u[:, :rank] @ vt[:rank]
    if rank < cross.shape[0]:
        u0, v0 = u[:, rank:], vt[rank:].T
        a, _, bt = np.linalg.svd(u0.T @ v0)
        rotation += u0 @ (a @ bt) @ v0.T
    return rotation, rank

@HOOKS.register_module()
class FullTrainingPairedAxisHook(Hook):
    def __init__(self, cache, config, refresh_iter=500,
                 domain_filter_annotation=None):
        self.cache, self.config = Path(cache), config
        self.refresh_iter, self.refresh_count = refresh_iter, 0
        self.domain_filter_annotation = (
            Path(domain_filter_annotation)
            if domain_filter_annotation is not None else None)

    def before_run(self, runner):
        self.audit = json.loads((self.cache / 'complete.json').read_text())
        self.cfg = Config.fromfile(self.config)
        self.positive_images = list(self.audit['positive_images'])
        # Keep filtered fine-domain metadata for annotation consistency checks.
        # Coarse visual axes must still use every valid coarse-class box.
        self.domain_filter_by_image = None
        self.domain_filter_categories_by_image = None
        if self.domain_filter_annotation is None:
            assert digest(self.cfg.data.train.ann_file) == self.audit['annotation_sha256']
        else:
            filter_path = self.domain_filter_annotation.resolve()
            assert filter_path == Path(self.cfg.data.train.ann_file).resolve()
            assert digest(filter_path) != self.audit['annotation_sha256']
            data = json.loads(filter_path.read_text())
            assert len(data['images']) == self.audit['images']
            by_image = defaultdict(list)
            for ann in data['annotations']:
                by_image[ann['image_id']].append(ann)
            self.domain_filter_by_image = {}
            self.domain_filter_categories_by_image = {}
            for info in data['images']:
                valid = valid_annotations(info, by_image[info['id']])
                categories = np.asarray(
                    [ann['category_id'] for ann in valid], dtype=np.int16)
                domains = np.asarray(
                    [ann.get('domain_id', -1) for ann in valid], dtype=np.int32)
                self.domain_filter_categories_by_image[info['id']] = categories
                self.domain_filter_by_image[info['id']] = domains
        assert digest(self.cfg.load_from) == self.audit['checkpoint_sha256']
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        for name, roi in zip(NAMES, model.branches):
            assert type(roi.bbox_head).__name__ == 'SLIP_RS_FCBBoxHead'
            payload = torch.load(self.cache / f'{name}_axis.pth', map_location='cpu', weights_only=False)
            for key, field in [('axis','frozen_visual_task_axis'), ('pos_proto','frozen_visual_pos_proto'), ('neg_proto','frozen_visual_neg_proto')]:
                torch.testing.assert_close(getattr(roi.bbox_head, field).float().cpu(), payload[key], atol=1e-6, rtol=1e-5)

    def after_train_iter(self, runner):
        if runner.iter+1 != self.refresh_iter:
            return
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        modes = {m:m.training for m in model.modules()}
        device = next(model.parameters()).device
        cross = torch.zeros(3, 512, 512, dtype=torch.float64, device=device)
        norm_sum = torch.zeros(3, dtype=torch.float64, device=device)
        processed = 0
        # The cache uses FP32; disable AMP and temporarily promote fp16 model
        # parameters. Restore exact parameter values/dtypes after observation.
        parameters = [(p, p.data) for p in model.parameters() if p.dtype != torch.float32]
        buffers = [(m, k, b) for m in model.modules() for k,b in m._buffers.items()
                   if b is not None and b.is_floating_point() and b.dtype != torch.float32]
        fp16_flags = [(m,m.fp16_enabled) for m in model.modules() if hasattr(m, 'fp16_enabled')]
        try:
            for m,_ in fp16_flags: m.fp16_enabled = False
            for p, value in parameters: p.data = value.float()
            for m,k,b in buffers: m._buffers[k] = b.float()
            model.eval()
            with torch.no_grad(), torch.autocast('cuda', enabled=False):
                for shard in self.audit['shards']:
                    rows = torch.load(self.cache / shard, map_location='cpu', weights_only=False)
                    for row in rows:
                        features, _, _ = image_features(model, self.cfg, row['info'])
                        if self.domain_filter_by_image is not None:
                            image_id = row['info']['id']
                            row_categories = row['labels'].numpy().astype(np.int16)
                            categories = self.domain_filter_categories_by_image[
                                image_id]
                            assert np.array_equal(row_categories, categories), (
                                f'Filtered annotation order/classes differ at image {image_id}')
                        for ci, roi in enumerate(model.branches):
                            mask = row['labels'] == ci+1
                            boxes = row['boxes'][mask].to(device)
                            negatives = row['negatives'].to(device)
                            current = embeddings(roi, features, torch.cat((boxes, negatives))).double()
                            old = torch.cat((row['positive_features'][mask], row['negative_features'])).to(device).double()
                            weights = current.new_empty(len(current))
                            if len(boxes): weights[:len(boxes)] = .5 / self.positive_images[ci] / len(boxes)
                            if len(negatives): weights[len(boxes):] = .5 / self.audit['background_images'] / len(negatives)
                            cross[ci] += old.T @ (weights[:,None]*current)
                            norm_sum[ci] += (weights * (old.square().sum(1)+current.square().sum(1))).sum()
                        processed += 1
                    runner.logger.info('FULL_TRAIN_REFRESH %d/%d', processed, self.audit['images'])
        finally:
            for m,flag in fp16_flags: m.fp16_enabled = flag
            for p,value in parameters: p.data = value
            for m,k,b in buffers: m._buffers[k] = b
            for m,mode in modes.items(): m.training = mode
        assert processed == self.audit['images']
        stats = []
        for ci, (name,roi) in enumerate(zip(NAMES,model.branches)):
            matrix = cross[ci].cpu().numpy()
            rotation, rank = rotation_from_cross(matrix)
            fields = ('frozen_visual_pos_proto','frozen_visual_neg_proto','frozen_visual_task_axis')
            anchors = np.stack([getattr(roi.bbox_head,k).detach().float().cpu().numpy() for k in fields]).astype(float)
            moved = anchors @ rotation
            gram = float(np.max(np.abs(moved@moved.T-anchors@anchors.T)))
            orth = float(np.linalg.norm(rotation.T@rotation-np.eye(512)))
            assert gram < 1e-6 and orth < 1e-6
            for key,value in zip(fields,moved):
                buf = getattr(roi.bbox_head,key)
                buf.copy_(torch.as_tensor(value,device=buf.device,dtype=buf.dtype))
            stats.append(dict(name=name, images=processed, rank=rank, anchor_gram_error=gram,
                orthogonality_error=orth, paired_before_mse=float(norm_sum[ci])-2*float(np.trace(matrix)),
                paired_after_mse=float(norm_sum[ci])-2*float(np.sum(rotation*matrix))))
        # Every DDP rank refreshes its local buffers; only rank zero writes
        # the shared audit to avoid racing over the same temporary file.
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
            atomic_json(Path(runner.work_dir)/'paired_transport_refresh.json', dict(iteration=runner.iter+1, tasks=stats))
        self.refresh_count += 1

    def after_run(self, runner):
        assert self.refresh_count == 1, 'Expected full-training paired refresh exactly once'

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--annotation', type=Path, default=ROOT/'assets/train.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    build(args.output.resolve(), args.annotation.resolve())

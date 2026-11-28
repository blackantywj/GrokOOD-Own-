import argparse
import json
import os
from collections import defaultdict

import mmcv
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config
from mmcv.runner import load_checkpoint

from mmdet.core import bbox2roi, bbox_overlaps
from mmdet.models import build_detector


def parse_args():
    parser = argparse.ArgumentParser(
        description='Build a frozen visual vehicle/background task axis.')
    parser.add_argument('config')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-images', type=int, default=-1)
    parser.add_argument('--background-per-image', type=int, default=64)
    return parser.parse_args()


def load_coco_boxes(ann_file):
    with open(ann_file, 'r') as f:
        coco = json.load(f)
    anns_by_image = defaultdict(list)
    for ann in coco.get('annotations', []):
        if ann.get('iscrowd', 0):
            continue
        x, y, w, h = ann['bbox']
        if w <= 1 or h <= 1:
            continue
        anns_by_image[int(ann['image_id'])].append(
            (float(x), float(y), float(x + w), float(y + h),
             int(ann.get('domain_id', -1))))
    images = sorted(coco.get('images', []), key=lambda item: int(item['id']))
    return images, anns_by_image


def resize_norm_pad(img, cfg):
    img_scale = None
    for step in cfg.data.train.pipeline:
        if step.get('type') == 'Resize':
            img_scale = tuple(step.get('img_scale', (1024, 1024)))
            break
    if img_scale is None:
        img_scale = (1024, 1024)
    resized, scale = mmcv.imrescale(img, img_scale, return_scale=True)
    norm = cfg.img_norm_cfg
    resized = mmcv.imnormalize(
        resized,
        np.array(norm['mean'], dtype=np.float32),
        np.array(norm['std'], dtype=np.float32),
        to_rgb=bool(norm.get('to_rgb', True)))
    padded = mmcv.impad_to_multiple(resized, 32)
    tensor = torch.from_numpy(padded.transpose(2, 0, 1)).float().unsqueeze(0)
    return tensor, float(scale), resized.shape[:2]


def build_background_boxes(valid_h, valid_w, gt_boxes, max_boxes):
    if max_boxes <= 0:
        return gt_boxes.new_zeros((0, 4))
    sizes = [32, 64, 128, 192]
    candidates = []
    for size in sizes:
        if size >= valid_h or size >= valid_w:
            continue
        stride = size
        half = size / 2.0
        y = half
        while y + half <= valid_h:
            x = half
            while x + half <= valid_w:
                candidates.append([x - half, y - half, x + half, y + half])
                x += stride
            y += stride
    if not candidates:
        return gt_boxes.new_zeros((0, 4))
    bg = gt_boxes.new_tensor(candidates)
    if gt_boxes.numel() > 0:
        max_iou = bbox_overlaps(bg, gt_boxes).max(dim=1).values
        # Pure geometric background: no overlap with any labelled object.
        bg = bg[max_iou <= 0.0]
    if bg.size(0) > max_boxes:
        bg = bg[:max_boxes]
    return bg


def roi_embeddings(model, feats, boxes, device):
    if boxes.numel() == 0:
        return None
    rois = bbox2roi([boxes]).to(device)
    extractor = model.roi_head.bbox_roi_extractor
    head = model.roi_head.bbox_head
    roi_feats = extractor(feats[:extractor.num_inputs], rois)
    roi_feats, _ = head._object_style_normalize(roi_feats)
    x = roi_feats.flatten(1)
    for fc in head.shared_fcs:
        x = head.relu(fc(x))
    emb = head.fc_cls(x)
    return F.normalize(emb.float(), dim=-1, eps=1e-6)


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if 'pretrained' in cfg.model:
        cfg.model.pretrained = None
    model = build_detector(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    ann_file = cfg.data.train.ann_file
    img_prefix = cfg.data.train.img_prefix
    images, anns_by_image = load_coco_boxes(ann_file)
    if args.max_images > 0:
        images = images[:args.max_images]

    group_map = cfg.model.roi_head.bbox_head.get(
        'dosl_domain_group_map', [0, 0, 1, 2, 3])
    pos_group_sum = {}
    pos_group_count = defaultdict(int)
    bg_image_sum = None
    bg_image_count = 0
    pos_total = 0
    bg_total = 0

    with torch.no_grad():
        for image_index, info in enumerate(images, 1):
            anns = anns_by_image.get(int(info['id']), [])
            if not anns:
                continue
            img_path = os.path.join(img_prefix, info['file_name'])
            img = mmcv.imread(img_path)
            if img is None:
                raise FileNotFoundError(img_path)
            img_tensor, scale, (valid_h, valid_w) = resize_norm_pad(img, cfg)
            img_tensor = img_tensor.to(device)
            boxes = torch.tensor(
                [[x1 * scale, y1 * scale, x2 * scale, y2 * scale]
                 for x1, y1, x2, y2, _ in anns],
                dtype=torch.float32,
                device=device)
            domains = [domain for *_, domain in anns]
            feats = model.extract_feat(img_tensor)

            pos_emb = roi_embeddings(model, feats, boxes, device)
            if pos_emb is not None:
                for emb, domain in zip(pos_emb, domains):
                    if domain < 0 or domain >= len(group_map):
                        continue
                    group = int(group_map[domain])
                    emb_cpu = emb.detach().cpu()
                    if group not in pos_group_sum:
                        pos_group_sum[group] = torch.zeros_like(emb_cpu)
                    pos_group_sum[group] += emb_cpu
                    pos_group_count[group] += 1
                    pos_total += 1

            bg_boxes = build_background_boxes(
                valid_h, valid_w, boxes, args.background_per_image)
            bg_emb = roi_embeddings(model, feats, bg_boxes, device)
            if bg_emb is not None and bg_emb.numel() > 0:
                bg_mean = F.normalize(bg_emb.mean(dim=0), dim=0,
                                      eps=1e-6).detach().cpu()
                bg_image_sum = (bg_mean if bg_image_sum is None
                                else bg_image_sum + bg_mean)
                bg_image_count += 1
                bg_total += int(bg_emb.size(0))

            if image_index % 500 == 0 or image_index == len(images):
                print(
                    f'processed {image_index}/{len(images)} images, '
                    f'pos={pos_total}, bg_rois={bg_total}, '
                    f'bg_images={bg_image_count}',
                    flush=True)

    if not pos_group_sum:
        raise RuntimeError('no positive vehicle embeddings collected')
    if bg_image_sum is None or bg_image_count <= 0:
        raise RuntimeError('no background embeddings collected')

    group_means = []
    for group in sorted(pos_group_sum):
        group_mean = pos_group_sum[group] / float(pos_group_count[group])
        group_means.append(F.normalize(group_mean, dim=0, eps=1e-6))
    pos_proto = F.normalize(torch.stack(group_means).mean(dim=0), dim=0,
                            eps=1e-6)
    neg_proto = F.normalize(bg_image_sum / float(bg_image_count), dim=0,
                            eps=1e-6)
    raw_axis = pos_proto - neg_proto
    axis = F.normalize(raw_axis, dim=0, eps=1e-6)

    payload = dict(
        axis=axis.cpu(),
        pos_proto=pos_proto.cpu(),
        neg_proto=neg_proto.cpu(),
        raw_axis=raw_axis.cpu(),
        raw_axis_norm=torch.tensor(float(raw_axis.norm())),
        pos_neg_cos=torch.tensor(float((pos_proto * neg_proto).sum())),
        pos_group_count=dict(pos_group_count),
        background_image_count=int(bg_image_count),
        background_roi_count=int(bg_total),
        annotation_file=ann_file,
        checkpoint=args.checkpoint,
        config=args.config,
        background_per_image=int(args.background_per_image))
    mmcv.mkdir_or_exist(os.path.dirname(os.path.abspath(args.output)))
    torch.save(payload, args.output)
    print('saved', args.output)
    print('raw_axis_norm', float(payload['raw_axis_norm']))
    print('pos_neg_cos', float(payload['pos_neg_cos']))
    print('pos_group_count', dict(pos_group_count))
    print('background_image_count', bg_image_count)
    print('background_roi_count', bg_total)


if __name__ == '__main__':
    main()

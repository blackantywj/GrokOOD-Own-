"""Training-only diagnostic of private coordinates versus real hard background.

No fitted predictor, detector update, test images, or new model input. AUCs
describe frozen initialization, not final-model utility or detection AP.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def weighted_auc(positive, negative, positive_weight=None, negative_weight=None):
    p, n = np.asarray(positive, dtype=float), np.asarray(negative, dtype=float)
    wp = np.ones(len(p)) if positive_weight is None else np.asarray(positive_weight, dtype=float)
    wn = np.ones(len(n)) if negative_weight is None else np.asarray(negative_weight, dtype=float)
    if (p.ndim != 1 or n.ndim != 1 or not len(p) or not len(n) or
            wp.shape != p.shape or wn.shape != n.shape or
            not all(np.isfinite(a).all() for a in (p, n, wp, wn)) or
            (wp < 0).any() or (wn < 0).any() or wp.sum() <= 0 or wn.sum() <= 0):
        raise ValueError('Finite nonempty scores with aligned nonnegative weights required')
    order = np.argsort(n, kind='stable')
    n, wn = n[order], wn[order]
    cumulative = np.r_[0., np.cumsum(wn)]
    left, right = np.searchsorted(n, p, side='left'), np.searchsorted(n, p, side='right')
    wins = (cumulative[left] + cumulative[right]) * .5
    return float(np.dot(wp, wins) / (wp.sum() * wn.sum()))


def image_weights(ids):
    ids = np.asarray(ids)
    _, inverse, count = np.unique(ids, return_inverse=True, return_counts=True)
    return 1. / count[inverse]


def group_comparison(pos_scores, neg_scores, groups, pos_images, neg_images):
    groups, pi, ni = map(np.asarray, (groups, pos_images, neg_images))
    result = {}
    for group in np.unique(groups):
        mask = groups == group
        shared = np.intersect1d(pi[mask], ni)
        pkeep, nkeep = mask & np.isin(pi, shared), np.isin(ni, shared)
        if not pkeep.any() or not nkeep.any():
            continue
        p, n = np.asarray(pos_scores)[pkeep], np.asarray(neg_scores)[nkeep]
        wp, wn = image_weights(pi[pkeep]), image_weights(ni[nkeep])
        result[int(group)] = dict(gt=int(pkeep.sum()), backgrounds=int(nkeep.sum()),
            images=len(shared), positive_mean=float(np.average(p, weights=wp)),
            background_mean=float(np.average(n, weights=wn)),
            image_balanced_auc=weighted_auc(p, n, wp, wn),
            within_image_auc=float(np.mean([weighted_auc(
                np.asarray(pos_scores)[mask & (pi == image)],
                np.asarray(neg_scores)[ni == image]) for image in shared])))
    return result


def main():
    import mmcv
    import torch
    from mmcv import Config
    from mmcv.runner import load_checkpoint, set_random_seed
    from mmdet.core import bbox_overlaps
    from mmdet.models import build_detector
    from build_hard_negative_visual_axis import (load_coco_boxes, resize_norm_pad,
                                                roi_embeddings, select_hard_background)
    from run_fixed_prototype_experiment import sha256
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', type=int, default=512,
                        help='Evenly spaced positive training images; zero means all')
    args = parser.parse_args()
    if args.images < 0:
        raise ValueError('Nonnegative image count required')
    root = Path(__file__).resolve().parents[1]
    config = root/'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protosplit_control_polyak_e1_20260926.py'
    bank_path = root/'work_dirs/_frozen_visual_axes/atr_umod_freight_train_private_group_readout_basis_20260927.json'
    bank = json.loads(bank_path.read_text())
    cfg = Config.fromfile(str(config))
    ann = Path(cfg.data.train.ann_file)
    assert bank['group_map'] == list(cfg.model.roi_head.bbox_head.dosl_domain_group_map) == [0, 0, 1, 2, 3]
    paths = [config, bank_path, ann, Path(cfg.load_from), Path(__file__).resolve(),
             root/'tools/build_hard_negative_visual_axis.py',
             Path(cfg.model.roi_head.bbox_head.dosl_visual_axis_path)]
    hashes = {str(p): sha256(p) for p in paths}
    for name in (str(ann), str(Path(cfg.load_from)), str(Path(cfg.model.roi_head.bbox_head.dosl_visual_axis_path))):
        assert bank['hashes'][name] == hashes[name], 'Basis input provenance changed'
    set_random_seed(3407, deterministic=True)
    cfg.model.pretrained = None
    model = build_detector(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    load_checkpoint(model, cfg.load_from, map_location='cpu')
    device = torch.device('cuda:0')
    model.to(device).eval().requires_grad_(False)
    images, anns = load_coco_boxes(str(ann))
    eligible = [i for i in images if anns[int(i['id'])]]
    count = min(args.images, len(eligible)) if args.images else len(eligible)
    selected = np.linspace(0, len(eligible)-1, count, dtype=int)
    mining = SimpleNamespace(score_mode='rpn-objectness', bg_iou_thr=0., hard_background_per_image=16)
    pos, neg, groups, pi, ni, selected_ids = [], [], [], [], [], []
    missing_negative = []
    with torch.inference_mode():
        texts = torch.nn.functional.normalize(model.extract_text_embedding(['vehicle'], device, False).float(), dim=-1).cpu()
        head = model.roi_head.bbox_head
        for step, index in enumerate(selected, 1):
            info = eligible[int(index)]
            image_id = int(info['id'])
            selected_ids.append(image_id)
            rows = anns[image_id]
            if any(r[4] not in range(5) for r in rows):
                raise ValueError('Invalid training GT domain')
            path = Path(cfg.data.train.img_prefix)/info['file_name']
            img = mmcv.imread(str(path))
            if img is None:
                raise FileNotFoundError(path)
            tensor, scale, resized, padded = resize_norm_pad(img, cfg)
            boxes = torch.tensor([r[:4] for r in rows], device=device)*scale
            meta = dict(img_shape=(*resized, 3), pad_shape=(*padded, 3), ori_shape=img.shape,
                        scale_factor=np.array([scale]*4, dtype=np.float32), flip=False)
            feats = model.extract_feat(tensor.to(device))
            negative_boxes, _ = select_hard_background(model, feats, meta, boxes, None, mining, device)
            if len(negative_boxes):
                assert float(bbox_overlaps(negative_boxes, boxes).max()) == 0.
                neg.append(roi_embeddings(model, feats, negative_boxes, device).cpu())
                ni.extend([image_id]*len(negative_boxes))
            else:
                missing_negative.append(image_id)
            pos.append(roi_embeddings(model, feats, boxes, device).cpu())
            groups.extend(bank['group_map'][r[4]] for r in rows)
            pi.extend([image_id]*len(rows))
            if step % 32 == 0:
                print(f'PRIVATE_BACKGROUND {step}/{count}, GT={len(pi)}, negative={len(ni)}', flush=True)
    p, n = torch.cat(pos).double(), torch.cat(neg).double()
    u, b = torch.tensor(bank['task_basis'], dtype=torch.double), torch.tensor(bank['basis'], dtype=torch.double)
    assert float((u.T@b).norm()) < 1e-7

    def scores(x):
        coordinates = x@b
        residual = x-(x@u)@u.T
        result = dict(vehicle_cosine=x@texts[0].double(),
                      visual_axis=x@head.frozen_visual_task_axis.cpu().double(),
                      private_norm=residual.norm(dim=1),
                      group_magnitude_sum=coordinates.abs().sum(1))
        for j in range(b.shape[1]):
            result[f'signed_group_{j}'] = coordinates[:, j]
            result[f'absolute_group_{j}'] = coordinates[:, j].abs()
        return {k: v.numpy() for k, v in result.items()}

    ps, ns = scores(p), scores(n)
    result = {name: group_comparison(ps[name], ns[name], groups, pi, ni) for name in ps}
    now = datetime.now().astimezone()
    base = root/'dataset_stats'/('atr_umod_private_background_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat = ('Frozen initialization, FP32 GT RoIs versus top16 IoU-zero RPN backgrounds. '
              'Not final-model features or AP; GT crops are easier than noisy proposals. '
              'Private basis was built from the full training set, including these images, so this is '
              'a descriptive in-sample diagnostic, not held-out generalization. No classifier is fitted. '
              'AUC direction is fixed: larger values are treated as more vehicle-like; below .5 may '
              'be useful negative evidence. Per-group negatives come from the same images only.')
    payload = dict(date=now.isoformat(), command=' '.join(sys.argv), dataset_root=cfg.data.train.img_prefix,
        annotation=str(ann), split='train only', config=str(config), bank=str(bank_path),
        sampled_images=count, eligible_images=len(eligible), image_ids=selected_ids,
        gt=len(pi), backgrounds=len(ni), missing_negative_images=missing_negative,
        group_map=bank['group_map'], selection='Evenly spaced sorted positive training image IDs',
        weighting='Equal images within each group; equal RoIs within each image/foreground or background',
        results=result, hashes=hashes, unchanged={p: sha256(Path(p)) == h for p, h in hashes.items()}, caveat=caveat)
    assert all(payload['unchanged'].values())
    np.savez_compressed(str(base)+'.npz', positives=p.float().numpy(), negatives=n.float().numpy(),
                        groups=groups, positive_image_ids=pi, negative_image_ids=ni)
    payload['feature_cache'] = str(base)+'.npz'
    payload['feature_cache_sha256'] = sha256(Path(payload['feature_cache']))
    with base.with_suffix('.json').open('x') as f:
        json.dump(payload, f, indent=2)
    names = {0:'car', 1:'van', 2:'truck', 3:'bus'}
    lines = ['# Private coordinates versus hard background', '', 'Date: '+payload['date'],
        'Dataset: '+payload['dataset_root'], 'Annotation: '+str(ann), 'Split: train only',
        'Command: '+payload['command'], 'Weighting: '+payload['weighting'], '',
        f'Images: {count}/{len(eligible)}; GT: {len(pi)}; hard backgrounds: {len(ni)}.', '',
        '| Score | Group | GT | Images | GT fraction | Background RoIs | FG mean | BG mean | Balanced AUC | Within-image AUC |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for score, by_group in result.items():
        for g, row in by_group.items():
            lines.append(f'| {score} | {names[g]} | {row["gt"]} | {row["images"]} | '
                f'{row["gt"]/len(pi):.2%} | {row["backgrounds"]} | {row["positive_mean"]:.6f} | '
                f'{row["background_mean"]:.6f} | {row["image_balanced_auc"]:.6f} | {row["within_image_auc"]:.6f} |')
    lines += ['', 'Conclusion: interpret each private statistic against its background distribution, '
        'not only differences among foreground centroids. These measurements cannot establish an AP gain.',
        'Image counts overlap; GT fractions use all sampled GT. Groups with no background in an image exclude it from paired comparison.', caveat, '']
    with base.with_suffix('.md').open('x') as f:
        f.write('\n'.join(lines))
    print(json.dumps(dict(report=str(base.with_suffix('.md')), results=result), indent=2))


if __name__ == '__main__':
    main()

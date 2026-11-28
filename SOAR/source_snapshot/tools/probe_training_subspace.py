"""Frozen GT-only train-set audit of raw, centered and group variance.

Descriptive geometry only: no training, test-label fitting or new axis.
"""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
import torch


def variance_audit(features, groups, basis):
    x, u = features.double(), basis.double()
    groups = torch.as_tensor(groups, device=x.device)
    if x.ndim != 2 or groups.shape != (len(x),) or not len(x):
        raise ValueError('Nonempty aligned features and groups required')
    if u.ndim != 2 or u.shape[0] != x.shape[1]:
        raise ValueError('Basis must span feature coordinates')
    if not torch.isfinite(x).all() or not torch.isfinite(u).all():
        raise ValueError('Finite inputs required')
    if not torch.allclose(u.T @ u, torch.eye(u.shape[1], device=u.device, dtype=u.dtype), atol=1e-5, rtol=1e-5):
        raise ValueError('Orthonormal basis required')
    unique = groups.unique(sorted=True)
    means = torch.stack([x[groups == g].mean(0) for g in unique])
    center = means.mean(0)
    w = torch.empty(len(x), dtype=x.dtype, device=x.device)
    within = torch.empty_like(x)
    for g, mean in zip(unique, means):
        mask = groups == g
        w[mask] = 1. / (len(unique) * int(mask.sum()))
        within[mask] = x[mask] - mean

    def measure(values, weights):
        total = (values.square().sum(1) * weights).sum()
        projected = ((values @ u).square().sum(1) * weights).sum()
        return dict(total=float(total), common=float(projected),
            common_fraction=float(projected / total) if total > 1e-20 else None)

    result = dict(raw=measure(x, w), centered=measure(x-center, w),
        between_group=measure(means-center, torch.ones(len(unique), device=x.device)/len(unique)),
        within_group=measure(within, w), groups=len(unique), gt=len(x),
        group_counts={int(g): int((groups == g).sum()) for g in unique})
    assert abs(result['centered']['total']-result['between_group']['total']-result['within_group']['total']) < 1e-8
    assert abs(result['centered']['common']-result['between_group']['common']-result['within_group']['common']) < 1e-8
    return result


def private_group_basis(features, groups, task_basis):
    """All present-group contrasts, projected outside the existing task span.

    Rank follows matrix rank, not a selected hyperparameter. No new IntraOrth axis.
    """
    x, u = features.double(), task_basis.double()
    groups = torch.as_tensor(groups, device=x.device)
    unique = groups.unique(sorted=True)
    if len(unique) < 2:
        raise ValueError('At least two training groups required')
    means = torch.stack([x[groups == g].mean(0) for g in unique])
    contrast = (means-means.mean(0)).T
    residual = contrast-u@(u.T@contrast)
    left, singular, _ = torch.linalg.svd(residual, full_matrices=False)
    rank = int(torch.linalg.matrix_rank(residual))
    if not 0 < rank <= len(unique)-1:
        raise ValueError('Invalid contrast rank')
    q = left[:, :rank]
    # Canonical signs avoid irrelevant SVD sign flips in serialized artifacts.
    pivots = q.abs().argmax(0)
    q = q * torch.sign(q[pivots, torch.arange(rank, device=q.device)])[None]
    assert float((u.T@q).norm()) < 1e-7
    assert float((q.T@q-torch.eye(rank, device=q.device)).norm()) < 1e-7
    return dict(basis=q.tolist(), rank=rank, group_means=means.tolist(),
        singular_values=singular.tolist(), group_ids=unique.tolist(),
        task_orthogonality_error=float((u.T@q).norm()),
        reconstruction_error=float((residual-q@(q.T@residual)).norm()))


def main():
    import mmcv
    from mmcv import Config
    from mmcv.runner import load_checkpoint, set_random_seed
    from mmdet.models import build_detector
    from build_hard_negative_visual_axis import load_coco_boxes, resize_norm_pad, roi_embeddings
    from run_fixed_prototype_experiment import sha256
    parser = argparse.ArgumentParser()
    parser.add_argument('--images', type=int, default=256, help='Diagnostic sample size; 0 means all positive train images')
    parser.add_argument('--basis-output', help='Optional training-only private contrast basis JSON, requires --images 0')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = root/'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protosplit_control_polyak_e1_20260926.py'
    cfg = Config.fromfile(str(config))
    assert args.images >= 0
    if args.basis_output:
        assert args.images == 0, 'Model input basis must use the full training set'
        if Path(args.basis_output).exists():
            raise FileExistsError(args.basis_output)
    set_random_seed(3407, deterministic=True)
    cfg.model.pretrained = None
    model = build_detector(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    load_checkpoint(model, cfg.load_from, map_location='cpu')
    device = torch.device('cuda:0')
    model.to(device).eval().requires_grad_(False)
    ann = Path(cfg.data.train.ann_file)
    axis_path = Path(cfg.model.roi_head.bbox_head.dosl_visual_axis_path)
    paths = [config, ann, axis_path, Path(cfg.load_from), Path(__file__).resolve()]
    hashes = {str(p): sha256(p) for p in paths}
    images, annotations = load_coco_boxes(str(ann))
    eligible = [i for i in images if annotations[int(i['id'])]]
    count = min(args.images, len(eligible)) if args.images else len(eligible)
    selected = np.linspace(0, len(eligible)-1, count, dtype=int)
    group_map = list(cfg.model.roi_head.bbox_head.dosl_domain_group_map)
    assert group_map == [0, 0, 1, 2, 3]
    features, labels, image_ids = [], [], []
    with torch.inference_mode():
        text = torch.nn.functional.normalize(model.extract_text_embedding(['vehicle'], device, False).float(), dim=-1)
        head = model.roi_head.bbox_head
        matrix = torch.stack((head.frozen_visual_task_axis.double(),
            (head.frozen_visual_pos_proto+head.frozen_visual_neg_proto).double(),
            text[0].double(), text[1].double()), 1)
        assert int(torch.linalg.matrix_rank(matrix)) == 4
        basis = torch.linalg.qr(matrix, mode='reduced').Q.cpu()
        for step, index in enumerate(selected, 1):
            info = eligible[int(index)]
            rows = annotations[int(info['id'])]
            if any(domain < 0 or domain >= len(group_map) for *_, domain in rows):
                raise ValueError('Missing or invalid GT domain in diagnostic sample')
            path = Path(cfg.data.train.img_prefix)/info['file_name']
            image = mmcv.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            tensor, scale, _, _ = resize_norm_pad(image, cfg)
            boxes = torch.tensor([r[:4] for r in rows], device=device)*scale
            # Match the existing frozen-axis builder's FP32 extraction.
            # This standalone path does not install the training AMP wrapper:
            # MMCV RoIAlign requires feature and RoI dtypes to agree.
            feats = model.extract_feat(tensor.to(device))
            emb = roi_embeddings(model, feats, boxes, device)
            features.append(emb.cpu())
            labels.extend(group_map[r[4]] for r in rows)
            image_ids.extend([int(info['id'])]*len(rows))
            if step % 32 == 0:
                print(f'GT_SUBSPACE {step}/{len(selected)} images, {len(labels)} GT', flush=True)
    feature_matrix = torch.cat(features)
    result = variance_audit(feature_matrix, labels, basis)
    names = {0:'car', 1:'van', 2:'truck', 3:'bus'}
    counts = {names[g]:dict(gt=n, images=len({i for i,l in zip(image_ids,labels) if l == g}),
        gt_fraction=n/len(labels)) for g,n in Counter(labels).items()}
    now = datetime.now().astimezone()
    base = root/'dataset_stats'/('atr_umod_gt_subspace_'+now.strftime('%Y%m%d_%H%M%S'))
    payload = dict(date=now.isoformat(), command=' '.join(sys.argv), config=str(config),
        dataset_root=cfg.data.train.img_prefix, annotation=str(ann), split='train only',
        images=len(selected), eligible_images=len(eligible), image_ids=sorted(set(image_ids)),
        checkpoint=cfg.load_from, axis=str(axis_path), seed=3407, deterministic=True,
        selection=('All positive training images, sorted by image ID' if args.images == 0 else
                   'Evenly spaced indices among image-id-sorted positive training images'),
        representation='Frozen initialization, FP32; GT bbox RoIAlign; normalized fc_cls embedding; deterministic resize, no random augmentation',
        weighting='Each present car/van/truck/bus group has equal total weight; GT within a group averaged',
        counts=counts, result=result, hashes=hashes,
        unchanged={p:sha256(Path(p)) == digest for p,digest in hashes.items()},
        caveat='A descriptive initialization audit, not trained-feature semantics or a proof of AP causality. Between-group variation can contain pose/size/context, not only subclass bias. No test labels, model updates, or new IntraOrth axis.')
    assert all(payload['unchanged'].values())
    lines = ['# Frozen training GT subspace audit', '', 'Date: '+payload['date'],
        'Dataset: '+payload['dataset_root'], 'Annotation: '+str(ann), 'Split: train only',
        'Command: '+payload['command'], 'Selection: '+payload['selection'],
        'Representation: '+payload['representation'], 'Weighting: '+payload['weighting'], '',
        f'Sampled images: {len(selected)} / {len(eligible)} eligible training images; GT: {len(labels)}.', '',
        '| Group | GT | Images | GT fraction |', '|---|---:|---:|---:|']
    for name,c in counts.items():
        lines.append(f'| {name} | {c["gt"]} | {c["images"]} | {c["gt_fraction"]:.2%} |')
    lines += ['', '| Statistic | Total | Common-plane fraction |', '|---|---:|---:|']
    for k in ('raw','centered','between_group','within_group'):
        r=result[k]
        lines.append(f'| {k} | {r["total"]:.8f} | {r["common_fraction"]} |')
    lines += ['', 'Conclusion: compare centered/between-group fractions with raw energy before interpreting the plane as semantic commonality.',
        payload['caveat'], 'Image counts overlap across groups; GT fractions use all sampled GT as denominator.', '']
    base.parent.mkdir(exist_ok=True)
    with base.with_suffix('.json').open('x') as out:
        json.dump(payload,out,indent=2)
    with base.with_suffix('.md').open('x') as out:
        out.write('\n'.join(lines))
    if args.basis_output:
        assert sorted(set(labels)) == [0, 1, 2, 3]
        bank = private_group_basis(feature_matrix, labels, basis)
        bank.update(task_basis=basis.tolist(), group_map=group_map,
            source_report=str(base.with_suffix('.json')), hashes=hashes,
            train_images=len(selected), train_gt=len(labels),
            purpose='Fixed private task-readout coordinates; not an IntraOrth constraint or visual-axis replacement')
        destination = Path(args.basis_output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('x') as out:
            json.dump(bank, out, indent=2)
        print('PRIVATE_GROUP_BASIS', destination, 'rank', bank['rank'], flush=True)
    print(json.dumps(dict(report=str(base.with_suffix('.md')), result=result, counts=counts),indent=2))


if __name__ == '__main__':
    main()

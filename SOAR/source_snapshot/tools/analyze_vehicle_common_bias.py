#!/usr/bin/env python3
"""Frozen common-RoI representation diagnostic for the transport detector.

The probe uses GT-aligned vehicle RoIs and an image-disjoint train split.  It
is therefore a representation diagnostic, not a replacement for detector AP.
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import mmcv
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet.core import bbox2roi
from mmdet.models import build_detector

from tools.build_hard_negative_visual_axis import resize_norm_pad


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--init-checkpoint', required=True)
    p.add_argument('--train-json', required=True)
    p.add_argument('--test-json', required=True)
    p.add_argument('--train-image-root', required=True)
    p.add_argument('--test-image-root', required=True)
    p.add_argument('--anchor-manifest', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--epochs', type=int, default=500)
    return p.parse_args()


def load_model(cfg, checkpoint, device):
    model = build_detector(cfg.model)
    model.init_weights()
    load_checkpoint(model, checkpoint, map_location='cpu', strict=False)
    model.to(device).eval().requires_grad_(False)
    return model


def extract_one(model, cfg, image_root, info, anns, device):
    image = mmcv.imread(str(Path(image_root) / info['file_name']))
    if image is None:
        raise FileNotFoundError(info['file_name'])
    tensor, scale, shape, padded = resize_norm_pad(image, cfg)
    meta = dict(ori_shape=image.shape, img_shape=(*shape, 3),
                pad_shape=(*padded, 3),
                scale_factor=np.array([scale] * 4, dtype=np.float32),
                flip=False)
    boxes = torch.tensor(
        [[a['bbox'][0], a['bbox'][1], a['bbox'][0] + a['bbox'][2],
          a['bbox'][1] + a['bbox'][3]] for a in anns],
        dtype=torch.float32, device=device).reshape(-1, 4) * scale
    if not len(boxes):
        return np.empty((0, 512), dtype=np.float32)
    with torch.no_grad():
        feats = model.extract_feat(tensor.to(device))
        head = model.roi_head.bbox_head
        rois = bbox2roi([boxes])
        extractor = model.roi_head.bbox_roi_extractor
        value = extractor(feats[:extractor.num_inputs], rois)
        value, _ = head._object_style_normalize(value)
        value = value.flatten(1)
        for layer in head.shared_fcs:
            value = head.relu(layer(value))
        # In this configuration dosl_on_cls_embedding=True, so this is the
        # 512-D embedding used by the common vehicle path as well as detection.
        emb = F.normalize(head.fc_cls(value).float(), dim=-1, eps=1e-6)
    return emb.cpu().numpy()


def collect(model, cfg, image_root, image_rows, by_image, device):
    features, labels, image_ids = [], [], []
    for n, info in enumerate(image_rows):
        anns = [a for a in by_image[info['id']]
                if a['category_id'] == 1 and a.get('domain_id', -1) >= 0]
        if anns:
            x = extract_one(model, cfg, image_root, info, anns, device)
            features.append(x)
            labels.extend(a['domain_id'] for a in anns)
            image_ids.extend([info['id']] * len(anns))
        if (n + 1) % 64 == 0:
            print('EXTRACT', n + 1, '/', len(image_rows), flush=True)
    return dict(features=np.concatenate(features), labels=np.asarray(labels, dtype=np.int64),
                image_ids=np.asarray(image_ids, dtype=np.int64))


def load_data(path):
    data = json.loads(Path(path).read_text())
    by_image = defaultdict(list)
    for ann in data['annotations']:
        by_image[ann['image_id']].append(ann)
    return data, by_image


def split_images(ids, labels, seed=3407):
    rng = random.Random(seed)
    unique = sorted(set(int(x) for x in ids))
    # Stratified image split: greedily reserve validation images for rare groups.
    by_label = defaultdict(set)
    for image, label in zip(ids, labels):
        by_label[int(label)].add(int(image))
    val = set()
    for label in sorted(by_label):
        pool = list(by_label[label]); rng.shuffle(pool)
        val.update(pool[:max(1, round(0.25 * len(pool)))])
    # Keep the split image-disjoint while avoiding an excessively large union.
    val = set(sorted(val))
    train = set(unique) - val
    return np.array([int(i) in train for i in ids]), np.array([int(i) in val for i in ids])


def fit_probe(x, y, image_ids, train_mask, epochs):
    torch.manual_seed(3407)
    mean, std = x[train_mask].mean(0), x[train_mask].std(0) + 1e-5
    z = torch.tensor((x - mean) / std, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.long)
    model = torch.nn.Linear(x.shape[1], int(y.max()) + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03, weight_decay=1e-3)
    counts = torch.bincount(yt[train_mask], minlength=model.out_features).float()
    class_weights = counts.sum() / counts.clamp_min(1)
    image_counts = Counter(int(i) for i in image_ids[train_mask])
    sample_weights = torch.tensor(
        [float(class_weights[int(label)]) / image_counts[int(image)]
         for label, image in zip(y[train_mask], image_ids[train_mask])],
        dtype=torch.float32)
    sample_weights = sample_weights / sample_weights.mean()
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(z[train_mask]), yt[train_mask], reduction='none')
        loss = (loss * sample_weights).mean()
        loss.backward(); optimizer.step()
    with torch.no_grad():
        pred = model(z).argmax(1).numpy()
    return dict(model=model, pred=pred, mean=mean, std=std, loss=float(loss.detach()))


def classification_report(y, pred, mask, n):
    cm = np.zeros((n, n), dtype=np.int64)
    for a, b in zip(y[mask], pred[mask]): cm[int(a), int(b)] += 1
    rows = []
    for k in range(n):
        tp = cm[k, k]; support = cm[k].sum(); predicted = cm[:, k].sum()
        rows.append(dict(recall=float(tp / max(support, 1)),
                         precision=float(tp / max(predicted, 1)), support=int(support)))
    recall = np.array([r['recall'] for r in rows])
    return dict(balanced_accuracy=float(recall.mean()), accuracy=float(np.trace(cm) / max(cm.sum(), 1)),
                per_class=rows, confusion=cm.tolist())


def plot_results(out, names, target, init, drift, subtype_names):
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9})
    cm = np.asarray(target['test']['confusion'])
    fig, ax = plt.subplots(figsize=(7.2, 5.8)); im = ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap='viridis', vmin=0, vmax=1)
    ax.set(xticks=range(len(names)), yticks=range(len(names)), xticklabels=names, yticklabels=names,
           xlabel='Probe prediction', ylabel='Ground-truth subtype', title='Target checkpoint: test-set linear probe')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right'); fig.colorbar(im, ax=ax, label='row fraction'); fig.tight_layout()
    fig.savefig(out / 'probe_confusion_target.png', dpi=180); fig.savefig(out / 'probe_confusion_target.svg'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.2, 4.2)); x = np.arange(len(names)); w = .25
    for j, (label, report, color) in enumerate([('target recall', target['test'], '#0072B2'), ('init recall', init['test'], '#D55E00')]):
        ax.bar(x + (j - .5) * w, [r['recall'] for r in report['per_class']], w, label=label, color=color)
    ax.set(xticks=x, xticklabels=names, ylim=(0, 1.05), ylabel='Recall', title='Per-subtype recall (image-disjoint probe test)')
    ax.legend(frameon=False); plt.setp(ax.get_xticklabels(), rotation=45, ha='right'); fig.tight_layout()
    fig.savefig(out / 'probe_recall_by_subtype.png', dpi=180); fig.savefig(out / 'probe_recall_by_subtype.svg'); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8.2, 4.2)); order = np.argsort(drift['mean'])
    vals = np.asarray(drift['mean'])[order]; ax.bar(np.arange(len(vals)), vals, color='#009E73')
    ax.set(xticks=np.arange(len(vals)), xticklabels=np.asarray(names)[order], ylabel='1 - cosine similarity', title='Feature drift from initialization to target checkpoint')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right'); fig.tight_layout()
    fig.savefig(out / 'feature_drift_by_subtype.png', dpi=180); fig.savefig(out / 'feature_drift_by_subtype.svg'); plt.close(fig)


def main():
    args = parse_args(); out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    cfg = Config.fromfile(args.config)
    device = torch.device(args.device)
    train, train_by = load_data(args.train_json); test, test_by = load_data(args.test_json)
    manifest = json.loads(Path(args.anchor_manifest).read_text())['images']['vehicle']
    target_model = load_model(cfg, args.checkpoint, device)
    init_model = load_model(cfg, args.init_checkpoint, device)
    print('Collecting target anchor features', flush=True)
    target_train = collect(target_model, cfg, args.train_image_root, manifest, train_by, device)
    print('Collecting initialization anchor features', flush=True)
    init_train = collect(init_model, cfg, args.train_image_root, manifest, train_by, device)
    print('Collecting target test features', flush=True)
    target_test = collect(target_model, cfg, args.test_image_root, test['images'], test_by, device)
    print('Collecting initialization test features', flush=True)
    init_test = collect(init_model, cfg, args.test_image_root, test['images'], test_by, device)
    for name, row in [('target_train', target_train), ('init_train', init_train), ('target_test', target_test), ('init_test', init_test)]:
        np.savez_compressed(out / (name + '.npz'), **row)
    train_mask, val_mask = split_images(target_train['image_ids'], target_train['labels'])
    result = dict(protocol='GT-aligned vehicle RoI embedding; 512 train-anchor images; image-disjoint 75/25 split; inverse-frequency weighted linear probe; test is the 1070-image test5 split.', checkpoint=args.checkpoint, init_checkpoint=args.init_checkpoint, subtype_names=[a['name'] for a in json.loads(Path('transport_migration/assets/fine_groups.json').read_text())['vehicle']], extraction=dict(train_anchor_images=len(manifest), target_train_boxes=len(target_train['labels']), target_test_boxes=len(target_test['labels'])))
    names = result['subtype_names']; n = len(names)
    for key, tr, te in [('target', target_train, target_test), ('init', init_train, init_test)]:
        probe = fit_probe(tr['features'], tr['labels'], tr['image_ids'], train_mask, args.epochs)
        result[key] = dict(train=classification_report(tr['labels'], probe['pred'], train_mask, n), validation=classification_report(tr['labels'], probe['pred'], val_mask, n))
        with torch.no_grad():
            z = torch.tensor((te['features'] - probe['mean']) / probe['std'], dtype=torch.float32)
            test_pred = probe['model'](z).argmax(1).numpy()
        result[key]['test'] = classification_report(te['labels'], test_pred, np.ones(len(te['labels']), dtype=bool), n)
    drift_rows = []
    for k in range(n):
        mask = target_test['labels'] == k
        cos = np.sum(target_test['features'][mask] * init_test['features'][mask], axis=1)
        drift_rows.append(dict(mean=float(np.mean(1-cos)), median=float(np.median(1-cos)), p90=float(np.quantile(1-cos,.9)), count=int(mask.sum())))
    result['drift'] = dict(mean=[r['mean'] for r in drift_rows], per_class=drift_rows, overall=float(np.mean(1 - np.sum(target_test['features'] * init_test['features'], axis=1))))
    (out / 'report.json').write_text(json.dumps(result, indent=2))
    plot_results(out, names, result['target'], result['init'], result['drift'], names)
    print(json.dumps({'target_test': result['target']['test'], 'init_test': result['init']['test'], 'drift': result['drift']}, indent=2), flush=True)


if __name__ == '__main__':
    main()

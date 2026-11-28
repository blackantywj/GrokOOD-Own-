#!/usr/bin/env python3
"""Finish a frozen-feature fine-subtype bias analysis from cached RoI features."""
import argparse
import copy
import json
import pickle
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def args():
    p = argparse.ArgumentParser()
    p.add_argument('--feature-dir', required=True)
    p.add_argument('--coco', required=True)
    p.add_argument('--predictions', required=True)
    p.add_argument('--fine-groups', required=True)
    p.add_argument('--output-dir', required=True)
    p.add_argument('--seeds', default='3407,3419,3433')
    p.add_argument('--balanced-per-class', type=int, default=60)
    p.add_argument('--max-per-image-class', type=int, default=2)
    p.add_argument('--l2', type=float, default=0.01)
    p.add_argument('--det-report', default=None,
                   help='reuse vehicle_detection_per_subtype from an existing report')
    return p.parse_args()


def load_npz(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def image_split(ids, labels, seed):
    unique = np.asarray(sorted(set(map(int, ids))))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    n_train = int(round(0.75 * len(unique)))
    train_ids = set(map(int, unique[:n_train]))
    train_mask = np.asarray([int(i) in train_ids for i in ids])
    val_mask = ~train_mask
    for k in range(10):
        assert len(set(map(int, ids[train_mask & (labels == k)]))) >= 2
        assert len(set(map(int, ids[val_mask & (labels == k)]))) >= 2
    return train_mask, val_mask


def balanced_sample(ids, labels, train_mask, seed, per_class, max_per_image):
    rng = random.Random(seed)
    rows = defaultdict(lambda: defaultdict(list))
    for idx, (image, label) in enumerate(zip(ids, labels)):
        if train_mask[idx]:
            rows[int(label)][int(image)].append(idx)
    chosen = []
    counts_by_image = {}
    for cls in range(10):
        image_keys = list(rows[cls])
        rng.shuffle(image_keys)
        class_chosen = []
        used_by_image = Counter()
        # Round-robin over images so prolific scenes cannot dominate the probe.
        for pass_index in range(max_per_image):
            for image in image_keys:
                options = rows[cls][image]
                if used_by_image[image] >= max_per_image or pass_index >= len(options):
                    continue
                class_chosen.append(options[pass_index])
                used_by_image[image] += 1
                if len(class_chosen) == per_class:
                    break
            if len(class_chosen) == per_class:
                break
        if len(class_chosen) < per_class:
            raise ValueError(f'class {cls} has only {len(class_chosen)} distinct balanced candidates')
        chosen.extend(class_chosen)
        counts_by_image[str(cls)] = len(used_by_image)
    rng.shuffle(chosen)
    return np.asarray(chosen, dtype=np.int64), counts_by_image


def fit_logistic(x, y, train_idx, l2, seed):
    torch.manual_seed(seed)
    x_train = x[train_idx].astype(np.float32, copy=False)
    y_train = y[train_idx].astype(np.int64, copy=False)
    mean = x_train.mean(0)
    std = x_train.std(0) + 1e-5
    xt = torch.from_numpy((x_train - mean) / std)
    yt = torch.from_numpy(y_train)
    model = torch.nn.Linear(x.shape[1], 10)
    torch.nn.init.zeros_(model.weight)
    torch.nn.init.zeros_(model.bias)
    opt = torch.optim.LBFGS(model.parameters(), lr=0.8, max_iter=120,
                            tolerance_grad=1e-8, tolerance_change=1e-10,
                            line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(model(xt), yt) + 0.5 * l2 * model.weight.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return model, mean, std


def evaluate_probe(x, y, model, mean, std):
    with torch.no_grad():
        logits = model(torch.from_numpy(((x - mean) / std).astype(np.float32)))
        probs = torch.softmax(logits, dim=1).numpy()
    pred = probs.argmax(1)
    cm = np.zeros((10, 10), dtype=np.int64)
    np.add.at(cm, (y.astype(int), pred), 1)
    per_class = []
    for k in range(10):
        tp = int(cm[k, k])
        support = int(cm[k].sum())
        pred_count = int(cm[:, k].sum())
        per_class.append(dict(recall=tp / max(support, 1),
                              precision=tp / max(pred_count, 1),
                              support=support,
                              predicted=pred_count))
    recall = np.asarray([r['recall'] for r in per_class])
    return dict(balanced_accuracy=float(recall.mean()),
                accuracy=float(cm.trace() / max(cm.sum(), 1)),
                per_class=per_class, confusion=cm.tolist(),
                predicted_counts=cm.sum(0).tolist()), probs


class GroupEval(COCOeval):
    def _prepare(self):
        super()._prepare()
        for rows in self._gts.values():
            for gt in rows:
                gt['ignore'] = bool(gt.get('iscrowd', 0) or gt.get('group_ignore', False))


def eval_detection_per_subtype(coco_path, pred_path, names):
    dataset = json.loads(Path(coco_path).read_text())
    with open(pred_path, 'rb') as f:
        outputs = pickle.load(f)
    assert len(outputs) == len(dataset['images']), (len(outputs), len(dataset['images']))
    # The cached annotation domain_id is the compact 0..9 ordering in
    # fine_groups.json; model_index retains the sparse original taxonomy index.
    fine = {k: row for k, row in enumerate(names)}
    anns_by_domain = defaultdict(list)
    vehicle_gt = []
    for a in dataset['annotations']:
        if a['category_id'] == 1:
            vehicle_gt.append(a)
            d = int(a.get('domain_id', -1))
            if 0 <= d < 10:
                anns_by_domain[d].append(a)

    all_preds = []
    for image, output in zip(dataset['images'], outputs):
        if isinstance(output, tuple):
            output = output[0]
        veh = output[0] if isinstance(output, (list, tuple)) else output
        arr = np.asarray(veh)
        if arr.size:
            for x1, y1, x2, y2, score in arr[:, :5]:
                all_preds.append(dict(image_id=image['id'], category_id=1,
                                      bbox=[float(x1), float(y1), float(x2-x1), float(y2-y1)],
                                      score=float(score)))

    result = {}
    thresholds = np.linspace(.50, .95, 10)
    for k in range(10):
        name = fine[k]['name']
        gt_rows = copy.deepcopy(vehicle_gt)
        target_ids = {a['id'] for a in anns_by_domain[k]}
        for a in gt_rows:
            a['group_ignore'] = a['id'] not in target_ids
        gt = COCO()
        gt.dataset = dict(images=dataset['images'], categories=[dataset['categories'][0]],
                          annotations=gt_rows, info={})
        gt.createIndex()
        dt = gt.loadRes(all_preds) if all_preds else COCO()
        if not all_preds:
            dt.dataset = dict(images=dataset['images'], categories=gt.dataset['categories'], annotations=[])
            dt.createIndex()
        ev = GroupEval(gt, dt, 'bbox')
        ev.params.catIds = [1]
        ev.params.iouThrs = thresholds
        ev.params.maxDets = [1500]
        ev.params.areaRng = [[0, 1e10]]
        ev.params.areaRngLbl = ['all']
        ev.evaluate(); ev.accumulate()
        precision = ev.eval['precision'][:, :, 0, 0, 0]
        recall = ev.eval['recall'][:, 0, 0, 0]
        mean_valid = lambda a: float(a[a >= 0].mean()) if np.any(a >= 0) else None
        rows = [a for a in anns_by_domain[k] if not a.get('iscrowd', 0)]
        result[name] = dict(
            gt=len(rows), images=len({a['image_id'] for a in rows}),
            AP=mean_valid(precision), AP50=mean_valid(precision[0]),
            AP75=mean_valid(precision[5]), AR=mean_valid(recall),
            recall50=mean_valid(recall[:1]),
            protocol='vehicle-only COCOeval; target fine subtype is positive GT; all other vehicle GT ignored; ship/plane GT excluded as in vehicle category evaluation; predictions not GT-filtered.')
        print('DET', name, json.dumps(result[name]), flush=True)
        del ev, gt, dt
    return result


def image_weighted_centroids(row):
    ids, labels, x = row['image_ids'], row['labels'], row['features']
    per_cls = []
    for k in range(10):
        vectors = []
        for image in np.unique(ids[labels == k]):
            v = x[(ids == image) & (labels == k)].mean(0)
            vectors.append(v / max(np.linalg.norm(v), 1e-12))
        c = np.mean(vectors, axis=0)
        per_cls.append(c / max(np.linalg.norm(c), 1e-12))
    return np.stack(per_cls)


def make_plots(out, names, probes, drift, centroid, det):
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 10})
    # Confusion matrices, macro-average across repeated image splits.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), constrained_layout=True)
    for ax, model_name in zip(axes, ('initialization', 'target')):
        cm = np.asarray(probes[model_name]['test5_confusion'], dtype=float)
        frac = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        im = ax.imshow(frac, cmap='viridis', vmin=0, vmax=1)
        ax.set(xticks=range(10), yticks=range(10), xticklabels=names, yticklabels=names,
               xlabel='Predicted fine subtype', ylabel='True fine subtype', title=f'{model_name}: test5 probe confusion')
        ax.tick_params(axis='x', labelrotation=55)
        for t in ax.get_xticklabels(): t.set_ha('right')
        for i in range(10):
            for j in range(10):
                ax.text(j, i, f'{frac[i,j]:.2f}', ha='center', va='center',
                        color='white' if frac[i,j] < .55 else 'black', fontsize=6)
    fig.colorbar(im, ax=axes, shrink=.8, label='row-normalized fraction')
    fig.savefig(out/'probe_confusion_comparison.png', dpi=200); fig.savefig(out/'probe_confusion_comparison.svg'); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    xloc = np.arange(10); width = .25
    for j, key in enumerate(('initialization', 'target')):
        rows = probes[key]['validation_per_class']
        axes[0].bar(xloc + (j-.5)*width, [r['recall'] for r in rows], width,
                    label=key, color=('#D55E00' if j == 0 else '#0072B2'))
    axes[0].set(xticks=xloc, xticklabels=names, ylim=(0,1.05), ylabel='Recall',
                title='Image-held-out anchor validation recall')
    axes[0].legend(frameon=False); axes[0].tick_params(axis='x', labelrotation=55)
    for t in axes[0].get_xticklabels(): t.set_ha('right')
    means = [drift['per_class'][n]['mean'] for n in names]
    counts = [drift['per_class'][n]['count'] for n in names]
    axes[1].bar(xloc, means, color='#009E73')
    axes[1].set(xticks=xloc, xticklabels=names, ylabel='1 − cosine', title='Feature drift by subtype')
    axes[1].tick_params(axis='x', labelrotation=55)
    for t in axes[1].get_xticklabels(): t.set_ha('right')
    for x, y, n in zip(xloc, means, counts): axes[1].text(x, y+.008, str(n), ha='center', fontsize=7)
    fig.savefig(out/'probe_recall_and_feature_drift.png', dpi=200); fig.savefig(out/'probe_recall_and_feature_drift.svg'); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    ap50 = [det[n]['AP50'] for n in names]; ap = [det[n]['AP'] for n in names]; r = [det[n]['recall50'] for n in names]
    ax.bar(xloc-.25, ap, .25, label='AP50:95', color='#0072B2')
    ax.bar(xloc, ap50, .25, label='AP50', color='#E69F00')
    ax.bar(xloc+.25, r, .25, label='Recall@0.50', color='#009E73')
    ax.set(xticks=xloc, xticklabels=names, ylim=(0,1.16), ylabel='Metric', title='Vehicle detection by fine subtype (other vehicle GT ignored)')
    ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(.5, 1.01)); ax.tick_params(axis='x', labelrotation=55)
    for t in ax.get_xticklabels(): t.set_ha('right')
    for i, n in enumerate(names): ax.text(i, 1.10, f"GT {det[n]['gt']}", ha='center', fontsize=6)
    fig.savefig(out/'vehicle_detection_by_subtype.png', dpi=200); fig.savefig(out/'vehicle_detection_by_subtype.svg'); plt.close(fig)

    sim_delta = centroid['delta_cosine_to_smallvehicle']
    freq = np.asarray([centroid['train_gt_frequency'][n] for n in names])
    fig, ax = plt.subplots(figsize=(6.2,4.2), constrained_layout=True)
    for i,n in enumerate(names):
        ax.scatter(freq[i], sim_delta[n], s=35)
        ax.annotate(n, (freq[i], sim_delta[n]), xytext=(4,4), textcoords='offset points', fontsize=7)
    ax.axhline(0, color='black', lw=.8); ax.set_xscale('log')
    ax.set(xlabel='Training GT frequency (log scale)', ylabel='Δ cosine to small-vehicle center',
           title='Does training move class centers toward the most frequent subtype?')
    fig.savefig(out/'centroid_attraction_vs_frequency.png', dpi=200); fig.savefig(out/'centroid_attraction_vs_frequency.svg'); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5,6), constrained_layout=True)
    dmat = np.asarray(centroid['pairwise_cosine_target']) - np.asarray(centroid['pairwise_cosine_init'])
    im = ax.imshow(dmat, cmap='coolwarm', vmin=-max(abs(dmat.min()),abs(dmat.max())), vmax=max(abs(dmat.min()),abs(dmat.max())))
    ax.set(xticks=range(10), yticks=range(10), xticklabels=names, yticklabels=names,
           title='Change in image-weighted class-center cosine\n(target − initialization)')
    ax.tick_params(axis='x', labelrotation=55)
    for t in ax.get_xticklabels(): t.set_ha('right')
    fig.colorbar(im, ax=ax, label='Δ cosine similarity')
    fig.savefig(out/'class_centroid_similarity_delta.png', dpi=200); fig.savefig(out/'class_centroid_similarity_delta.svg'); plt.close(fig)


def main():
    a = args(); out = Path(a.output_dir); out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    names_rows = json.loads(Path(a.fine_groups).read_text())['vehicle']
    names = [x['name'] for x in names_rows]
    d = Path(a.feature_dir)
    tt, it = load_npz(d/'target_train.npz'), load_npz(d/'init_train.npz')
    te, ie = load_npz(d/'target_test.npz'), load_npz(d/'init_test.npz')
    for left, right in ((tt,it),(te,ie)):
        assert np.array_equal(left['labels'], right['labels'])
        assert np.array_equal(left['image_ids'], right['image_ids'])
    assert all(len(v['features']) == len(v['labels']) == len(v['image_ids']) for v in (tt,it,te,ie))
    seeds = [int(s) for s in a.seeds.split(',') if s.strip()]
    probe_report = {}
    for key, train_row, test_row in (('target',tt,te),('initialization',it,ie)):
        split_rows = []
        test_cms = []
        validation_cms = []
        test_recalls = []
        val_recalls = []
        for seed in seeds:
            tr_mask, val_mask = image_split(train_row['image_ids'], train_row['labels'], seed)
            selected, image_coverage = balanced_sample(train_row['image_ids'], train_row['labels'], tr_mask,
                                                       seed+70000, a.balanced_per_class, a.max_per_image_class)
            model, mean, std = fit_logistic(train_row['features'], train_row['labels'], selected, a.l2, seed)
            val_report, _ = evaluate_probe(train_row['features'][val_mask], train_row['labels'][val_mask], model, mean, std)
            test_report, _ = evaluate_probe(test_row['features'], test_row['labels'], model, mean, std)
            split_rows.append(dict(seed=seed, train_images=int(len(set(train_row['image_ids'][tr_mask]))),
                                   validation_images=int(len(set(train_row['image_ids'][val_mask]))),
                                   balanced_train_rois_per_class=a.balanced_per_class,
                                   selected_train_rois=int(len(selected)),
                                   selected_train_images_per_class=image_coverage,
                                   validation=val_report, test5=test_report))
            validation_cms.append(np.asarray(val_report['confusion']))
            test_cms.append(np.asarray(test_report['confusion']))
            val_recalls.append([r['recall'] for r in val_report['per_class']])
            test_recalls.append([r['recall'] for r in test_report['per_class']])
            print('PROBE', key, seed, 'val_ba', val_report['balanced_accuracy'],
                  'test5_ba', test_report['balanced_accuracy'], flush=True)
        # Keep fractional mean counts across split seeds.  Rounding each cell
        # independently distorts rare-class rows (and can create impossible
        # 100% recall for a one-example class).
        val_cm = np.mean(validation_cms, axis=0)
        test_cm = np.mean(test_cms, axis=0)
        val_recall_mean = np.nanmean(np.asarray(val_recalls), axis=0)
        test_recall_mean = np.nanmean(np.asarray(test_recalls), axis=0)
        probe_report[key] = dict(
            runs=split_rows,
            validation_ba_mean=float(np.mean([r['validation']['balanced_accuracy'] for r in split_rows])),
            validation_ba_std=float(np.std([r['validation']['balanced_accuracy'] for r in split_rows], ddof=1)) if len(seeds)>1 else 0,
            test5_ba_mean=float(np.mean([r['test5']['balanced_accuracy'] for r in split_rows])),
            test5_ba_std=float(np.std([r['test5']['balanced_accuracy'] for r in split_rows], ddof=1)) if len(seeds)>1 else 0,
            validation_confusion=val_cm.tolist(), test5_confusion=test_cm.tolist(),
            validation_per_class=[dict(name=names[k],recall=float(val_recall_mean[k])) for k in range(10)],
            test5_per_class=[dict(name=names[k],recall=float(test_recall_mean[k]),support=int(te['labels'].tolist().count(k))) for k in range(10)])

    drift = {}
    for k,name in enumerate(names):
        cos = np.sum(te['features'][te['labels']==k] * ie['features'][ie['labels']==k], axis=1)
        vals = 1 - cos
        drift[name] = dict(mean=float(vals.mean()), median=float(np.median(vals)),
                           p90=float(np.quantile(vals,.9)), count=int(len(vals)))
    drift_report = dict(per_class=drift,
                        overall=float(np.mean(1-np.sum(te['features']*ie['features'],axis=1))))

    c_t = image_weighted_centroids(tt); c_i = image_weighted_centroids(it)
    sim_t, sim_i = c_t @ c_t.T, c_i @ c_i.T
    small = names.index('small-vehicle')
    attraction = {}
    for k,n in enumerate(names):
        others = [j for j in range(10) if j not in (k, small)]
        own_to_small = (sim_t[k,small] - sim_i[k,small]) if k != small else 0.0
        general = float(np.mean(sim_t[k,others] - sim_i[k,others])) if others else 0.0
        attraction[n] = dict(delta_cosine_to_smallvehicle=float(own_to_small),
                             delta_cosine_to_other_classes=general,
                             small_specific_excess=float(own_to_small-general))
    # Train domain frequencies are included from the established full-train annotation audit.
    train_freq = dict(zip(names,[65735,8613,809,23419,758,25822,190243,1042,386,42923]))
    centroid = dict(train_gt_frequency=train_freq,
                    delta_cosine_to_smallvehicle={n:attraction[n]['delta_cosine_to_smallvehicle'] for n in names},
                    small_attraction_detail=attraction,
                    pairwise_cosine_init=sim_i.tolist(), pairwise_cosine_target=sim_t.tolist(),
                    centroid_method='normalize each image/class mean embedding; average equally over anchor images; normalize class center')

    if a.det_report:
        det = json.loads(Path(a.det_report).read_text())['vehicle_detection_per_subtype']
    else:
        det = eval_detection_per_subtype(a.coco, a.predictions, names_rows)
    full_report = dict(
        checkpoint='work_dirs/transport_baseline_intraorth_fulltrain_axes_test5_20261019/train/best.pth',
        initialization='SLIP_RS_L.pth',
        feature_source='cached GT-aligned 512-D vehicle RoI classification embeddings; frozen eval mode',
        probe_protocol=dict(train_images=512, split=f'{len(seeds)} deterministic 75/25 image-disjoint anchor splits',
                            samples_per_class=a.balanced_per_class, max_rois_per_image_per_class=a.max_per_image_class,
                            l2=a.l2, standardization='fit on balanced training RoIs only',
                            labels='10 seen vehicle domain_id values',
                            test5_note='test5 is evaluated as supplied; classes with very low GT counts have high uncertainty'),
        subtype_names=names, probes=probe_report, feature_drift=drift_report,
        centroid_analysis=centroid, vehicle_detection_per_subtype=det,
        interpretation_limits=[
            'A linear probe tests linearly decodable fine-subtype information in GT-aligned RoI embeddings; it is not the detector class output, which is only coarse vehicle.',
            'Detection AP by subtype uses the same vehicle score for every subtype; it measures localization/ranking on that subtype, not fine-class recognition.',
            'Positive change in cosine to small-vehicle alone is not sufficient evidence of attraction; compare small_specific_excess against changes to the other class centers.',
            'The test5 support for rare classes is very small, so those class-specific estimates are descriptive.'
        ])
    (out/'report.json').write_text(json.dumps(full_report, ensure_ascii=False, indent=2)+'\n')
    make_plots(out,names,probe_report,drift_report,centroid,det)
    print('REPORT', out/'report.json', flush=True)


if __name__ == '__main__':
    main()

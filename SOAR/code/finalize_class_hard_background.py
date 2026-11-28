"""Preserve foreground prototypes exactly; build hard-background axes and calibrate scales."""
import hashlib
import json
from pathlib import Path
import torch
import torch.nn.functional as F
from transport_migration.full_train_axes import atomic_json

WORK = Path(__file__).resolve().parents[1]
CACHE = Path('/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_baseline_ort_fulltrain_axes_test5_20261019/all_train_axes')


def main():
    torch.set_num_threads(1)
    request = json.loads((WORK / 'request.json').read_text())
    source = Path(request['source_experiment'])
    old = torch.load(source / 'class_visual_axes.pth', map_location='cpu', weights_only=False)
    audit = json.loads((CACHE / 'complete.json').read_text())
    hard = WORK / 'hard_background_cache'
    completed = [json.loads((hard / f'completed_rank{r}.json').read_text()) for r in range(2)]
    assert sum(v['processed'] for v in completed) == audit['images']
    sums = torch.zeros(3, 512, dtype=torch.float64)
    counts = torch.zeros(3, dtype=torch.long)
    boxes = counts.clone()
    absent = counts.clone()
    top_scores = torch.zeros(3, dtype=torch.float64)
    rpn_scores = top_scores.clone()
    image_count = 0
    for shard in audit['shards']:
        originals = torch.load(CACHE / shard, map_location='cpu', weights_only=False)
        rows = torch.load(hard / shard, map_location='cpu', weights_only=False)
        assert len(rows) == len(originals)
        for original, row in zip(originals, rows):
            assert row['image_id'] == original['info']['id']
            image_count += 1
            for c in range(3):
                values = row['class_negative_features'][c]
                assert len(values) <= min(16, row['candidates'])
                assert len(values) == len(row['class_negatives'][c]) == len(row['class_scores'][c])
                assert len(values) <= row['eligible_counts'][c]
                assert bool((row['class_scores'][c] >= 0).all())
                assert bool((row['class_scores'][c] > row['class_background_scores'][c]).all())
                if len(values) > 1:
                    from mmdet.core import bbox_overlaps
                    pair_iou = bbox_overlaps(row['class_negatives'][c], row['class_negatives'][c])
                    pair_iou.fill_diagonal_(0)
                    assert float(pair_iou.max()) <= 0.500001
                if len(values):
                    sums[c] += values.double().mean(0)
                    counts[c] += 1
                    boxes[c] += len(values)
                    absent[c] += int(not bool((original['labels'] == c+1).any()))
                    top_scores[c] += row['class_scores'][c].double().mean()
                    rpn_scores[c] += row['rpn_top16_scores'][c].double().mean()
    assert image_count == audit['images'] and bool((counts > 0).all()) and bool((absent > 0).all())
    neg = F.normalize(sums/counts[:,None], dim=-1).float()
    pos = old['pos_proto'].clone()
    axes = F.normalize(pos-neg, dim=-1)
    projection_sum = torch.zeros(3,dtype=torch.float64)
    projection_sq = projection_sum.clone()
    positive_counts = counts.new_zeros(3)
    for shard in audit['shards']:
        for row in torch.load(CACHE / shard, map_location='cpu', weights_only=False):
            for c in range(3):
                values = row['positive_features'][row['labels'] == c+1].double()
                if len(values):
                    projections = values @ axes[c].double()
                    projection_sum[c] += projections.mean()
                    projection_sq[c] += projections.square().mean()
                    positive_counts[c] += 1
    assert positive_counts.tolist() == old['positive_images']
    var = projection_sq/positive_counts - (projection_sum/positive_counts).square()
    assert bool((var > 1e-6).all())
    payload = {**old, 'axes': axes, 'pos_proto': pos, 'neg_proto': neg,
        'scales': var.sqrt().float(), 'projection_means': (projection_sum/positive_counts).tolist(),
        'source': 'full train; IoU zero; class probability>=0.5 and above background probability; NMS0.5 then top16 per image/class; no fill',
        'background_images': counts.tolist(), 'background_boxes': boxes.tolist(),
        'background_images_without_class_gt': absent.tolist(),
        'mean_selected_class_logits': (top_scores/counts).tolist(),
        'mean_rpn_top16_class_logits': (rpn_scores/counts).tolist(),
        'old_new_axis_cosines': (old['axes']*axes).sum(-1).tolist(),
        'hard_background_cache': str(hard), 'class_probability_threshold': 0.5, 'require_class_above_background': True, 'background_nms_iou': 0.5, 'background_max_per_image_class': 16, 'background_no_fill': True}
    assert torch.equal(payload['pos_proto'], old['pos_proto'])
    for key in ['axis_source_experiment','hard_background_axes_shared_with']:
        payload.pop(key, None)
    assert torch.isfinite(axes).all()
    torch.save(payload, WORK/'class_visual_axes.pth')
    meta = {k:v for k,v in payload.items() if not torch.is_tensor(v)}
    meta.update(scales=payload['scales'].tolist(), axis_norms=axes.norm(dim=-1).tolist(),
                sha256=hashlib.sha256((WORK/'class_visual_axes.pth').read_bytes()).hexdigest(),
                foreground_bitwise_equal=True)
    atomic_json(WORK/'class_visual_axes.json',meta)
    atomic_json(hard/'complete.json',dict(images=image_count, shards=audit['shards'],
        annotation_sha256=audit['annotation_sha256'], checkpoint_sha256=audit['checkpoint_sha256'],
        background_images=counts.tolist(), policy=payload['source']))
    print(json.dumps(meta,indent=2),flush=True)


if __name__ == '__main__':
    main()

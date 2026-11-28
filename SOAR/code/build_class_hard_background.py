"""Mine all training images with the initial detector; retain per-class boxes for refresh."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F
from mmcv import Config
from mmcv.runner import load_checkpoint, set_random_seed
from mmdet.models import build_detector
from mmdet.core import bbox2roi
from transport_migration.full_train_axes import atomic_json, boxes_for, digest, embeddings, image_features
from class_hard_background import background_candidates, select_highconfidence_per_class

WORK = Path(__file__).resolve().parents[1]
CACHE = Path('/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_baseline_ort_fulltrain_axes_test5_20261019/all_train_axes')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--world-size', type=int, default=2)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    set_random_seed(3407, deterministic=True)
    audit = json.loads((CACHE / 'complete.json').read_text())
    cfg = Config.fromfile(str(WORK / 'source_snapshot/transport_migration/base_extract.py'))
    assert digest(cfg.load_from) == audit['checkpoint_sha256']
    assert digest(audit['annotation']) == audit['annotation_sha256']
    data = json.loads(Path(audit['annotation']).read_text())
    by_image = defaultdict(list)
    for ann in data['annotations']:
        by_image[ann['image_id']].append(ann)
    out = WORK / ('hard_background_smoke' if args.smoke else 'hard_background_cache')
    out.mkdir(exist_ok=True)
    model = build_detector(cfg.model)
    model.init_weights()
    load_checkpoint(model, cfg.load_from, map_location='cpu')
    model.cuda().eval().requires_grad_(False)
    roi, head = model.roi_head, model.roi_head.bbox_head
    with torch.no_grad():
        texts = model.extract_text_embedding(['vehicle', 'ship', 'plane'], device='cuda', train_mode=False)
        texts = F.normalize(texts.float(), dim=-1)
    assert texts.shape == (4, 512)
    processed, started, verified = 0, time.time(), False
    selected_boxes = [0,0,0]
    selected_images = [0,0,0]
    report = dict(rank=args.rank, status='mining', source_cache=str(CACHE),
                  annotation_sha256=audit['annotation_sha256'], checkpoint_sha256=audit['checkpoint_sha256'],
                  selection='all train images; IoU zero; class logit>=0 and >background logit; per-class NMS0.5 then top16; no fill',
                  sample_images=[])
    with torch.no_grad():
        for shard_index, shard in enumerate(audit['shards']):
            if shard_index % args.world_size != args.rank:
                continue
            target = out / shard
            if target.exists() and not args.smoke:
                saved_rows = torch.load(target, map_location='cpu', weights_only=False)
                processed += len(saved_rows)
                for saved_row in saved_rows:
                    for c in range(3):
                        size = len(saved_row['class_negatives'][c])
                        selected_boxes[c] += size
                        selected_images[c] += int(size > 0)
                continue
            originals = torch.load(CACHE / shard, map_location='cpu', weights_only=False)
            if args.smoke:
                originals = originals[:3]
            rows = []
            for original in originals:
                info = original['info']
                features, scale, meta = image_features(model, cfg, info)
                proposals = model.rpn_head.simple_test_rpn(features, [meta])[0][:, :4]
                all_gt = boxes_for(by_image[info['id']], 'cuda') * scale
                candidates = background_candidates(proposals, all_gt)
                vectors = embeddings(roi, features, candidates)
                logits = head.logit_scale.exp() * vectors @ texts.T
                if len(candidates) and not verified:
                    boxes = candidates[:16]
                    rois = bbox2roi([boxes])
                    ext = roi.bbox_roi_extractor
                    actual, _ = head.forward_test(ext(features[:ext.num_inputs], rois), texts, rois, dosl_text_anchors=None)
                    torch.testing.assert_close(logits[:len(boxes)], actual.float(), atol=2e-5, rtol=2e-5)
                    report['detector_score_oracle_max_error'] = float((logits[:len(boxes)] - actual).abs().max())
                    # Same initial embedding path as the immutable foreground cache.
                    pos_boxes = original['boxes'][:16].cuda()
                    if len(pos_boxes):
                        pos_current = embeddings(roi, features, pos_boxes).cpu()
                        torch.testing.assert_close(pos_current, original['positive_features'][:16], atol=2e-5, rtol=2e-5)
                    verified = True
                ids = select_highconfidence_per_class(candidates, logits)
                row = dict(image_id=info['id'], candidates=len(candidates),
                           class_negatives=[candidates[v].cpu() for v in ids],
                           class_negative_features=[vectors[v].cpu() for v in ids],
                           class_scores=[logits[v, c].cpu() for c, v in enumerate(ids)],
                           class_background_scores=[logits[v, 3].cpu() for v in ids],
                           eligible_counts=[int(((logits[:,c]>=0)&(logits[:,c]>logits[:,3])).sum()) for c in range(3)],
                           rpn_top16_scores=[logits[:16, c].cpu() for c in range(3)])
                for c in range(3):
                    selected_boxes[c] += len(ids[c])
                    selected_images[c] += int(len(ids[c]) > 0)
                report.update(selected_boxes=selected_boxes, selected_images=selected_images)
                rows.append(row)
                processed += 1
                if len(report['sample_images']) < 5:
                    report['sample_images'].append(dict(image_id=info['id'], candidates=len(candidates),
                        coarse_present=original['labels'].unique().tolist(),
                        selected=[len(v) for v in ids],
                        pairwise_selected_overlap=[len(set(ids[a].tolist()) & set(ids[b].tolist()))
                                                   for a,b in [(0,1),(0,2),(1,2)]],
                        class_top_mean=[float(logits[v,c].mean()) if len(v) else None for c,v in enumerate(ids)]))
                if processed % 16 == 0:
                    report.update(processed=processed, elapsed_seconds=time.time()-started)
                    atomic_json(out / f'progress_rank{args.rank}.json', report)
            tmp = target.with_suffix('.tmp')
            torch.save(rows, tmp)
            tmp.replace(target)
            report.update(processed=processed, last_shard=shard, elapsed_seconds=time.time()-started)
            atomic_json(out / f'progress_rank{args.rank}.json', report)
            print('HARD_BACKGROUND', args.rank, processed, shard, report['elapsed_seconds'], flush=True)
            if args.smoke:
                break
    assert verified or processed > 0
    report.update(status='completed', processed=processed, elapsed_seconds=time.time()-started)
    atomic_json(out / f'completed_rank{args.rank}.json', report)


if __name__ == '__main__':
    main()

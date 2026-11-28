"""Derive filtered visual axes from an existing full-training feature cache.

The semantic-filtered annotation keeps image/box/category order unchanged and
only masks fine-domain labels.  This utility reuses the cached pretraining
features, writes task axes using only retained fine-labelled positives, and
links the original shards for the later paired-axis refresh.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np
import torch
import torch.nn.functional as F

from full_train_axes import digest, valid_annotations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-cache', type=Path, required=True)
    parser.add_argument('--annotation', type=Path, required=True)
    parser.add_argument('--output-cache', type=Path, required=True)
    args = parser.parse_args()
    source = args.source_cache.resolve()
    annotation = args.annotation.resolve()
    output = args.output_cache.resolve()
    output.mkdir(parents=True, exist_ok=False)

    audit = json.loads((source / 'complete.json').read_text())
    data = json.loads(annotation.read_text())
    assert len(data['images']) == audit['images']
    by_image = defaultdict(list)
    for ann in data['annotations']:
        by_image[ann['image_id']].append(ann)
    domains_by_image, categories_by_image = {}, {}
    filtered_image_counts = np.zeros(3, dtype=np.int64)
    filtered_box_counts = np.zeros(3, dtype=np.int64)
    for info in data['images']:
        valid = valid_annotations(info, by_image[info['id']])
        domains = np.asarray([a.get('domain_id', -1) for a in valid], dtype=np.int32)
        categories = np.asarray([a['category_id'] for a in valid], dtype=np.int16)
        domains_by_image[info['id']] = domains
        categories_by_image[info['id']] = categories
        for ci in range(3):
            count = int(((categories == ci + 1) & (domains >= 0)).sum())
            if count:
                filtered_image_counts[ci] += 1
                filtered_box_counts[ci] += count

    positive_sum = torch.zeros(3, 512, dtype=torch.float64)
    negative_sum = torch.zeros(512, dtype=torch.float64)
    negative_images = 0
    for shard_name in audit['shards']:
        rows = torch.load(source / shard_name, map_location='cpu', weights_only=False)
        for row in rows:
            image_id = row['info']['id']
            labels = row['labels'].numpy().astype(np.int16)
            domains = domains_by_image[image_id]
            categories = categories_by_image[image_id]
            assert np.array_equal(labels, categories), (
                f'Annotation/cache category order mismatch for image {image_id}')
            valid_domain = torch.as_tensor(domains >= 0)
            for ci in range(3):
                mask = (row['labels'] == ci + 1) & valid_domain
                positive = row['positive_features'][mask]
                if len(positive):
                    positive_sum[ci] += positive.double().mean(0)
            negative = row['negative_features']
            if len(negative):
                negative_sum += negative.double().mean(0)
                negative_images += 1

    assert (filtered_image_counts > 0).all() and negative_images > 0
    negative_proto = F.normalize(negative_sum, dim=0).float()
    for ci, name in enumerate(('vehicle', 'ship', 'plane')):
        positive_proto = F.normalize(positive_sum[ci], dim=0).float()
        axis = F.normalize(positive_proto - negative_proto, dim=0)
        assert torch.isfinite(axis).all()
        torch.save(dict(axis=axis, pos_proto=positive_proto,
                        neg_proto=negative_proto, split='train only',
                        domain_filter='domain_id >= 0'),
                   output / f'{name}_axis.pth')

    for shard_name in audit['shards']:
        (output / shard_name).symlink_to(source / shard_name)
    shutil.copy2(source / 'identity.json', output / 'identity.json')
    shutil.copy2(source / 'complete.json', output / 'complete.json')
    manifest = dict(
        source_cache=str(source), annotation=str(annotation),
        annotation_sha256=digest(annotation),
        source_annotation_sha256=audit['annotation_sha256'],
        positive_images=filtered_image_counts.tolist(),
        positive_boxes=filtered_box_counts.tolist(),
        background_images=negative_images,
        axis_files=[f'{name}_axis.pth' for name in ('vehicle', 'ship', 'plane')])
    (output / 'filtered_axis_manifest.json').write_text(
        json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    main()

"""Build three class-specific visual axes from the complete training cache."""
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def main(cache_dir, output_path):
    cache_dir = Path(cache_dir)
    audit = json.loads((cache_dir / 'complete.json').read_text())
    positive_sum = torch.zeros(3, 512, dtype=torch.float64)
    background_sum = torch.zeros(3, 512, dtype=torch.float64)
    image_counts = torch.zeros(3, dtype=torch.long)
    positive_boxes = torch.zeros(3, dtype=torch.long)
    background_images = torch.zeros(3, dtype=torch.long)
    for shard in audit['shards']:
        for row in torch.load(cache_dir / shard, map_location='cpu', weights_only=False):
            labels = row['labels']
            for class_id in range(3):
                positive = row['positive_features'][labels == class_id + 1]
                if not len(positive):
                    continue
                negative = row['negative_features']
                positive_sum[class_id] += positive.double().mean(0)
                image_counts[class_id] += 1
                positive_boxes[class_id] += len(positive)
                if len(negative):
                    background_sum[class_id] += negative.double().mean(0)
                    background_images[class_id] += 1
    assert bool((image_counts > 0).all() and (background_images > 0).all())
    positive = F.normalize(positive_sum / image_counts[:, None], dim=-1).float()
    background = F.normalize(background_sum / background_images[:, None], dim=-1).float()
    axes = F.normalize(positive - background, dim=-1)
    assert torch.isfinite(axes).all()
    payload = dict(
        axes=axes,
        pos_proto=positive,
        neg_proto=background,
        names=['vehicle', 'ship', 'plane'],
        source='complete train-only full_train_axes cache; background from images containing corresponding coarse class',
        annotation_sha256=audit['annotation_sha256'],
        checkpoint_sha256=audit['checkpoint_sha256'],
        positive_images=image_counts.tolist(),
        positive_boxes=positive_boxes.tolist(),
        background_images=background_images.tolist(),
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    digest = hashlib.sha256(output_path.read_bytes()).hexdigest()
    output_path.with_suffix('.json').write_text(json.dumps(
        {k: v for k, v in payload.items() if not torch.is_tensor(v)} |
        {'axis_norms': axes.norm(dim=-1).tolist(), 'sha256': digest}, indent=2))
    print(json.dumps(dict(output=str(output_path), axis_norms=axes.norm(dim=-1).tolist(),
                          positive_images=image_counts.tolist(),
                          background_images=background_images.tolist()), indent=2))


if __name__ == '__main__':
    import sys
    main(sys.argv[1], sys.argv[2])

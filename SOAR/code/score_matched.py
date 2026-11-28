import argparse
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path('/storage/disk1/ywj/SLIP-RS')
parser = argparse.ArgumentParser(description='Score matched SOAR predictions.')
parser.add_argument('output_dir', type=Path)
parser.add_argument('--union-annotation', type=Path, default=
                    ROOT / 'remote_hbb_benchmark/assets/ort_fulltrain_matched/seen_unseen_matched_union.json')
parser.add_argument('--seen-annotation', type=Path, default=
                    ROOT / 'remote_hbb_benchmark/assets/lae_seen_leaf_matched/lae_seen_leaf_matched.json')
parser.add_argument('--unseen-annotation', type=Path, default=
                    ROOT / 'remote_hbb_benchmark/assets/lae_unseen_leaf_full/lae_unseen_leaf_full.json')
args = parser.parse_args()
OUT = args.output_dir.resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'source_snapshot'))
from transport_migration.evaluate import evaluate

union_path = args.union_annotation
annotations = {
    'seen': args.seen_annotation,
    'unseen': args.unseen_annotation,
}

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

union = json.loads(union_path.read_text())
with (OUT / 'predictions_union.pkl').open('rb') as handle:
    predictions = pickle.load(handle)
assert len(predictions) == len(union['images']) == 7615
assert all(len(row) == 3 for row in predictions)
for row in predictions:
    for boxes in row:
        assert boxes.ndim == 2 and boxes.shape[1] == 5
        assert np.isfinite(boxes).all()
        assert ((boxes[:, 4] >= 0) & (boxes[:, 4] <= 1)).all()
        assert (boxes[:, 2:4] >= boxes[:, :2]).all()

ids = [image['id'] for image in union['images']]
assert len(set(ids)) == len(ids)
by_id = dict(zip(ids, predictions))
reports, split_ids = {}, {}
for name, annotation in annotations.items():
    dataset = json.loads(annotation.read_text())
    split_ids[name] = {image['id'] for image in dataset['images']}
    rows = [by_id[image['id']] for image in dataset['images']]
    assert len(rows) == {'seen': 4583, 'unseen': 3032}[name]
    with (OUT / f'predictions_{name}.pkl').open('wb') as handle:
        pickle.dump(rows, handle, protocol=pickle.HIGHEST_PROTOCOL)
    reports[name] = evaluate(rows, annotation, OUT / f'metrics_{name}.json', selected_groups=[name])
    assert [reports[name]['groups'][name][cls]['gt'] for cls in ('vehicle', 'ship', 'plane')] == [1926, 594, 3676]
assert not split_ids['seen'] & split_ids['unseen']
assert split_ids['seen'] | split_ids['unseen'] == set(ids)
meta_path = OUT / 'metadata.json'
meta = json.loads(meta_path.read_text())
meta.update(
    splits={'seen': 4583, 'unseen': 3032},
    predictions_sha256=sha(OUT / 'predictions_union.pkl'),
    split_annotation_sha256={name: sha(path) for name, path in annotations.items()},
    protocol=reports['seen']['protocol'],
)
meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))

lines = [
    f"# {meta['model']}: 7,615-image matched evaluation",
    '',
    f"Checkpoint: `{meta['checkpoint']}`",
    f"Checkpoint SHA256: `{meta['checkpoint_sha256']}`",
    f"CUDA device: {meta['cuda_visible_devices']}. Inference ran once on the 7,615-image union and was split by image ID into Seen (4,583) and Unseen (3,032).",
    'Metrics are percentages; AP is COCO AP at IoU .50:.95, AP50 is at IoU .50, and AR uses maxDets=1500. Macro is the mean across vehicle, ship, and plane. Exact zero is shown as a dash.',
    '',
    '| Split | Class | AP | AP50 | AR |',
    '|---|---|---:|---:|---:|',
]
for name in ('seen', 'unseen'):
    for cls in ('vehicle', 'ship', 'plane', 'macro'):
        row = reports[name]['groups'][name][cls]
        values = ['-' if row[key] in (0, None) else f'{100 * row[key]:.2f}' for key in ('AP', 'AP50', 'AR')]
        lines.append('| ' + ' | '.join((name, cls, *values)) + ' |')
lines.append('')
(OUT / 'RESULTS.md').write_text('\n'.join(lines))
print('\n'.join(lines), flush=True)

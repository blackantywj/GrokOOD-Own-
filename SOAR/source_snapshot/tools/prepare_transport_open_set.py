"""Create compact, auditable binary coarse-task views without changing the release."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, separators=(',', ':'))


def prepare(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not (source / 'annotations/train.json').exists():
        source = source / 'transport_open_set'
    groups = json.loads((source / 'evaluation_groups.json').read_text())
    taxonomy = json.loads((source / 'taxonomy.json').read_text())
    seen, unseen = [set(groups[k + '_leaf_category_ids']) for k in ('seen', 'unseen')]
    assert not seen & unseen
    fine = {c['id']: c for c in taxonomy['level2_categories']}
    tasks = {}
    for coarse in taxonomy['level1_categories']:
        ids = sorted(i for i in seen if fine[i]['level1_category_id'] == coarse['id'])
        tasks[coarse['id']] = dict(name=coarse['name'], seen_ids=ids,
            unseen_ids=sorted(i for i in unseen if fine[i]['level1_category_id'] == coarse['id']),
            domain_prompts=[fine[i]['name'] for i in ids],
            mapping={i: j for j, i in enumerate(ids)})
    output.mkdir(parents=True, exist_ok=False)
    report = dict(source=str(source), tasks=tasks, hashes={}, splits={})
    all_ids = {}
    for split in ('train', 'test'):
        path = source / 'annotations' / (split + '.json')
        print('READ', path, flush=True)
        report['hashes'][str(path)] = sha256(path)
        data = json.loads(path.read_text())
        images = data['images']
        image_ids = {i['id'] for i in images}
        assert len(image_ids) == len(images)
        all_ids[split] = image_ids
        missing = [i['file_name'] for i in images
                   if not (source / split / 'images' / i['file_name']).is_file()]
        if missing:
            raise FileNotFoundError(str(missing[:10]))
        rows, counts, ann_ids = defaultdict(list), Counter(), set()
        for ann in data['annotations']:
            aid, cid, fid = ann['id'], ann['category_id'], ann.get('level2_category_id')
            assert aid not in ann_ids and ann['image_id'] in image_ids
            ann_ids.add(aid)
            assert cid == ann['level1_category_id'] and cid in tasks
            assert fid is None or fine[fid]['level1_category_id'] == cid
            if split == 'train' and fid in unseen:
                raise ValueError('Unseen fine class found in train: ' + str(fid))
            status = 'seen' if fid in seen else 'unseen' if fid in unseen else 'partial'
            counts[(cid, status)] += 1
            item = {k: ann[k] for k in ('id', 'image_id', 'category_id', 'bbox', 'area', 'iscrowd')}
            item.update(level2_category_id=fid, fine_status=status,
                        domain_id=tasks[cid]['mapping'].get(fid, -1))
            rows[cid].append(item)
        report['splits'][split] = dict(images=len(images), annotations=len(ann_ids), tasks={})
        for cid, task in tasks.items():
            dest = output / task['name']
            dest.mkdir(exist_ok=True)
            positive_ids = {a['image_id'] for a in rows[cid]}
            # Training retains every image containing this coarse category;
            # test retains every released image, including true negatives.
            selected = [i for i in images if split == 'test' or i['id'] in positive_ids]
            payload = dict(images=[{k: i[k] for k in ('id', 'file_name', 'width', 'height')}
                                   for i in selected], annotations=rows[cid],
                           categories=[dict(id=cid, name=task['name'])])
            target = dest / (split + '.json')
            write_json(target, payload)
            report['splits'][split]['tasks'][task['name']] = dict(
                images=len(selected), boxes=len(rows[cid]),
                **{s: counts[cid, s] for s in ('seen', 'unseen', 'partial')})
            print(split, task['name'], report['splits'][split]['tasks'][task['name']], flush=True)
        del data, rows
    assert not all_ids['train'] & all_ids['test']
    report['image_ids_disjoint'] = True
    report['protocol'] = ('Three independent coarse detectors; fine IDs supervise only auxiliary '
        'within-coarse constraints. Partial labels remain coarse positives with domain_id=-1. '
        'No fine-class predictions or unknown-rejection score. Test uses all released images.')
    write_json(output / 'protocol.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepare(args.source, args.output)

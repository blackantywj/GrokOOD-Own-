"""Compact immutable COCO views and train-only stratified anchor manifests."""
import json, random, hashlib
from pathlib import Path
from collections import defaultdict, Counter
ROOT = Path(__file__).resolve().parent
DATA = Path('/storage/disk1/ywj/data/transport_open_set/transport_open_set')
OUT = ROOT/'assets'
NAMES = ['vehicle', 'ship', 'plane']
def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')))
def main():
    OUT.mkdir(exist_ok=True)
    groups = json.loads((DATA/'evaluation_groups.json').read_text())
    taxonomy = json.loads((DATA/'class_mapping.json').read_text())
    seen = set(groups['seen_leaf_category_ids'])
    unseen = set(groups['unseen_leaf_category_ids'])
    fine = [[c for c in taxonomy if c['id'] in seen and c['level1_category_id']==k] for k in (1,2,3)]
    mapping = {}
    for classes in fine:
        mapping.update({c['id']:i for i,c in enumerate(classes)})
    write(OUT/'fine_groups.json', {n:cs for n,cs in zip(NAMES,fine)})
    audit = {}
    for split in ['train','test']:
        source = DATA/'annotations'/f'{split}.json'
        raw = json.loads(source.read_text())
        anns = []
        for a in raw['annotations']:
            a = {k:a[k] for k in ('id','image_id','category_id','bbox','area','iscrowd','level2_category_id')}
            a['domain_id'] = mapping.get(a['level2_category_id'], -1)
            assert split!='train' or a['level2_category_id'] not in unseen
            anns.append(a)
        imgs = [{k:i[k] for k in ('id','file_name','width','height')} for i in raw['images']]
        compact = dict(images=imgs,annotations=anns,categories=raw['categories'])
        write(OUT/f'{split}.json',compact)
        audit[split] = dict(images=len(imgs), boxes=len(anns), missing_fine=sum(a['domain_id']<0 for a in anns), by_major=dict(Counter(a['category_id'] for a in anns)))
        if split=='train':
            by_image=defaultdict(list); candidates=defaultdict(set)
            for a in anns:
                by_image[a['image_id']].append(a)
                if a['domain_id']>=0: candidates[(a['category_id'], a['domain_id'])].add(a['image_id'])
            lookup={i['id']:i for i in imgs}
            manifests={}
            for k,name in enumerate(NAMES,1):
                rng=random.Random(3407)
                pools=[]
                for d in range(len(fine[k-1])):
                    p=sorted(candidates[k,d]); rng.shuffle(p); pools.append(p)
                chosen=[]; used=set()
                while len(chosen)<512:
                    previous=len(chosen)
                    for pool in pools:
                        while pool and pool[-1] in used: pool.pop()
                        if pool:
                            v=pool.pop(); chosen.append(v); used.add(v)
                        if len(chosen)==512: break
                    if len(chosen)==previous: break
                manifests[name]=[dict(**lookup[i],annotations=by_image[i]) for i in chosen]
                covered={a['domain_id'] for i in chosen for a in by_image[i] if a['category_id']==k and a['domain_id']>=0}
                assert covered==set(range(len(fine[k-1]))), (name,covered)
            write(OUT/'anchor_manifest.json',dict(split='train only', seed=3407,images=manifests))
            smoke_ids=set(i['id'] for records in manifests.values() for i in records[:4])
            write(OUT/'smoke_train.json',dict(images=[i for i in imgs if i['id'] in smoke_ids],annotations=[a for a in anns if a['image_id'] in smoke_ids],categories=raw['categories']))
        else:
            ids={i['id'] for i in imgs[:6]}
            write(OUT/'smoke_test.json',dict(images=imgs[:6],annotations=[a for a in anns if a['image_id'] in ids],categories=raw['categories']))
        del raw, compact, anns
    audit['protocol']='All coarse GT retained; seen leaf labels alone supply within-major domains. No held-out labels used for fitting.'
    write(OUT/'data_audit.json',audit)
    print(json.dumps(audit,indent=2))
if __name__=='__main__': main()

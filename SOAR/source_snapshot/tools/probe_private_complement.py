"""Read-only check of evidence omitted by a group-centroid private readout."""
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from probe_private_background_evidence import group_comparison, image_weights
from run_fixed_prototype_experiment import sha256


def main():
    root = Path(__file__).resolve().parents[1]
    source = root/'dataset_stats/atr_umod_private_background_20260927_133631.json'
    record = json.loads(source.read_text())
    bank = json.loads(Path(record['bank']).read_text())
    cache_path = Path(record['feature_cache'])
    assert sha256(cache_path) == record['feature_cache_sha256']
    assert sha256(Path(record['bank'])) == record['hashes'][record['bank']]
    cache = np.load(cache_path)
    p, n = cache['positives'].astype(float), cache['negatives'].astype(float)
    u, b = np.array(bank['task_basis']), np.array(bank['basis'])
    rp, rn = p-(p@u)@u.T, n-(n@u)@u.T
    ep, en = rp-(rp@b)@b.T, rn-(rn@b)@b.T
    groups, pi, ni = (cache[k] for k in ('groups','positive_image_ids','negative_image_ids'))
    scores = dict(outside_group_norm=(np.linalg.norm(ep,axis=1),np.linalg.norm(en,axis=1)),
                  full_private_absolute_sum=(np.abs(rp).sum(1),np.abs(rn).sum(1)))
    results = {name: group_comparison(a,z,groups,pi,ni) for name,(a,z) in scores.items()}
    energy = {}
    for g in np.unique(groups):
        m = groups == g
        w = image_weights(pi[m])
        energy[int(g)] = float(np.sum(w*np.square(ep[m]).sum(1))/np.sum(w*np.square(rp[m]).sum(1)))
    now = datetime.now().astimezone()
    base = root/'dataset_stats'/('atr_umod_private_complement_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat = ('Frozen in-sample initialization diagnostic, not AP or conditional extra information. '
              'Image-balanced per-group weighting; only same-image backgrounds. '
              'AUC outside the centroid span does not prove the proposed readout will use it or '
              'improve unseen-class detection. Natural-coordinate absolute values depend on the embedding basis.')
    payload = dict(date=now.isoformat(), command=' '.join(sys.argv), source_report=str(source),
        dataset_root=record['dataset_root'], annotation=record['annotation'], split='train only',
        images=record['sampled_images'], gt=record['gt'], backgrounds=record['backgrounds'],
        results=results, private_energy_outside_group_span=energy, caveat=caveat,
        hashes={str(p):sha256(p) for p in (source,cache_path,Path(record['bank']),Path(__file__).resolve())})
    lines = ['# Private evidence outside group-centroid coordinates','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Split: train only','Command: '+payload['command'],
        f'Images: {payload["images"]}; GT: {payload["gt"]}; backgrounds: {payload["backgrounds"]}.','',
        '| Group | GT | Images | GT fraction | Outside-span private energy | Outside-span norm AUC | Full absolute-sum AUC |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for g,name in enumerate(('car','van','truck','bus')):
        r = results['outside_group_norm'][g]
        lines.append(f'| {name} | {r["gt"]} | {r["images"]} | {r["gt"]/payload["gt"]:.2%} | '
            f'{energy[g]:.6f} | {r["image_balanced_auc"]:.6f} | '
            f'{results["full_private_absolute_sum"][g]["image_balanced_auc"]:.6f} |')
    lines += ['', 'Conclusion: test whether the centroid-only readout excludes foreground/background evidence; '
        'do not equate dimensional/energy coverage with detection improvement.',
        'Image counts overlap; fractions use all sampled GT.', caveat, '']
    with base.with_suffix('.json').open('x') as f:
        json.dump(payload,f,indent=2)
    with base.with_suffix('.md').open('x') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))
    print('REPORT',base.with_suffix('.md'))


if __name__ == '__main__':
    main()

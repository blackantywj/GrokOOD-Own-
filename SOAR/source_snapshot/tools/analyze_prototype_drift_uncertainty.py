"""Paired image-level uncertainty for held-group axis-update diagnostics.

Bootstraps query images only, conditional on the fitted support axes and
trained detector. This is not a confidence interval for detector AP, training
randomness, or support-set fitting uncertainty. No fitted state is exported.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from probe_loso_prototype_evidence import split_images, balanced_weights
from probe_private_background_evidence import weighted_auc


def axis(p, n, groups, pi, ni):
    wp, wn = balanced_weights(groups, pi, ni)
    fg, bg = np.average(p, axis=0, weights=wp), np.average(n, axis=0, weights=wn)
    fg, bg = fg/np.linalg.norm(fg), bg/np.linalg.norm(bg)
    delta = fg-bg
    if np.linalg.norm(delta) < 1e-8:
        raise ValueError('Degenerate prototype direction')
    return delta/np.linalg.norm(delta)


def paired_interval(old, new, repetitions=2000):
    old, new = np.asarray(old, dtype=float), np.asarray(new, dtype=float)
    if old.shape != new.shape or old.ndim != 1 or not len(old):
        raise ValueError('Aligned nonempty image measurements required')
    d = new-old
    if not np.isfinite(d).all():
        raise ValueError('Finite image measurements required')
    # Local statistical RNG never mutates the training or global NumPy RNG.
    rng = np.random.default_rng(3407)
    samples = d[rng.integers(len(d), size=(repetitions, len(d)))].mean(1)
    return dict(images=len(d), old_mean=float(old.mean()), new_mean=float(new.mean()),
                delta_mean=float(d.mean()), ci95=np.quantile(samples, [.025,.975]).tolist(),
                positive_images=int((d>0).sum()), negative_images=int((d<0).sum()),
                tied_images=int((d==0).sum()))


def measurements(initial, final):
    for k in ('groups', 'positive_image_ids', 'negative_image_ids'):
        np.testing.assert_array_equal(initial[k], final[k])
    g, pi, ni = [initial[k] for k in ('groups','positive_image_ids','negative_image_ids')]
    p0,n0,p1,n1 = [np.asarray(v,dtype=float) for v in
        (initial['positives'],initial['negatives'],final['positives'],final['negatives'])]
    rows=[]
    for query in np.unique(g):
        sp,sn,qp,qn = split_images(g,pi,ni,int(query))
        old,new = axis(p0[sp],n0[sn],g[sp],pi[sp],ni[sn]),axis(p1[sp],n1[sn],g[sp],pi[sp],ni[sn])
        ps,ns = p1@np.stack((old,new),axis=1), n1@np.stack((old,new),axis=1)
        ids=np.intersect1d(pi[qp],ni[qn])
        pairs=np.array([[weighted_auc(ps[qp & (pi==i),j],ns[qn & (ni==i),j])
                         for j in range(2)] for i in ids])
        row=paired_interval(pairs[:,0],pairs[:,1])
        row.update(query_group=int(query),support_images=len(np.unique(pi[sp])),
                   support_gt=int(sp.sum()),query_gt=int(qp.sum()),
                   axis_cos=float(old@new),per_image_ids=ids.tolist(),
                   per_image_auc=pairs.tolist())
        rows.append(row)
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('work_dir',type=Path)
    args=parser.parse_args()
    work=args.work_dir.resolve()
    audit=json.loads((work/'protocol_audit.json').read_text())
    assert audit['status']=='completed', 'Require complete audited diagnostic run'
    report=json.loads((work/'prototype_drift_report.json').read_text())
    source=json.loads(Path(report['json']).read_text())
    paths=[work/(p+'_prototype_features.npz') for p in ('initial','polyak_final')]
    caches=[dict(np.load(p,allow_pickle=False)) for p in paths]
    rows=measurements(*caches)
    now=datetime.now().astimezone()
    root=Path(__file__).resolve().parents[1]
    base=root/'dataset_stats'/('atr_umod_drift_query_uncertainty_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Query-image paired bootstrap only, 2000 resamples, fixed local seed3407; '
        'conditional on support fits and detector. Every query-containing image is excluded '
        'from support axis fitting. Detector itself trained on all seen groups. '
        'Within-image GT-vs-fixed-initial-hard-background AUC, not test AP or detector OOD. '
        'Intervals do not include support sampling or training uncertainty. No axis is installed '
        'in a detector, no test labels, no threshold or hyperparameter selection.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),split='train only',
        annotation=source['annotation'],dataset_root=source['dataset_root'],
        source_report=report['json'],images=source['images'],gt=source['gt'],
        rows=rows,caveat=caveat,hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths+[Path(__file__),Path(report['json'])]})
    base.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    names={0:'car',1:'van',2:'truck',3:'bus'}
    lines=['# Paired query-image prototype drift evidence','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],
        'Annotation: '+payload['annotation'],'Split: train only',
        'Command: '+payload['command'],caveat,'',
        '| Query group | Support images/GT | Query images/GT (% cached GT) | Old axis AUC | Updated axis AUC | Delta | Conditional 95% CI |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'| {names[r["query_group"]]} | {r["support_images"]}/{r["support_gt"]} | '
            f'{r["images"]}/{r["query_gt"]} ({r["query_gt"]/source["gt"]:.2%}) | '
            f'{r["old_mean"]:.6f} | {r["new_mean"]:.6f} | {r["delta_mean"]:+.6f} | '
            f'[{r["ci95"][0]:+.6f}, {r["ci95"][1]:+.6f}] |')
    lines += ['', 'Interpretation: positive intervals support testing train-only adaptive '
        'prototypes, but cannot establish an AP gain or guarantee true unseen freight generalization.', '']
    base.with_suffix('.md').write_text('\n'.join(lines))
    print(base.with_suffix('.md'))


if __name__=='__main__':
    main()

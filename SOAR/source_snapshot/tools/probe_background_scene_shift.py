"""Train-only cross-fitted local-background diagnostic, not a deployable scorer.

Reference background RoIs were selected using training GT. Alternating halves
estimate a local mean and validate on disjoint negatives; foreground query labels
never enter support axes. The detector was still trained on all seen groups.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from analyze_prototype_drift_uncertainty import paired_interval
from probe_loso_prototype_evidence import split_images,balanced_weights
from probe_private_background_evidence import group_comparison,weighted_auc


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def support_geometry(p,n,g,pi,ni):
    wp,wn=balanced_weights(g,pi,ni)
    fg,bg=np.average(p,axis=0,weights=wp),np.average(n,axis=0,weights=wn)
    return unit(unit(fg)-unit(bg)),bg


def split_background(ids,fold):
    ref=np.zeros(len(ids),dtype=bool)
    for image in np.unique(ids):
        index=np.flatnonzero(ids==image)
        if len(index)<2:
            raise ValueError('Each image requires at least two negative RoIs')
        ref[index[fold::2]]=True
    return ref,~ref


def score_local(p,n,pi,ni,axis,global_bg,fold):
    ref,query=split_background(ni,fold)
    means={i:n[ref & (ni==i)].mean(0) for i in np.unique(ni)}
    if not set(pi).issubset(means):
        raise ValueError('Missing local reference backgrounds')
    pd=np.stack([means[i]-global_bg for i in pi])
    nd=np.stack([means[i]-global_bg for i in ni[query]])
    corrected_p,corrected_n=p-pd,n[query]-nd
    return dict(raw=(p@axis,n[query]@axis),
                centered=(corrected_p@axis,corrected_n@axis),
                centered_normalized=(unit(corrected_p)@axis,unit(corrected_n)@axis)),query,ref


def analyze(cache):
    p,n=[unit(cache[k].astype(float)) for k in ('positives','negatives')]
    g,pi,ni=[cache[k] for k in ('groups','positive_image_ids','negative_image_ids')]
    output=[]
    for group in np.unique(g):
        sp,sn,qp,qn=split_images(g,pi,ni,int(group))
        axis,bg=support_geometry(p[sp],n[sn],g[sp],pi[sp],ni[sn])
        ps,ns,pids,nids=p[qp],n[qn],pi[qp],ni[qn]
        per_image={key:[] for key in ('raw','centered','centered_normalized')}
        pooled={key:[] for key in per_image}
        image_ids=np.unique(pids)
        for fold in (0,1):
            scores,query,ref=score_local(ps,ns,pids,nids,axis,bg,fold)
            assert not (query & ref).any()
            for key,(a,b) in scores.items():
                summary=group_comparison(a,b,np.full(len(a),group),pids,nids[query])[int(group)]
                pooled[key].append(summary['image_balanced_auc'])
                per_image[key].append([weighted_auc(a[pids==i],b[nids[query]==i]) for i in image_ids])
        values={key:np.mean(v,axis=0) for key,v in per_image.items()}
        rows={key:dict(pooled_auc=float(np.mean(pooled[key])),
                      within_image=paired_interval(values['raw'],v)) for key,v in values.items()}
        # Independent background-half reproducibility of scene offsets.
        means=[]
        for fold in (0,1):
            ref,_=split_background(nids,fold)
            means.append(np.stack([ns[ref & (nids==i)].mean(0) for i in image_ids]))
        x,y=[m-m.mean(0) for m in means]
        reliability=float(np.sum(x*y)/np.sqrt(np.sum(x*x)*np.sum(y*y)))
        output.append(dict(group=int(group),support_images=len(np.unique(pi[sp])),
            support_gt=int(sp.sum()),query_images=len(image_ids),query_gt=int(qp.sum()),
            half_bg_offset_cosine=reliability,methods=rows))
    return output


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('work_dir',type=Path)
    args=parser.parse_args()
    work=args.work_dir.resolve()
    assert json.loads((work/'protocol_audit.json').read_text())['status']=='completed'
    report=json.loads((work/'prototype_drift_report.json').read_text())
    source=json.loads(Path(report['json']).read_text())
    paths=[work/(phase+'_prototype_features.npz') for phase in ('initial','polyak_final')]
    results={phase:analyze(dict(np.load(path,allow_pickle=False)))
             for phase,path in zip(('initial','polyak_final'),paths)}
    now=datetime.now().astimezone()
    base=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_background_scene_shift_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Train-only cached GT foreground and initial-model top16 true IoU-zero RPN backgrounds. '
        'TRUE negative selection uses GT: this is a privileged diagnostic, NOT deployable inference. '
        'Each query-group-containing image is excluded from support axis/global-background fitting. '
        'Detector itself was trained on all groups; held-group here refers to axis fitting only. '
        'Query backgrounds alternate reference/validation halves twice; validated negatives never '
        'contribute to their local mean. FG uses the same reference mean as validated negatives. '
        'Translation adds one common scalar per image before normalization, so within-image linear '
        'ranking must remain unchanged; only normalization can alter it. Intervals bootstrap query '
        'images conditional on support fits, not training/support uncertainty. No test fitting, '
        'detector change or hyperparameter scan. AUC improvements cannot predict detector AP.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        backgrounds=source['backgrounds'],counts=source['counts'],results=results,caveat=caveat,
        hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[Path(__file__)]})
    base.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    names={0:'car',1:'van',2:'truck',3:'bus'}
    lines=['# Cross-fitted local-background shift diagnostic','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Split: train only','Command: '+payload['command'],
        f'Images: {source["images"]}; GT: {source["gt"]}; backgrounds: {source["backgrounds"]}.',caveat,'',
        '| Phase | Query group | Support images/GT | Query images/GT (% all GT) | Method | Pooled AUC | Within-image AUC | Paired delta [95% CI] |',
        '|---|---|---:|---:|---|---:|---:|---:|']
    for phase,rows in results.items():
        for row in rows:
            for name,m in row['methods'].items():
                s=m['within_image']
                lines.append(f'| {phase} | {names[row["group"]]} | {row["support_images"]}/{row["support_gt"]} | '
                    f'{row["query_images"]}/{row["query_gt"]} ({row["query_gt"]/source["gt"]:.2%}) | {name} | '
                    f'{m["pooled_auc"]:.6f} | {s["new_mean"]:.6f} | {s["delta_mean"]:+.6f} '
                    f'[{s["ci95"][0]:+.6f},{s["ci95"][1]:+.6f}] |')
    lines += ['', 'Interpretation: centering-only gains locate cross-image ordering issues, not '
        'improved object separation within a scene. Normalized-centering must also improve '
        'within-image ordering before motivating a feature-level correction. Even positive '
        'results require a label-free background estimator to transfer to detection.','']
    base.with_suffix('.md').write_text('\n'.join(lines))
    print(base.with_suffix('.md'),flush=True)


if __name__=='__main__':
    main()

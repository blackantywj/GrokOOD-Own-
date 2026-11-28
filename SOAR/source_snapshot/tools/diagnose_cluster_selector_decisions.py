"""Separate fit/generalization failure from conditional selection headroom.

Replays SAVED coefficients, no refit/temperature search or test-data access.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from scipy.special import logsumexp
from probe_cluster_quality_selector import build_clusters,select_indices
from probe_multimodal_seen_preservation import image_fold
from diagnose_prototype_predictions import sha256


def decision_summary(clusters, theta, name):
    selected=select_indices(clusters,theta,name);rows=[]
    for c,index in zip(clusters,selected):
        if not c['eligible']:continue
        x=c['design'][name];q=c['quality'];scores=c['scores'];target=q/q.sum()
        old=np.log(scores);new=old+x@theta
        ix=int(np.flatnonzero(c['indices']==index)[0])
        old_ce=float(-target@(old-logsumexp(old)));new_ce=float(-target@(new-logsumexp(new)))
        # These only explain decisions AFTER the fixed selector is evaluated.
        rows.append(dict(image=c['image_id'],group=c['target_group'],
            q_before=float(q[0]),q_after=float(q[ix]),q_oracle=float(q.max()),
            changed=bool(ix!=0),conditional_ce_before=old_ce,conditional_ce_after=new_ce,
            original_tp=bool(c['winner_iou']>=.5),
            score_range_before=float(np.ptp(old)),score_range_after=float(np.ptp(new))))
    groups={}
    for group,label in [(-1,'all'),(0,'car'),(1,'van'),(2,'truck'),(3,'bus')]:
        local=rows if group<0 else [r for r in rows if r['group']==group]
        if not local:continue
        images=sorted({r['image'] for r in local})
        image_deltas=[np.mean([r['q_after']-r['q_before'] for r in local if r['image']==i]) for i in images]
        groups[label]=dict(clusters=len(local),images=len(images),
            mean_q_before=float(np.mean([r['q_before'] for r in local])),
            mean_q_after=float(np.mean([r['q_after'] for r in local])),
            mean_q_oracle=float(np.mean([r['q_oracle'] for r in local])),
            image_mean_q_delta=float(np.mean(image_deltas)),
            changed_fraction=float(np.mean([r['changed'] for r in local])),
            improved_fraction=float(np.mean([r['q_after']>r['q_before'] for r in local])),
            worsened_fraction=float(np.mean([r['q_after']<r['q_before'] for r in local])),
            mean_ce_delta=float(np.mean([r['conditional_ce_after']-r['conditional_ce_before'] for r in local])),
            mean_score_range_before=float(np.mean([r['score_range_before'] for r in local])),
            mean_score_range_after=float(np.mean([r['score_range_after'] for r in local])))
    return groups


def main():
    parser=argparse.ArgumentParser();parser.add_argument('report',type=Path);args=parser.parse_args()
    report_path=args.report.resolve();source=json.loads(report_path.read_text())
    assert source['split']=='512selected train images'
    for p,h in source['hashes'].items():assert sha256(Path(p))==h
    paths={Path(p).name:Path(p) for p in source['hashes']}
    data=dict(np.load(paths['polyak_final_detector_errors.npz'],allow_pickle=False))
    extra=dict(np.load(paths['polyak_final_consensus.npz'],allow_pickle=False))
    clusters=build_clusters(data,extra);folds=image_fold(data['image_id']);rows=[]
    for fit in source['crossfits']:
        fold=fit['fold']
        for name in ('geometry','prototype'):
            theta=np.asarray(fit['fits'][name]['coefficients'])
            for split in ('fit','heldout'):
                selected=[c for c in clusters if (folds[c['row']]==fold)==(split=='heldout')]
                row=dict(fold=fold,method=name,split=split,groups=decision_summary(selected,theta,name))
                rows.append(row);print(json.dumps(row),flush=True)
    now=datetime.now().astimezone();prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_selector_decisions_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Training-cache conditional diagnostic, not detector AP or test evaluation. Reuses saved '
        'image-fold coefficients without fitting. Eligible clusters only: nonzero IoU-threshold '
        'quality mass, overlapping winner, >1candidate; not all detection FPs. q is fraction of '
        '.50:.05:.95 thresholds passed for original-winner nearest GT. Support and heldout results '
        'shown separately. CE differences below are descriptive cluster averages; original fit '
        'objective was image/GT/cluster-balanced. Image-mean q delta separately reported. '
        'Oracle q is unattainable GT-assisted headroom, never prediction. Lower CE can coexist '
        'with worse argmax q within a restricted feature family. No universal impossibility claim.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split=source['split'],images=source['images'],gt=source['gt'],
        source_report=str(report_path),results=rows,caveat=caveat,
        hashes={str(p):sha256(p) for p in (report_path,Path(__file__))})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Conditional CE versus actual selected-box quality','', 'Date: '+payload['date'],
        'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],'Split: '+payload['split'],
        'Command: '+payload['command'],caveat,
        f'Underlying cache: {source["images"]} images / {source["gt"]} GT.','',
        '| Fold | Method | Split | Clusters | Images (%512) | Mean q before | Mean q after | Oracle q | Image-mean q delta | Improved / worsened | Mean CE delta |',
        '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        m=row['groups']['all']
        lines.append(f'| {row["fold"]} | {row["method"]} | {row["split"]} | {m["clusters"]} | {m["images"]} ({m["images"]/source["images"]:.2%}) | '
            f'{m["mean_q_before"]:.6f} | {m["mean_q_after"]:.6f} | {m["mean_q_oracle"]:.6f} | {m["image_mean_q_delta"]:+.6f} | '
            f'{m["improved_fraction"]:.2%} / {m["worsened_fraction"]:.2%} | {m["mean_ce_delta"]:+.6f} |')
    lines+=['','Per-group results are retained in JSON. car includes SUV. Images can appear in multiple groups.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines));print(prefix.with_suffix('.md'),flush=True)


if __name__=='__main__':main()

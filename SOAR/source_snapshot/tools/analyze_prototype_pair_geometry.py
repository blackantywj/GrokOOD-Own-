"""Orientation-versus-separation change of matched train-only prototype pairs."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from probe_loso_prototype_evidence import balanced_weights


def pair_geometry(cache):
    p,n,g,pi,ni=[cache[k] for k in ('positives','negatives','groups',
                                   'positive_image_ids','negative_image_ids')]
    wp,wn=balanced_weights(g,pi,ni)
    fg,bg=np.average(p.astype(float),axis=0,weights=wp),np.average(n.astype(float),axis=0,weights=wn)
    fg,bg=fg/np.linalg.norm(fg),bg/np.linalg.norm(bg)
    cosine=float(np.clip(fg@bg,-1,1))
    return dict(fg_bg_cos=cosine,fg_bg_angle_degrees=float(np.degrees(np.arccos(cosine))),
                fg_bg_difference_norm=float(np.linalg.norm(fg-bg)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('work_dir',type=Path)
    args=parser.parse_args()
    work=args.work_dir.resolve()
    audit=json.loads((work/'protocol_audit.json').read_text())
    assert audit['status']=='completed'
    report=json.loads((work/'prototype_drift_report.json').read_text())
    source=json.loads(Path(report['json']).read_text())
    phases=('initial','polyak_final')
    paths=[work/(phase+'_prototype_features.npz') for phase in phases]
    caches=[dict(np.load(p,allow_pickle=False)) for p in paths]
    for k in ('groups','positive_image_ids','negative_image_ids'):
        np.testing.assert_array_equal(caches[0][k],caches[1][k])
    results={phase:pair_geometry(cache) for phase,cache in zip(phases,caches)}
    delta=results['polyak_final']['fg_bg_angle_degrees']-results['initial']['fg_bg_angle_degrees']
    # Best joint rigid alignment of two unit vectors splits angular discrepancy
    # equally. Each chord has squared length 2-2*cos(delta/2).
    error=4*(1-np.cos(np.radians(delta)/2))
    now=datetime.now().astimezone()
    root=Path(__file__).resolve().parents[1]
    base=root/'dataset_stats'/('atr_umod_prototype_pair_geometry_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Training-only512-image descriptive geometry, identical boxes and weighting, '
        'not a test metric. Smaller mean-prototype angle does not imply worse foreground '
        'discrimination: distribution variance/ranking also matter. A rigid transform cannot '
        'exactly match both prototype means when their angle changes, but the detector is not '
        'required to reproduce empirical means. This does not establish the cause of AP changes.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),split='train only',
        dataset_root=source['dataset_root'],annotation=source['annotation'],
        images=source['images'],gt=source['gt'],backgrounds=source['backgrounds'],counts=source['counts'],
        source_report=report['json'],results=results,angle_change_degrees=float(delta),
        minimum_joint_orthogonal_fit_squared_error=float(error),caveat=caveat,
        hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[Path(__file__)]})
    base.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Foreground/background prototype pair geometry','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Split: train only','Command: '+payload['command'],
        f'Images: {source["images"]}; GT: {source["gt"]}; backgrounds: {source["backgrounds"]}.','',
        '| Phase | FG/BG cosine | Angle (degrees) | Difference norm |','|---|---:|---:|---:|']
    for phase,r in results.items():
        lines.append(f'| {phase} | {r["fg_bg_cos"]:.6f} | {r["fg_bg_angle_degrees"]:.6f} | {r["fg_bg_difference_norm"]:.6f} |')
    lines += ['',f'Angle change: {delta:.6f} degrees. Minimum joint orthogonal-fit squared error: {error:.9f}.',
        'Derivation for two unit vectors: 4 × (1 − cos((θ_final − θ_initial)/2)).','',caveat,'']
    base.with_suffix('.md').write_text('\n'.join(lines))
    print(base.with_suffix('.md'))


if __name__=='__main__':
    main()

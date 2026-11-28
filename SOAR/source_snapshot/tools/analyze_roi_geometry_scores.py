"""Exact additive attribution of GT-to-proposal cosine-logit changes.

For A = scale * numerator, B = inverse feature norm, the symmetric identity
delta(A*B) = delta(A)*mean(B) + delta(B)*mean(A) is exact. Component numerators
split the first term; recorded AMP-versus-FP64 arithmetic fills the remainder.
This is a mathematical attribution, NOT a causal training intervention.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from roi_geometry_observation import KINDS
from diagnose_prototype_predictions import sha256


def pair_attribution(cache,query_indices):
    p,c,y=[np.asarray(cache[k],dtype=np.float64) for k in ('private_raw','common_raw','factual')]
    u,b,a=[np.asarray(cache[k],dtype=np.float64) for k in ('task_basis','private_basis','private_readout')]
    common=(c@u)@u.T
    residual=p-(p@u)@u.T
    correction=(np.abs(residual@b)@a.T)@u.T
    feature_rounding=y-common-residual-correction
    t=np.asarray(cache['texts'][0],dtype=np.float64)
    t=t/max(np.linalg.norm(t),1e-12)
    scale=float(cache['logit_scale'])
    norm=np.linalg.norm(y,axis=1)
    if (norm<=1e-12).any():
        raise ValueError('Degenerate fused feature')
    numerators={name:scale*(values@t) for name,values in
        (('common_numerator',common),('private_numerator',residual),
         ('readout_numerator',correction),('feature_rounding_numerator',feature_rounding))}
    total=sum(numerators.values())
    inverse=1/norm
    ideal=total*inverse
    actual=np.asarray(cache['logits'][:,0],dtype=np.float64)
    arithmetic=actual-ideal
    index={(int(cache['image_id'][i]),int(cache['gt_index'][i])):i
           for i in np.where(cache['kind']==0)[0]}
    query=np.asarray(query_indices,dtype=int)
    gt=np.array([index[(int(cache['image_id'][i]),int(cache['gt_index'][i]))]
                 for i in query],dtype=int)
    mean_inverse=(inverse[query]+inverse[gt])*.5
    terms={k:(v[query]-v[gt])*mean_inverse for k,v in numerators.items()}
    terms['normalization']=(inverse[query]-inverse[gt])*(total[query]+total[gt])*.5
    terms['arithmetic_rounding']=arithmetic[query]-arithmetic[gt]
    delta=actual[query]-actual[gt]
    error=sum(terms.values())-delta
    np.testing.assert_allclose(sum(terms.values()),delta,atol=1e-9,rtol=1e-9)
    return dict(query=query,gt=gt,terms=terms,actual_delta=delta,
        closure_error=error,proposal_norm_ratio=norm[query]/norm[gt],
        max_feature_rounding_relative=float((np.linalg.norm(feature_rounding,axis=1)/norm).max()),
        max_arithmetic_logit_error=float(np.abs(arithmetic).max()))


def summarize(cache):
    rows=[]
    # Actual original GT matching identity; exclude background records.
    selected=np.where(np.isin(cache['kind'],[1,2,4]))[0]
    attribution=pair_attribution(cache,selected)
    for group in np.unique(cache['group'][selected]):
        for kind in (1,2,4):
            for lower,upper in ((0.,.5),(.5,.75),(.75,1.000001)):
                keep=(cache['group'][selected]==group)&(cache['kind'][selected]==kind)
                keep &= (cache['iou'][selected]>=lower)&(cache['iou'][selected]<upper)
                if not keep.any():
                    continue
                ix=selected[keep]
                rows.append(dict(group=int(group),kind=KINDS[kind],iou_bin=f'{lower:.2f}–{min(upper,1):.2f}',
                    pairs=int(keep.sum()),images=len(np.unique(cache['image_id'][ix])),
                    mean_iou=float(cache['iou'][ix].mean()),
                    mean_actual_delta=float(attribution['actual_delta'][keep].mean()),
                    mean_norm_ratio=float(attribution['proposal_norm_ratio'][keep].mean()),
                    mean_terms={k:float(v[keep].mean()) for k,v in attribution['terms'].items()},
                    max_closure_error=float(np.abs(attribution['closure_error'][keep]).max())))
    return dict(rows=rows,max_feature_rounding_relative=attribution['max_feature_rounding_relative'],
        max_arithmetic_logit_error=attribution['max_arithmetic_logit_error'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('work_dir',type=Path)
    args=parser.parse_args()
    work=args.work_dir.resolve()
    audit_path=work/'protocol_audit.json'
    assert json.loads(audit_path.read_text())['status']=='completed'
    report_path=Path(json.loads((work/'roi_geometry_report.json').read_text())['json'])
    source=json.loads(report_path.read_text())
    assert source['split']=='train only'
    paths=[work/(phase+'_roi_geometry.npz') for phase in ('initial','polyak_final')]
    result={}
    for phase,path in zip(('initial','polyak_final'),paths):
        assert source['hashes'][str(path)]==sha256(path)
        result[phase]=summarize(dict(np.load(path,allow_pickle=False)))
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_roi_score_attribution_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('TRAIN only, diagnostic paired GT/proposal score attribution. Standard IoU bins '
        'are for reporting, not selected thresholds or changed inference. Every numerator and '
        'inverse-norm term uses both endpoints symmetrically; their sum plus recorded arithmetic '
        'rounding exactly equals observed logit change. The normalized classifier couples all '
        'components. Large cancelling terms are possible and do not establish a causal module '
        'failure or independently removable loss. Common/private are computational subspaces, '
        'not guaranteed semantic invariance/individuality. No weights, axis or readout fitted.')
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        counts=source['counts'],work_dir=str(work),results=result,caveat=caveat,
        hashes={str(p):sha256(p) for p in paths+[Path(__file__),report_path,audit_path]})
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# GT-to-proposal score numerator/denominator attribution','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Split: train only; car includes SUV.','Command: '+payload['command'],
        f'Images: {source["images"]}; GT: {source["gt"]}.',caveat,'',
        '| Phase | Group | Kind | IoU bin | Pairs (% all GT) | Images | Actual delta | Common | Private | Readout | Normalization | Rounding total |',
        '|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    names={0:'car',1:'van',2:'truck',3:'bus'}
    for phase,data in result.items():
        for r in data['rows']:
            t=r['mean_terms']
            lines.append(f'| {phase} | {names[r["group"]]} | {r["kind"]} | {r["iou_bin"]} | {r["pairs"]} ({r["pairs"]/source["gt"]:.2%}) | {r["images"]} | '
                f'{r["mean_actual_delta"]:+.5f} | {t["common_numerator"]:+.5f} | {t["private_numerator"]:+.5f} | {t["readout_numerator"]:+.5f} | '
                f'{t["normalization"]:+.5f} | {t["feature_rounding_numerator"]+t["arithmetic_rounding"]:+.5f} |')
    lines += ['','Counts for proposal types overlap. Subsets condition on existing assigned '
        'proposals. Attribution is not an oracle-AP forecast. Compare with foreground/background '
        'AUC and actual detection-stage coverage before proposing a new architecture.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(prefix.with_suffix('.md'))


if __name__=='__main__':
    main()

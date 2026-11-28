"""Same-final-weight, same-GT residual complementarity under old/current BG.

No new detector fitting or hyperparameter search: diagnostic fits repeat
the already-declared readout families on each of two observed distributions.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import numpy as np
from probe_detector_residual_evidence import analyze
from diagnose_prototype_predictions import sha256


def view(cache,negative_kind):
    pos=cache['kind']==0
    neg=cache['kind']==negative_kind
    if not pos.any() or not neg.any() or negative_kind not in (3,5):
        raise ValueError('Require GT and current or fixed-initial backgrounds')
    return dict(positives=cache['factual'][pos],negatives=cache['factual'][neg],
        positive_logits=cache['logits'][pos],negative_logits=cache['logits'][neg],
        groups=cache['group'][pos],positive_image_ids=cache['image_id'][pos],
        negative_image_ids=cache['image_id'][neg])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('work_dir',type=Path)
    args=parser.parse_args()
    work=args.work_dir.resolve()
    assert json.loads((work/'protocol_audit.json').read_text())['status']=='completed'
    source_path=Path(json.loads((work/'roi_geometry_report.json').read_text())['json'])
    source=json.loads(source_path.read_text())
    path=work/'polyak_final_roi_geometry.npz'
    assert source['split']=='train only' and source['hashes'][str(path)]==sha256(path)
    cache=dict(np.load(path,allow_pickle=False))
    views={name:view(cache,kind) for name,kind in (('fixed_initial_background',5),('current_background',3))}
    for k in ('positives','positive_logits','groups','positive_image_ids'):
        np.testing.assert_array_equal(views['fixed_initial_background'][k],views['current_background'][k])
    results={}
    for name,data in views.items():
        print('NEGATIVE_SOURCE '+name,flush=True)
        results[name]=analyze(data)
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_current_background_residual_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat=('Same final Polyak features/GT observations and image-disjoint held-group probe fits; '
        'each query-group-containing image excluded from all support fitting. Only background '
        'source differs: initial versus current RPN top16 objectness withIoUzero. No test data, '
        'detector changes, prototype installation or coefficient scans. Fit families were fixed '
        'by the preceding residual evidence experiment. The detector trained on all seen groups; '
        'this tests probe transfer, not detector OOD. GT crops and512sampled images are limited. '
        'Query-image bootstrap intervals condition on support fits and omit training uncertainty. '
        'AUC is not AP. The two visual prototype coordinates differ from the actual4D task span.')
    result=dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only',images=source['images'],gt=source['gt'],
        counts=source['counts'],results=results,caveat=caveat,
        hashes={str(p):sha256(p) for p in (Path(__file__),path,source_path,
            Path(__file__).with_name('probe_detector_residual_evidence.py'),
            Path(__file__).with_name('probe_residual_second_moment.py'))})
    prefix.with_suffix('.json').write_text(json.dumps(result,indent=2))
    lines=['# Private residual evidence with actual current hard backgrounds','',
        'Date: '+result['date'],'Dataset: '+result['dataset_root'],'Annotation: '+result['annotation'],
        'Split: train only; car includes SUV.','Command: '+result['command'],
        f'Images: {source["images"]}; GT: {source["gt"]}.',caveat,'',
        '| Background source | Held group | Support images/GT | Query images/GT (% total GT) | Actual vehicle AUC | Refit logits AUC | Logits + moment AUC | Delta vs refit [95% CI] |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    names={0:'car',1:'van',2:'truck',3:'bus'}
    for name,rows in results.items():
        for r in rows:
            m=r['methods'];s=r['paired'].get('logits_moment_vs_logits')
            lead=f'| {name} | {names[r["group"]]} | {r["support_images"]}/{r["support_gt"]} | {r["query_images"]}/{r["query_gt"]} ({r["query_gt"]/source["gt"]:.2%}) |'
            if s:
                lines.append(lead+f' {m["actual_vehicle_logit"]["within_image_auc"]:.6f} | {s["old_mean"]:.6f} | {s["new_mean"]:.6f} | {s["delta_mean"]:+.6f} [{s["ci95"][0]:+.6f}, {s["ci95"][1]:+.6f}] |')
            else:
                lines.append(lead+' — | — | — | Fit failed; see JSON |')
    lines+=['','Table reports within-image AUC; pooled, visual-coordinate comparisons, and '
        'comparison to unchanged actual vehicle logits are in JSON. A useful statistic must '
        'add to actual detector evidence on current backgrounds, not just separate easy old '
        'negatives. No AP gain is established here.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(prefix.with_suffix('.md'))


if __name__=='__main__':
    main()

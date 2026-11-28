"""Compare exact surviving boxes under an already-exported same-weight ablation."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import pickle
import sys
import numpy as np
from scipy.stats import spearmanr
from diagnose_prototype_predictions import sha256


def pair_survivors(factual, disabled):
    """Reject ambiguous duplicate geometry instead of silently matching it."""
    def keyed(arr):
        arr = np.asarray(arr)
        if arr.ndim != 2 or arr.shape[1] != 5 or not np.isfinite(arr).all():
            raise ValueError('Finite Nx5 boxes/scores required')
        keys = [tuple(row[:4].tolist()) for row in arr]
        if len(set(keys)) != len(keys):
            raise ValueError('Duplicate same-category box geometry')
        return dict(zip(keys, arr[:,4].tolist()))
    a,b = keyed(factual),keyed(disabled)
    shared = sorted(a.keys() & b.keys())
    return np.array([[a[k],b[k]] for k in shared],dtype=float).reshape(-1,2),len(a)-len(shared),len(b)-len(shared)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('work_dir')
    parser.add_argument('--counterfactual-manifest', default='validation_no_private_readout_export.json',
                        help='Export filename relative to work_dir; defaults to the private-readout ablation')
    args = parser.parse_args()
    root = Path(args.work_dir).resolve()
    manifests = [json.loads((root/f).read_text()) for f in
                 ('validation_export.json',args.counterfactual_manifest)]
    assert manifests[0]['image_ids'] == manifests[1]['image_ids']
    assert manifests[0]['annotation'] == manifests[1]['annotation']
    assert manifests[1]['counterfactual'].startswith('same trained weights')
    predictions = []
    for m in manifests:
        assert m['original_evaluator_called'] and sha256(m['predictions']) == m['sha256']
        with Path(m['predictions']).open('rb') as f:
            predictions.append(pickle.load(f))
    assert len(predictions[0]) == len(predictions[1]) == manifests[0]['images']
    pairs, only_factual, only_disabled = [],0,0
    for a,b in zip(*predictions):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            scores,fa,dis = pair_survivors(x,y)
            pairs.append(scores)
            only_factual += fa
            only_disabled += dis
    paired = np.concatenate(pairs)
    delta = paired[:,0]-paired[:,1]
    metrics = dict(shared_detections=len(paired),factual_only_detections=only_factual,
        disabled_only_detections=only_disabled,factual_total=len(paired)+only_factual,
        disabled_total=len(paired)+only_disabled,
        shared_global_score_spearman=float(spearmanr(paired[:,0],paired[:,1]).statistic),
        shared_mean_signed_score_change=float(delta.mean()),
        shared_mean_abs_score_change=float(np.abs(delta).mean()),
        shared_fraction_score_increased=float((delta>0).mean()))
    now = datetime.now().astimezone()
    base = Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_readout_ranking_'+now.strftime('%Y%m%d_%H%M%S'))
    caveat = ('Exact box matching only among post-NMS survivors. New/lost boxes combine score-threshold, '
        'NMS and cap effects and are not automatically false positives. Global Spearman excludes '
        'nonshared boxes, does not establish calibration accuracy, and is not a causal decomposition of AP.')
    payload = dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=str(Path(manifests[0]['annotation']).parent),
        annotation=manifests[0]['annotation'],split='original freight-known test, unified vehicle',
        work_dir=str(root),images=manifests[0]['images'],metrics=metrics,caveat=caveat,
        counterfactual=manifests[1]['counterfactual'],counterfactual_manifest=args.counterfactual_manifest,
        prediction_hashes=[m['sha256'] for m in manifests],source_sha256=sha256(__file__))
    with base.with_suffix('.json').open('x') as f:
        json.dump(payload,f,indent=2)
    lines = ['# Same-weight component-ablation ranking diagnosis','', 'Date: '+payload['date'],
        'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
        'Split: '+payload['split'],'Command: '+payload['command'],
        'Counterfactual: '+payload['counterfactual'],f'Images: {payload["images"]}.','',
        '| Statistic | Value |','|---|---:|']
    lines += [f'| {k} | {v} |' for k,v in metrics.items()]
    lines += ['', 'Conclusion: read with the original AP and same-weight recall changes to distinguish '
              'score/threshold movement from improved ranking.',caveat,'']
    with base.with_suffix('.md').open('x') as f:
        f.write('\n'.join(lines))
    print(json.dumps(dict(report=str(base.with_suffix('.md')),metrics=metrics),indent=2))


if __name__ == '__main__':
    main()

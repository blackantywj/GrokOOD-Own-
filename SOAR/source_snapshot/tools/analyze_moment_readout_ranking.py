"""Moment37 structural-provenance check and paired post-NMS score diagnosis."""
from datetime import datetime
import json
from pathlib import Path
import pickle
import sys
import numpy as np
from scipy.stats import spearmanr
from diagnose_readout_ranking import pair_survivors
from diagnose_prototype_predictions import sha256


def main():
    root=Path(sys.argv[1]).resolve()
    proof=json.loads((root/'moment_counterfactual.json').read_text())
    assert proof['parameters_never_mutated'] and proof['factual_pre_nms_and_nms_exact']
    manifests=[json.loads((root/f).read_text()) for f in ('validation_export.json','validation_no_moment_export.json')]
    assert manifests[0]['annotation']==manifests[1]['annotation']
    assert manifests[0]['image_ids']==manifests[1]['image_ids']
    predictions=[]
    for m in manifests:
        assert m['original_evaluator_called'] and sha256(m['predictions'])==m['sha256']
        with Path(m['predictions']).open('rb') as f:
            predictions.append(pickle.load(f))
    assert len(predictions[0])==len(predictions[1])==manifests[0]['images']
    pairs=[]; added=removed=0
    for a,b in zip(*predictions):
        assert len(a)==len(b)
        for x,y in zip(a,b):
            scores,fa,dis=pair_survivors(x,y)
            pairs.append(scores);added+=fa;removed+=dis
    paired=np.concatenate(pairs)
    delta=paired[:,0]-paired[:,1]
    stats=dict(shared=len(paired),factual_only=added,disabled_only=removed,
        factual_total=len(paired)+added,disabled_total=len(paired)+removed,
        shared_score_spearman=float(spearmanr(paired[:,0],paired[:,1]).statistic),
        shared_mean_signed_delta=float(delta.mean()),shared_mean_absolute_delta=float(abs(delta).mean()),
        shared_fraction_decreased=float((delta<0).mean()))
    dataset=json.loads(Path(manifests[0]['annotation']).read_text())
    now=datetime.now().astimezone()
    prefix=Path(__file__).resolve().parents[1]/'dataset_stats'/('atr_umod_moment_ranking_'+now.strftime('%Y%m%d_%H%M%S'))
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),annotation=manifests[0]['annotation'],
        dataset_root=str(Path(manifests[0]['annotation']).parent),split='original freight-known test, vehicle only',
        images=len(dataset['images']),gt=len(dataset['annotations']),statistics=stats,
        prediction_hashes=[m['sha256'] for m in manifests],
        caveat='Shared post-NMS boxes only. Removal combines threshold/NMS/cap, not necessarily false positives. '
            'Score correlation is not AP. Same-weight readout effect is not its training effect.',
        source_hashes={str(p.resolve()):sha256(p) for p in [Path(__file__),root/'moment_counterfactual.json',Path(__file__).with_name('diagnose_readout_ranking.py')]})
    with prefix.with_suffix('.json').open('x') as f:
        json.dump(payload,f,indent=2)
    lines=['# Moment readout ranking diagnosis','',f'Date: {payload["date"]}',
        f'Dataset: {payload["dataset_root"]}',f'Annotation: {payload["annotation"]}',
        f'Split: {payload["split"]}',f'Command: {payload["command"]}',
        f'Images: {payload["images"]}; GT: {payload["gt"]}.','',
        '| Statistic | Value |','|---|---:|']+[f'| {k} | {v} |' for k,v in stats.items()]
    lines+=['',payload['caveat'],'',
        'Read with the exact AP/GT matching reports. A large score decrease with negligible AP gain '
        'indicates score suppression rather than demonstrated foreground/background ranking improvement.','']
    with prefix.with_suffix('.md').open('x') as f:
        f.write('\n'.join(lines))
    print(json.dumps(dict(report=str(prefix.with_suffix('.md')),statistics=stats),indent=2))


if __name__=='__main__':
    main()

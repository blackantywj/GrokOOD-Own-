"""Build full-rank PSD factors from audited INITIAL train observations only."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import numpy as np
from probe_actual_private_transfer import actual_residual
from probe_loso_prototype_evidence import balanced_weights, sha256
from probe_residual_second_moment import directional_moment


def psd_root(moment):
    values, vectors = np.linalg.eigh((moment+moment.T)*.5)
    if values.min() < -1e-10:
        raise ValueError('Moment must be positive semidefinite')
    return (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T


def build(cache):
    pos, neg = cache['kind'] == 0, cache['kind'] == 3
    assert np.array_equal(np.unique(cache['group'][pos]), np.arange(4))
    assert np.all(cache['group'][neg] == -1) and np.all(cache['iou'][neg] == 0)
    residual = actual_residual(cache)
    wp, wn = balanced_weights(cache['group'][pos], cache['image_id'][pos], cache['image_id'][neg])
    moments = np.stack([directional_moment(residual[mask], w) for mask, w in ((pos, wp), (neg, wn))])
    factors = np.stack([psd_root(m) for m in moments]).astype(np.float32)
    np.testing.assert_allclose(factors@factors.transpose(0, 2, 1), moments, atol=1e-7, rtol=1e-5)
    np.testing.assert_allclose(np.trace(moments, axis1=1, axis2=2), 1., atol=1e-7)
    return factors, dict(gt=int(pos.sum()), backgrounds=int(neg.sum()),
        images=len(np.unique(cache['image_id'])),
        group_gt={str(g):int((pos & (cache['group']==g)).sum()) for g in range(4)},
        group_image_counts={str(g):len(np.unique(cache['image_id'][pos & (cache['group']==g)])) for g in range(4)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('work_dir', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    work = args.work_dir.resolve()
    audit = json.loads((work/'protocol_audit.json').read_text())
    assert audit['status'] == 'completed'
    report_path = Path(json.loads((work/'roi_geometry_report.json').read_text())['json'])
    report = json.loads(report_path.read_text())
    cache_path = work/'initial_roi_geometry.npz'
    assert report['split'] == 'train only' and sha256(cache_path) == report['hashes'][str(cache_path)]
    factors, counts = build(dict(np.load(cache_path, allow_pickle=False)))
    output = args.output.resolve()
    assert not output.exists() and not output.with_suffix('.json').exists()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, factors=factors, stage='initial', split='train only', group_map=[0,0,1,2,3])
    metadata = dict(date=datetime.now().astimezone().isoformat(),
        source=str(cache_path), source_sha256=sha256(cache_path), sha256=sha256(output),
        stage='initial', split='train only', annotation=report['annotation'], dataset_root=report['dataset_root'],
        counts=counts, balancing='FG equal groups then images then GT; BG equal images then proposals',
        interpretation='Uncentered unit-direction second moments; full PSD factors, no rank selection; not a covariance inverse',
        code_hashes={str(p.resolve()):sha256(p) for p in [Path(__file__),Path(__file__).with_name('probe_residual_second_moment.py'),Path(__file__).with_name('probe_loso_prototype_evidence.py')]})
    output.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()

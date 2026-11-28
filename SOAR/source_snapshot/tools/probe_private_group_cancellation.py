"""Cached training-group geometry, not a prediction or AP experiment."""
from datetime import datetime
import json
from pathlib import Path
import sys
import torch


def origin_certificate(coordinates):
    h = coordinates.double()
    if h.ndim != 2 or h.shape[0] != h.shape[1]+1 or not torch.isfinite(h).all():
        raise ValueError('Finite simplex coordinates required')
    matrix = torch.cat((h.T, torch.ones(1,len(h),dtype=h.dtype,device=h.device)),0)
    target = torch.zeros(len(h),dtype=h.dtype,device=h.device)
    target[-1] = 1
    weights = torch.linalg.solve(matrix,target)
    residual = float((matrix@weights-target).norm())
    return dict(weights=weights.tolist(), residual=residual,
        condition=float(torch.linalg.cond(matrix)),
        strict_positive_certificate=bool((weights>0).all() and residual<1e-10),
        magnitude_evidence=h.abs().sum(1).tolist(),
        squared_evidence=h.square().sum(1).tolist())


def main():
    from run_fixed_prototype_experiment import sha256
    root = Path(__file__).resolve().parents[1]
    path = root/'work_dirs/_frozen_visual_axes/atr_umod_freight_train_private_group_readout_basis_20260927.json'
    bank = json.loads(path.read_text())
    source = json.loads(Path(bank['source_report']).read_text())
    means = torch.tensor(bank['group_means'],dtype=torch.double)
    basis = torch.tensor(bank['basis'],dtype=torch.double)
    coordinates = means@basis
    result = origin_certificate(coordinates)
    now = datetime.now().astimezone()
    output = root/'dataset_stats'/('atr_umod_private_readout_geometry_'+now.strftime('%Y%m%d_%H%M%S'))
    scope = ('This concerns a fixed linear pre-normalization task-coordinate increment on frozen '
        'GT group centroids. It does not imply impossibility of improving final normalized logits '
        'or AP: the common branch, per-instance dispersion and normalization can also change. '
        'No background features are tested here; positive magnitude is not proof of detection usefulness.')
    payload = dict(date=now.isoformat(),command=' '.join(sys.argv),dataset_root=source['dataset_root'],
        annotation=source['annotation'],split='train only; cached frozen-initialization group means',
        images=bank['train_images'],gt=bank['train_gt'],counts=source['counts'],
        bank=str(path),bank_sha256=sha256(path),source_report=bank['source_report'],
        coordinates=coordinates.tolist(),result=result,scope=scope)
    lines=['# Private group readout cancellation certificate','',
        'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],
        'Annotation: '+payload['annotation'],'Split: '+payload['split'],
        'Command: '+payload['command'],f'Images: {payload["images"]}; GT: {payload["gt"]}.','',
        '| Group | GT | Images | GT fraction | Origin weight | Absolute-coordinate sum |',
        '|---|---:|---:|---:|---:|---:|']
    for i,name in enumerate(('car','van','truck','bus')):
        c=source['counts'][name]
        lines.append(f'| {name} | {c["gt"]} | {c["images"]} | {c["gt_fraction"]:.2%} | '
            f'{result["weights"][i]:.8f} | {result["magnitude_evidence"][i]:.8f} |')
    lines += ['',f'Certificate residual: {result["residual"]:.3e}. Condition number: {result["condition"]:.3f}.',
        'All origin weights strictly positive: '+str(result['strict_positive_certificate'])+'.','',
        'Let h_g be the private coordinates, with positive w_g and Σw_g h_g=0. For any fixed linear readout a, '
        'Σw_g(aᵀh_g)=0. Thus aᵀh_g cannot be strictly positive for every group. '
        'In contrast, Σᵢ|h_g,i| is positive for all four measured centroids.','',
        'This motivates a same-capacity sign-symmetric private READOUT hypothesis, not an IntraOrth absolute-value change.',
        scope,'Image counts overlap; GT fractions use all valid extracted training GT.','']
    with output.with_suffix('.json').open('x') as f:
        json.dump(payload,f,indent=2)
    with output.with_suffix('.md').open('x') as f:
        f.write('\n'.join(lines))
    print(json.dumps(dict(report=str(output.with_suffix('.md')),result=result),indent=2))


if __name__=='__main__':
    main()

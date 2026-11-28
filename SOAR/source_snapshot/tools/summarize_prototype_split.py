"""Read the two fixed runs without changing model or evaluator state."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926'
RUNS = {
    'reference': 'sliprs_l_vehicle_freight_protosplit_control_polyak_e1_20260926',
    'prototype_split': 'sliprs_l_vehicle_freight_protosplit_polyak_e1_20260926',
}
KEYS = ('loss_cls', 'loss_bbox', 'loss_dosl_con', 'loss_dosl_intraorth',
        'intraorth_support_pair_count', 'intraorth_label_hit_rate', 'intraorth_support_margin_scale',
        'proto_split_common_energy', 'proto_split_residual_energy',
        'proto_aux_grad_retained', 'proto_aux_grad_nonzero')


def read_run(folder):
    logs = sorted(folder.glob('*.log.json'), key=lambda p: p.stat().st_mtime_ns)
    if not logs:
        return dict(status='pending')
    rows = []
    for line in logs[-1].read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # A live writer can leave a partial final line.
    training = [r for r in rows if r.get('mode') == 'train']
    validation = [r for r in rows if 'bbox_mAP' in r]
    result = dict(log=str(logs[-1]),
                  status='evaluated' if validation else 'running_or_incomplete',
                  last_logged_iteration=training[-1]['iter'] if training else 0)
    # Interval means are not exact per-batch statistics.
    result['logged_window_means'] = {
        k: sum(r[k] for r in training if k in r) / sum(k in r for r in training)
        for k in KEYS if any(k in r for r in training)}
    if validation:
        metrics = validation[-1]
        result.update(metrics=metrics, mAP_reported=float(metrics['bbox_mAP']),
                      mAP_summary=float(metrics['bbox_mAP_copypaste'].split()[0]),
                      AP50=metrics['bbox_mAP_50'], AP75=metrics['bbox_mAP_75'])
    return result


def main():
    data = {key: read_run(ROOT / 'work_dirs' / value) for key, value in RUNS.items()}
    audit = json.loads((AUDIT / 'protocol_audit.json').read_text())
    hashes = {}
    for name, expected in audit['hashes'].items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest() == expected
    data['protocol_sources_unchanged'] = all(hashes.values())
    data['source_hash_checks'] = hashes
    a, b = data['reference'], data['prototype_split']
    complete = all('metrics' in run for run in (a, b))
    data['comparison_complete'] = complete
    data['verified_improvement'] = False
    if complete:
        data['delta'] = {k: b[k] - a[k] for k in ('mAP_reported', 'mAP_summary', 'AP50', 'AP75')}
        data['verified_improvement'] = bool(data['protocol_sources_unchanged'] and
            b['mAP_reported'] > max(0.435, a['mAP_reported']) and
            b['mAP_summary'] > max(0.435, a['mAP_summary']))
    (AUDIT / 'comparison.json').write_text(json.dumps(data, indent=2))
    selected = ('status', 'last_logged_iteration', 'mAP_reported', 'mAP_summary', 'AP50', 'AP75')
    print(json.dumps({key: {k:v for k,v in data[key].items() if k in selected}
                      for key in RUNS}, indent=2))
    print('comparison_complete:', complete, 'verified_improvement:', data['verified_improvement'])


if __name__ == '__main__':
    main()

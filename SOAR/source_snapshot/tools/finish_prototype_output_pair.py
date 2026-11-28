"""Finish the fixed coordinate control after the verified-live isolated arm.

No retry, tuning, checkpoint, or change to a running experiment. A failed
isolated arm prevents the control launch. Compare the complete pair once.
"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from mmcv import Config

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'slip-rs_convnext-l_vehicle_freight_protooutput_'
SUFFIX = '_polyak_e1_20260926.py'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-pid', type=int, required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    paths = {k: ROOT/'sliprs_configs'/(PREFIX+k+SUFFIX) for k in ('control', 'common')}
    configs = {k: Config.fromfile(str(p)) for k, p in paths.items()}
    work = {k: Path(c.work_dir) for k, c in configs.items()}
    # Pin the live PID identity, not a lock-file assertion of liveness.
    proc = Path('/proc')/str(args.wait_pid)/'stat'
    if not proc.exists():
        raise RuntimeError('Expected live isolated-arm process is missing')
    identity = proc.read_text().split(') ', 1)[1].split()[19]
    print('Waiting for live isolated-arm PID', args.wait_pid, flush=True)
    while proc.exists():
        try:
            fields = proc.read_text().split(') ', 1)[1].split()
        except FileNotFoundError:
            break
        if fields[19] != identity or fields[0] == 'Z':
            break
        time.sleep(5)
    first = json.loads((work['common']/'protocol_audit.json').read_text())
    assert first['status'] == 'completed', first
    assert (work['common']/'completed.txt').exists()
    a, b = [configs[k]._cfg_dict.to_dict() for k in ('control', 'common')]
    a.pop('work_dir'); b.pop('work_dir')
    assert a['model']['roi_head']['bbox_head'].pop('output_common_intraorth') is False
    assert b['model']['roi_head']['bbox_head'].pop('output_common_intraorth') is True
    assert a == b, 'Paired configs differ beyond isolation and work directory'
    print('Isolated arm completed; launching its same-coordinate control.', flush=True)
    subprocess.run([sys.executable, '-u', 'tools/run_prototype_output.py',
                    str(paths['control'])], check=True)
    outcomes = {k: json.loads((p/'completed.txt').read_text()) for k,p in work.items()}
    audits = {k: json.loads((p/'protocol_audit.json').read_text()) for k,p in work.items()}
    assert all(v['status'] == 'completed' for v in audits.values())
    shared = set(audits['control']['hashes']) & set(audits['common']['hashes'])
    assert all(audits['control']['hashes'][p] == audits['common']['hashes'][p] for p in shared)
    smoke = {k: json.loads((p/'smoke/smoke_results.json').read_text()) for k,p in work.items()}
    fields = ('loss_rpn_cls','loss_rpn_bbox','loss_cls','loss_bbox',
              'loss_dosl_con','loss_dosl_intraorth','intraorth_support_margin_scale','intraorth_support_pair_count')
    initial_diff = {k: smoke['common']['records'][0][k]-smoke['control']['records'][0][k] for k in fields}
    assert all(v == 0 for v in initial_diff.values()), initial_diff
    result = dict(timestamp=datetime.now().astimezone().isoformat(),
        outcomes=outcomes, matched_config_check=True,
        shared_file_hash_checks=len(shared), initial_scalar_differences=initial_diff,
        delta_ap1500=outcomes['common']['bbox_mAP']-outcomes['control']['bbox_mAP'],
        minimum_target_ap=.448,
        numeric_target_reached=outcomes['common']['bbox_mAP'] >= .448 and
            float(outcomes['common']['bbox_mAP_copypaste'].split()[0]) >= .448,
        caveat='One fixed-seed pair; a numerical gain alone does not establish statistical significance.')
    report = ROOT/'docs/prototype_output_pair_20260926.json'
    with report.open('x') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result, indent=2), flush=True)
    for tool in ('diagnose_prototype_predictions.py', 'diagnose_ranked_error_types.py'):
        subprocess.run([sys.executable, 'tools/'+tool,
            '--control-manifest', str(work['control']/'validation_export.json'),
            '--method-manifest', str(work['common']/'validation_export.json'),
            '--method-label', 'output_common_isolated'], check=True)


if __name__ == '__main__':
    main()

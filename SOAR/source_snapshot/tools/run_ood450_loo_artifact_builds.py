"""Main-agent-only serial artifact construction with immutable source audit."""
import argparse
import ast
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from mmcv import Config
from diagnose_prototype_predictions import sha256


def config_ancestors(path):
    path = Path(path).resolve()
    result = {path}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == '_base_' for target in node.targets):
            values = ast.literal_eval(node.value)
            for name in [values] if isinstance(values, str) else values:
                result.update(config_ancestors(path.parent/name))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    plan = json.loads(args.plan.read_text())
    output = Path(plan['work_dir'])/'artifacts_audited'
    output.mkdir(parents=True, exist_ok=False)
    tasks = [t for t in plan['runs'] if t['arm'] == 'D']
    assert [t['fold'] for t in tasks] == ['van', 'truck', 'bus']
    paths = list((root/'mmdet').rglob('*.py'))
    paths += list((root/'sliprs_configs').glob('*.py'))
    paths += list((root/'CLIP').rglob('*.py')) + list((root/'CLIP').rglob('*.gz'))
    paths += [root/'tools'/name for name in ('fit_ood450_loo_artifacts.py',
        'run_ood450_loo_artifact_builds.py', 'build_hard_negative_visual_axis.py',
        'probe_training_subspace.py')]
    paths += [args.plan.resolve(), Path(plan['data_manifest'])]
    for task in tasks:
        cfg = Config.fromfile(task['config'])
        paths += list(config_ancestors(task['config']))
        paths += [Path(cfg.data.train.ann_file), Path(cfg.load_from),
                  Path(cfg.model.text_encoder.checkpoint)]
    hashes = {str(p): sha256(p) for p in set(paths)}
    audit = dict(status='building', pid=os.getpid(), hashes=hashes, runs=[],
                 started_at=datetime.now().astimezone().isoformat(),
                 earlier_unmanaged_artifacts_accepted=False)
    audit_path = output/'artifact_build_audit.json'

    def save():
        audit_path.write_text(json.dumps(audit, indent=2))

    env = dict(os.environ, PYTHONPATH=f'{root}:{root}/tools:{root}/tests',
        OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        CUBLAS_WORKSPACE_CONFIG=':4096:8', CUDA_VISIBLE_DEVICES='0')
    save()
    try:
        for task in tasks:
            assert all(sha256(p) == h for p, h in hashes.items())
            cfg = Config.fromfile(task['config'])
            folder = output/task['fold']
            assert str(folder/'visual_axis.pth') == cfg.model.roi_head.bbox_head.dosl_visual_axis_path
            assert str(folder/'private_group_basis.json') == cfg.model.roi_head.bbox_head.private_group_basis_path
            command = [sys.executable, '-u', 'tools/fit_ood450_loo_artifacts.py',
                '--config', task['config'], '--fold', task['fold'],
                '--output-dir', str(folder), '--checkpoint', cfg.load_from, '--device', 'cuda:0']
            record = dict(fold=task['fold'], status='building', command=command)
            audit['runs'].append(record)
            with (output/(task['fold']+'_build.log')).open('x') as log:
                child = subprocess.Popen(command, env=env, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True)
                audit.update(child_pid=child.pid)
                record['pid'] = child.pid
                save()
                try:
                    code = child.wait()
                except BaseException:
                    if child.poll() is None:
                        os.killpg(child.pid, signal.SIGTERM)
                        try:
                            child.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            os.killpg(child.pid, signal.SIGKILL)
                            child.wait()
                    raise
                if code:
                    raise subprocess.CalledProcessError(code, command)
            assert all(sha256(p) == h for p, h in hashes.items())
            bank = json.loads((folder/'private_group_basis.json').read_text())
            metadata = bank['metadata']
            assert metadata['annotation_path'] == cfg.data.train.ann_file
            assert metadata['annotation_sha256'] == sha256(cfg.data.train.ann_file)
            assert metadata['provenance_hashes_computed_before_model_build']
            assert metadata['provenance_hashes_unchanged_at_write']
            assert not metadata['test_data_used_for_fitting']
            assert not metadata['freight_labels_seen'] and not metadata['heldout_labels_seen']
            assert bank['rank'] == 2 and len(bank['group_ids']) == 3
            record.update(status='completed', axis_sha256=sha256(folder/'visual_axis.pth'),
                          bank_sha256=sha256(folder/'private_group_basis.json'))
            audit['child_pid'] = None
            save()
            print('Completed fold artifact:', task['fold'], flush=True)
        audit.update(status='completed', finished_at=datetime.now().astimezone().isoformat())
        save()
    except BaseException as exc:
        audit.update(status='failed', error=repr(exc), failed_at=datetime.now().astimezone().isoformat())
        save()
        raise


if __name__ == '__main__':
    main()

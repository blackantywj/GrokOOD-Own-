"""Retry only best-checkpoint matched inference and scoring, without training."""
import hashlib
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def main():
    snapshot = WORK / 'source_snapshot'
    env = os.environ.copy()
    env.update(
        PYTHONPATH=f'{WORK}/code:{snapshot}:{snapshot}/transport_migration:{snapshot}/tools',
        CUDA_VISIBLE_DEVICES='GPU-13091ddc-cc05-c32e-f159-6b8356870d08',
        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
        TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1', PYTHONUNBUFFERED='1',
        CUBLAS_WORKSPACE_CONFIG=':4096:8')
    state = dict(started_at=datetime.now().isoformat(), supervisor_pid=os.getpid(),
                 checkpoint=str(WORK / 'best.pth'), gpu=4,
                 cuda_memory_fraction=0.08,
                 fix='Use this experiment source_snapshot instead of obsolete hardcoded snapshot')
    try:
        digest = hashlib.file_digest((WORK / 'best.pth').open('rb'), 'sha256').hexdigest() if sys.version_info >= (3, 11) else None
        if digest is None:
            h = hashlib.sha256()
            with (WORK / 'best.pth').open('rb') as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
                    h.update(block)
            digest = h.hexdigest()
        selection = json.loads((WORK / 'matched_best/checkpoint_selection.json').read_text())
        assert digest == selection['checkpoint_sha256'], 'Checkpoint checksum changed'
        state['checkpoint_sha256'] = digest
        commands = [
            ('inference_best', [sys.executable, '-u', str(WORK / 'code/evaluate_matched.py'),
                '--checkpoint', str(WORK / 'best.pth'), '--config', str(WORK / 'config.py'),
                '--output-dir', str(WORK / 'matched_best'), '--cuda-memory-fraction', '0.08',
                '--model-name', 'Single-head finepair IntraOrth w=0.1 shared-axis, best Polyak']),
            ('scoring_best', [sys.executable, '-u', str(WORK / 'code/score_matched.py'), str(WORK / 'matched_best')])]
        for stage, command in commands:
            state.update(status=stage, command=command, updated_at=datetime.now().isoformat())
            (WORK / 'status.txt').write_text(stage + '\n')
            with (WORK / f'{stage}.log').open('wb', buffering=0) as log:
                proc = subprocess.Popen(command, cwd=snapshot, env=env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT)
                state['pid'] = proc.pid
                (WORK / f'{stage}.pid').write_text(str(proc.pid) + '\n')
                write(WORK / 'retest_best_status.json', state)
                code = proc.wait()
            (WORK / f'{stage}.exit_code').write_text(str(code) + '\n')
            if code:
                raise RuntimeError(f'{stage} exited with code {code}')
        state.update(status='best_evaluation_completed', finished_at=datetime.now().isoformat())
        write(WORK / 'matched_best/completed.json', state)
    except BaseException:
        state.update(status='best_evaluation_failed', error=traceback.format_exc())
        raise
    finally:
        write(WORK / 'retest_best_status.json', state)
        (WORK / 'status.txt').write_text(state['status'] + '\n')


if __name__ == '__main__':
    main()

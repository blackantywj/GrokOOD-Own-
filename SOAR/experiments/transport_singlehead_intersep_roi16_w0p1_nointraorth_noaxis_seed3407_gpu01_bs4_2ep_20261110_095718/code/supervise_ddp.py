"""Detached per-GPU training, best/final matched evaluation, and campaign report."""
import hashlib
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

CAMPAIGN = Path(__file__).resolve().parents[1]
PYTHON = '/home/ywj/miniconda3/envs/src/bin/python'


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def write_json(path, data):
    temp = path.with_suffix('.tmp'); temp.write_text(json.dumps(data, indent=2)); temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8388608), b''):h.update(b)
    return h.hexdigest()


def main():
    work = Path(sys.argv[1]).resolve()
    settings = json.loads((work/'request.json').read_text())
    snapshot = CAMPAIGN/'source_snapshot'
    env = os.environ.copy()
    env.update(PYTHONPATH=f'{CAMPAIGN}/code:{snapshot}:{snapshot}/transport_migration:{snapshot}/tools',
               CUDA_VISIBLE_DEVICES=settings['gpu_uuid'], CUBLAS_WORKSPACE_CONFIG=':4096:8',
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1', PYTHONUNBUFFERED='1')
    state = dict(status='starting', started_at=now(), supervisor_pid=os.getpid(), **settings)

    def run(stage, command, cwd, log_name):
        state.update(status=stage, command=command, updated_at=now())
        (work/'status.txt').write_text(stage+'\n')
        with (work/log_name).open('ab', buffering=0) as log:
            proc = subprocess.Popen(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT)
            state['pid'] = proc.pid
            write_json(work/'launch.json', state)
            (work/(stage+'.pid')).write_text(str(proc.pid)+'\n')
            code = proc.wait()
        (work/(stage+'.exit_code')).write_text(str(code)+'\n')
        if code:
            raise RuntimeError(f'{stage} exited with code {code}; see {log_name}')

    try:
        run('training', [PYTHON,'-u','-m','torch.distributed.run',
            '--master_addr=127.0.0.1','--master_port=29587',
            '--nnodes=1','--nproc_per_node=2','--max_restarts=0',
            str(snapshot/'transport_migration/run_train_periodic_ddp.py'),
            str(work/'config.py'),'--work-dir',str(work),'--launcher','pytorch','--seed','3407','--deterministic'],
            snapshot, 'train.log')
        assert (work/'completed.json').exists()
        # Post-training inference uses only the first physical GPU.
        env['CUDA_VISIBLE_DEVICES'] = settings['gpu_uuid'].split(',')[0]
        for selection, checkpoint in [('best','best.pth'), ('final','final_polyak.pth')]:
            output = work/f'matched_{selection}'
            output.mkdir(exist_ok=True)
            checkpoint_sha256 = sha(work/checkpoint)
            source_json = 'best.json' if selection=='best' else 'final_polyak.json'
            meta = json.loads((work/source_json).read_text())
            write_json(output/'checkpoint_selection.json', dict(selection=selection,
                checkpoint=str(work/checkpoint),checkpoint_sha256=checkpoint_sha256,training_meta=meta))
            run(f'inference_{selection}', [PYTHON,'-u',str(CAMPAIGN/'code/evaluate_matched.py'),
                '--checkpoint',str(work/checkpoint),'--config',str(work/'config.py'),
                '--output-dir',str(output),'--model-name',f'InterSep module ablation {settings["arm"]}, {selection} Polyak'],
                snapshot, f'inference_{selection}.log')
            run(f'scoring_{selection}', [PYTHON,'-u',str(CAMPAIGN/'code/score_matched.py'),str(output)],
                snapshot, f'scoring_{selection}.log')
        state.update(status='completed',finished_at=now())
        (work/'status.txt').write_text('completed\n')
        write_json(work/'launch.json',state)
        write_json(work/'pipeline_completed.json',dict(status='completed',finished_at=now()))
    except BaseException:
        state.update(status='failed',failed_at=now(),error=traceback.format_exc())
        (work/'status.txt').write_text('failed\n')
        write_json(work/'launch.json',state)
        print(state['error'],flush=True)
        raise


if __name__=='__main__':main()

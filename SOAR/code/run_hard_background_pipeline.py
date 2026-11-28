"""Durable preprocessing -> validation -> inherited DDP training/evaluation pipeline."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

WORK=Path(__file__).resolve().parents[1]
PYTHON='/home/ywj/miniconda3/envs/src/bin/python'


def main():
    request=json.loads((WORK/'request.json').read_text())
    snapshot=WORK/'source_snapshot'
    env=os.environ.copy()
    env.update(PYTHONPATH=f'{WORK}/code:{snapshot}:{snapshot}/transport_migration:{snapshot}/tools',
        CUDA_VISIBLE_DEVICES=request['gpu_uuid'], CUBLAS_WORKSPACE_CONFIG=':4096:8',
        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
        TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1',PYTHONUNBUFFERED='1')
    state=dict(supervisor_pid=os.getpid(),started_at=datetime.now(ZoneInfo('America/New_York')).isoformat(),work_dir=str(WORK))
    def status(stage,**kwargs):
        state.update(stage=stage,**kwargs)
        tmp=WORK/'hard_background_pipeline.tmp';tmp.write_text(json.dumps(state,indent=2));tmp.replace(WORK/'hard_background_pipeline.json')
        (WORK/'status.txt').write_text(stage+'\n')
    def run(script,log_name,args=()):
        with (WORK/log_name).open('ab',buffering=0) as log:
            p=subprocess.Popen([PYTHON,'-u',str(WORK/'code'/script),*map(str,args)],cwd=snapshot,env=env,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            status(script,pid=p.pid)
            code=p.wait()
        if code:raise RuntimeError(f'{script} failed ({code}); see {log_name}')
    processes=[]
    try:
        status('mining_class_hard_backgrounds')
        for rank,gpu in enumerate(request['gpu_uuid'].split(',')):
            local=env.copy();local['CUDA_VISIBLE_DEVICES']=gpu
            with (WORK/f'hard_background_rank{rank}.log').open('ab',buffering=0) as log:
                p=subprocess.Popen([PYTHON,'-u',str(WORK/'code/build_class_hard_background.py'),'--rank',str(rank)],
                    cwd=snapshot,env=local,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            processes.append(p)
        status('mining_class_hard_backgrounds',worker_pids=[p.pid for p in processes])
        while any(p.poll() is None for p in processes):
            failed=[p for p in processes if p.poll() not in (None,0)]
            if failed:raise RuntimeError(f'mining failed: {[(p.pid,p.returncode) for p in failed]}')
            time.sleep(10)
        assert all(p.returncode==0 for p in processes)
        run('finalize_class_hard_background.py','hard_background_finalize.log')
        run('verify_class_hard_background.py','hard_background_tests.log')
        run('verify_highconfidence_background.py','highconfidence_background_tests.log')
        run('verify_fixed3.py','fixed3_tests.log',[WORK])
        run('supervise_ddp.py','supervisor.log',[WORK])
        status('completed')
    except BaseException:
        for p in processes:
            if p.poll() is None:p.terminate()
        status('failed',error=traceback.format_exc())
        raise


if __name__=='__main__':main()

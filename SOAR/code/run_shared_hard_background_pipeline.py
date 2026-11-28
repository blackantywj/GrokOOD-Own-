"""Wait for immutable shared hard-background cache, validate, then train/evaluate on GPUs0,1."""
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

WORK=Path(__file__).resolve().parents[1]
PYTHON='/home/ywj/miniconda3/envs/src/bin/python'


def main():
    request=json.loads((WORK/'request.json').read_text())
    producer=Path(request['background_producer'])
    snapshot=WORK/'source_snapshot'
    env=os.environ.copy()
    env.update(PYTHONPATH=f'{WORK}/code:{snapshot}:{snapshot}/transport_migration:{snapshot}/tools',
        CUDA_VISIBLE_DEVICES=request['gpu_uuid'],CUBLAS_WORKSPACE_CONFIG=':4096:8',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1',PYTHONUNBUFFERED='1')
    state=dict(supervisor_pid=os.getpid(),started_at=datetime.now(ZoneInfo('America/New_York')).isoformat(),
        work_dir=str(WORK),gpu=request['gpu'],background_producer=str(producer))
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
    try:
        status('waiting_for_shared_hard_background_cache')
        while not (Path(request['hard_background_cache'])/'complete.json').exists():
            upstream=json.loads((producer/'hard_background_pipeline.json').read_text())
            if upstream['stage']=='failed':raise RuntimeError('Shared background producer failed: '+str(upstream.get('error')))
            progress=[]
            for rank in range(2):
                p=Path(request['hard_background_cache'])/f'progress_rank{rank}.json'
                if p.exists():progress.append(json.loads(p.read_text()).get('processed',0))
            status('waiting_for_shared_hard_background_cache',shared_processed_images=sum(progress),shared_total_images=102176)
            time.sleep(30)
        run('prepare_shared_hard_background.py','prepare_shared_hard_background.log')
        run('verify_class_hard_background.py','hard_background_tests.log')
        run('verify_fixed3.py','fixed3_tests.log',[WORK])
        run('supervise_ddp.py','supervisor.log',[WORK])
        status('completed')
    except BaseException:
        status('failed',error=traceback.format_exc())
        raise


if __name__=='__main__':main()

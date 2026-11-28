import json, os, subprocess, sys, traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
work=Path(__file__).resolve().parent
repo=work.parents[1]
def now(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
meta=json.loads((work/'launch.json').read_text())
try:
    env=os.environ.copy()
    env.update(PYTHONPATH=f'{work}:{repo}:{repo}/tools:{repo}/transport_migration',CUDA_VISIBLE_DEVICES='GPU-13091ddc-cc05-c32e-f159-6b8356870d08',CUBLAS_WORKSPACE_CONFIG=':4096:8',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD='1')
    command=['/home/ywj/miniconda3/envs/src/bin/python','-u',str(repo/'transport_migration/run_train.py'),str(work/'allgt_no_sampling_config.py'),'--work-dir',str(work),'--gpu-id','0','--seed','3407','--deterministic']
    with (work/'train.log').open('ab',buffering=0) as stream:
        child=subprocess.Popen(command,cwd=repo,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        meta.update(status='running',pid=child.pid,supervisor_pid=os.getpid(),started_at=now(),command=command)
        (work/'launch.json').write_text(json.dumps(meta,indent=2))
        (work/'train.pid').write_text(str(child.pid)+'\n')
        (work/'status.txt').write_text('running\n')
        print(json.dumps(meta),flush=True)
        code=child.wait()
    meta.update(status='completed' if code==0 else 'failed',exit_code=code,finished_at=now())
    (work/'launch.json').write_text(json.dumps(meta,indent=2))
    (work/'exit_code.txt').write_text(str(code)+'\n')
    (work/'status.txt').write_text(meta['status']+'\n')
    print(json.dumps(meta),flush=True)
    sys.exit(code)
except Exception:
    (work/'supervisor_error.txt').write_text(traceback.format_exc())
    (work/'status.txt').write_text('failed\n')
    raise

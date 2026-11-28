"""Start each prepared rerun once its assigned CUDA pair passes a real operation."""
import argparse,json,os,subprocess,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

PYTHON='/home/ywj/miniconda3/envs/src/bin/python'
def now():return datetime.now(ZoneInfo('America/New_York')).isoformat()
def write(path,data):
 tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');args=parser.parse_args()
 campaign=Path(__file__).resolve().parent
 # Lock prevents two queue launchers from creating duplicate training processes.
 import fcntl
 lock=(campaign/'launcher.lock').open('w')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 works=list(map(Path,json.loads((campaign/'works.json').read_text())))
 pending=list(works)
 while pending:
  for w in pending[:]:
   if (w/'launch.json').exists():
    pending.remove(w);continue
   req=json.loads((w/'request.json').read_text());env=os.environ.copy()
   env.update(CUDA_VISIBLE_DEVICES=req['gpu_uuid'],OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
   probe="import torch; assert torch.cuda.device_count()==2; [(torch.ones(8,device=f'cuda:{i}').sum().item(),torch.cuda.synchronize(i)) for i in range(2)]; print('CUDA_PAIR_OK')"
   try:
    result=subprocess.run([PYTHON,'-c',probe],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=30)
    ok=result.returncode==0;detail=result.stdout
   except subprocess.TimeoutExpired:
    ok=False;detail='CUDA probe exceeded 30 seconds'
   write(w/'cuda_preflight.json',dict(checked_at=now(),gpu=req['gpu'],passed=ok,output=detail))
   if not ok:
    (w/'status.txt').write_text('waiting_for_cuda\n')
    print(now(),req['gpu'],'waiting_for_cuda',flush=True);continue
   # Check original initialization before delegating to the original supervisor.
   cfg={};exec((w/'config.py').read_text(),cfg)
   assert cfg['resume_from'] is None and not cfg['auto_resume']
   assert cfg['load_from']=='/storage/disk1/ywj/SLIP-RS/SLIP_RS_L.pth'
   with (w/'supervisor.log').open('ab',buffering=0) as log:
    proc=subprocess.Popen([PYTHON,'-u',str(w/'code/supervise_ddp.py'),str(w)],cwd=w/'source_snapshot',stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   (w/'supervisor.pid').write_text(str(proc.pid)+'\n')
   write(w/'queue_dispatched.json',dict(dispatched_at=now(),pid=proc.pid,gpu=req['gpu']))
   pending.remove(w);print(now(),req['gpu'],'dispatched',proc.pid,flush=True)
  write(campaign/'queue_status.json',dict(updated_at=now(),pid=os.getpid(),pending=[str(w) for w in pending],dispatched=[str(w) for w in works if w not in pending]))
  if not args.wait or not pending:break
  time.sleep(60)

if __name__=='__main__':main()

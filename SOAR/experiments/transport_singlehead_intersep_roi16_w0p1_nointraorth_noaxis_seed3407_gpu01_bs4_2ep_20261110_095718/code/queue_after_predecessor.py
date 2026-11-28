"""Start exactly once after the predecessor pipeline succeeds and GPUs are idle."""
import fcntl, hashlib, json, os, subprocess, sys, time, traceback
from pathlib import Path
from datetime import datetime, timezone
PYTHON='/home/ywj/miniconda3/envs/src/bin/python'

def read_json(path):
    try: return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError): return {}

def baseline_state(base):
    state=read_json(base/'launch.json').get('status')
    if state=='failed': return 'failed'
    if read_json(base/'pipeline_completed.json').get('status')=='completed' and state=='completed':
        return 'completed'
    return 'waiting_predecessor'

def gpu_idle(uuids):
    output=subprocess.check_output(['nvidia-smi','--query-gpu=uuid,memory.used',
        '--format=csv,noheader,nounits'],text=True)
    memory={row.split(',')[0].strip():float(row.split(',')[1]) for row in output.splitlines()}
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
        '--format=csv,noheader,nounits'],text=True)
    busy={row.split(',')[0].strip() for row in processes.splitlines() if ',' in row}
    return all(u in memory and memory[u]<1000 and u not in busy for u in uuids)

def write(path,data):
    temp=path.with_suffix('.tmp'); temp.write_text(json.dumps(data,indent=2));temp.replace(path)

def verify(work):
    for file in ['intersep_tests.json','initialization_verified.json','preflight_verified.json']:
        assert read_json(work/file).get('status')=='passed',file
    for rel,expected in read_json(work/'source_hashes.json').items():
        assert hashlib.sha256((work/rel).read_bytes()).hexdigest()==expected,rel

def main():
    work=Path(__file__).resolve().parents[1]
    settings=read_json(work/'request.json'); base=Path(settings['wait_for'])
    lock=(work/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (work/'training.pid').exists(), 'This experiment has already been launched'
    record=dict(pid=os.getpid(),baseline=str(base),gpus=settings['gpu'])
    (work/'queue.pid').write_text(str(os.getpid())+'\n')
    try:
        verify(work)
        while True:
            state=baseline_state(base)
            if state=='failed': raise RuntimeError('Predecessor pipeline failed; experiment was not launched')
            if state=='completed':
                state='ready' if gpu_idle(settings['gpu_uuid'].split(',')) else 'waiting_gpu'
            record.update(status=state,updated_at=datetime.now(timezone.utc).isoformat())
            write(work/'queue_status.json',record)
            (work/'status.txt').write_text(state+'\n')
            if state=='ready': break
            time.sleep(30)
        verify(work)
        record.update(status='launching'); write(work/'queue_status.json',record)
        with (work/'supervisor.log').open('ab',buffering=0) as log:
            process=subprocess.Popen([PYTHON,'-u',str(work/'code/supervise_ddp.py'),str(work)],
                cwd=work,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            (work/'supervisor.pid').write_text(str(process.pid)+'\n')
            record.update(status='running',supervisor_pid=process.pid);write(work/'queue_status.json',record)
            code=process.wait()
        if code: raise RuntimeError(f'Supervisor exited {code}')
        record.update(status='completed'); write(work/'queue_status.json',record)
    except BaseException:
        record.update(status='failed',error=traceback.format_exc());write(work/'queue_status.json',record)
        (work/'status.txt').write_text('queue_failed\n')
        raise

if __name__=='__main__':main()

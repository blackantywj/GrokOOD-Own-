"""Wait for the previous GPU0 pipeline and a free GPU without interrupting it."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
work = root/'gpu0_sibling_ignore'
dependency = root.parent/'intersep_module_ablation_w0p05_20261031_0108/gpu0_no_query_balance_retry_20261031_0905'
request = json.loads((work/'request.json').read_text())
(work/'status.txt').write_text('queued_after_previous_gpu0_pipeline\n')
(work/'queue.json').write_text(json.dumps(dict(pid=os.getpid(), dependency=str(dependency), gpu_uuid=request['gpu_uuid']), indent=2))
free_checks = 0
while True:
    state = json.loads((dependency/'launch.json').read_text())
    terminal = state.get('status') in ('completed', 'failed')
    try:
        used = int(subprocess.check_output([
            'nvidia-smi', '-i', request['gpu_uuid'],
            '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
    except (ValueError, subprocess.CalledProcessError):
        used = 999999
    free_checks = free_checks + 1 if terminal and used < 1000 else 0
    if free_checks >= 2:
        break
    time.sleep(30)
os.execv(sys.executable, [sys.executable, '-u', str(root/'code/supervise.py'), str(work)])

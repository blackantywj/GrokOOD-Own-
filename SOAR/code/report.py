import fcntl
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
with (root / '.report.lock').open('w') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    lines = ['# Three-balance verification', '',
             '7615 images; AP@[.50:.95], macro across three major classes, percent.', '',
             '| GPU | Arm | Status | best Seen | best Unseen | final Seen | final Unseen |',
             '|---|---|---|---:|---:|---:|---:|']
    for arm in json.loads((root/'manifest.json').read_text())['arms']:
        w = Path(arm['work_dir'])
        status = (w/'status.txt').read_text().strip() if (w/'status.txt').exists() else 'prepared'
        values = []
        for selection in ['best', 'final']:
            for split in ['seen', 'unseen']:
                f = w/f'matched_{selection}'/f'metrics_{split}.json'
                values.append(f"{json.loads(f.read_text())['groups'][split]['macro']['AP']*100:.4f}" if f.exists() else 'pending')
        lines.append(f"| {arm['gpu']} | {arm['arm']} | {status} | " + ' | '.join(values) + ' |')
    temp = root/'SUMMARY.tmp'
    temp.write_text('\n'.join(lines)+'\n')
    temp.replace(root/'SUMMARY.md')

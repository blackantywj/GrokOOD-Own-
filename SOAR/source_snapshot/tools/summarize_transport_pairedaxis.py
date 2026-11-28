"""Write progress and final metrics for the three independent transport runs."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time


TASKS = ('vehicle', 'ship', 'plane')
GROUPS = ('all', 'seen', 'unseen', 'partial')
METRICS = ('AP', 'AP50', 'AR1500', 'R50')


def atomic_write(path, text):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text)
    temporary.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def alive(pid, task, work):
    if pid is None:
        return None
    try:
        proc = Path('/proc') / str(pid)
        command = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode()
        state = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        return (state != 'Z' and 'run_transport_pairedaxis.py' in command
                and '--task ' + task in command and str(work) in command)
    except (FileNotFoundError, ProcessLookupError):
        return False


def summarize(work, pids):
    protocol = read_json(work / 'data/protocol.json')
    report = dict(updated_utc=datetime.now(timezone.utc).isoformat(), tasks={})
    lines = ['# Transport paired-axis run', '',
             'Updated (UTC): ' + report['updated_utc'], '',
             'Each detector is evaluated on all 21,396 released test images. '
             'Metrics below are percentages; partial labels are reported separately.', '',
             '| Task | Status | Training iterations | Latest logged loss |',
             '|---|---|---:|---:|']
    for task in TASKS:
        directory = work / task / 'train'
        latest = {}
        for path in sorted(directory.glob('*.log.json')):
            for line in path.read_text().splitlines():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if item.get('mode') == 'train' and 'loss' in item:
                    latest = item
        count = math.ceil(protocol['splits']['train']['tasks'][task]['images'] / 4)
        metrics_path = directory / 'evaluation/metrics.json'
        metrics = read_json(metrics_path)
        checkpoint = directory / 'epoch_1.pth'
        valid = metrics is not None and all(
            isinstance(metrics.get(g + '_' + m), (int, float))
            and math.isfinite(metrics[g + '_' + m])
            for g in GROUPS for m in METRICS)
        running = alive(pids.get(task), task, work)
        if valid and checkpoint.is_file():
            status = 'completed'
        elif running is False:
            status = 'stopped_without_complete_outputs'
        elif checkpoint.is_file():
            status = 'evaluating' if running else 'checkpoint_ready'
        else:
            status = 'training' if running else 'pending_or_unmonitored'
        entry = dict(status=status, pid=pids.get(task), process_running=running,
                     last_training_log=latest, total_iterations=count,
                     checkpoint=str(checkpoint) if checkpoint.is_file() else None,
                     metrics_path=str(metrics_path), metrics=metrics,
                     paired_refresh=read_json(directory / 'paired_transport_refresh.json'))
        report['tasks'][task] = entry
        loss = latest.get('loss')
        loss_text = '-' if loss is None else f'{loss:.5f}'
        progress = count if checkpoint.is_file() else latest.get('iter', 0)
        lines.append(f'| {task} | {status} | {progress}/{count} | {loss_text} |')
    lines += ['', '| Task | Group | AP | AP50 | AR1500 | R50 |',
              '|---|---|---:|---:|---:|---:|']
    for task, entry in report['tasks'].items():
        if entry['status'] != 'completed':
            continue
        for group in GROUPS:
            values = ' | '.join(f"{100 * entry['metrics'][group + '_' + m]:.2f}" for m in METRICS)
            lines.append(f'| {task} | {group} | {values} |')
    report['complete'] = all(t['status'] == 'completed' for t in report['tasks'].values())
    lines += ['', 'Final checkpoints: `<task>/train/epoch_1.pth` (Polyak averaged).',
              'Predictions and metrics: `<task>/train/evaluation/`.',
              'Training loss is the latest logged batch average, not a test metric.', '']
    atomic_write(work / 'summary.json', json.dumps(report, indent=2))
    atomic_write(work / 'RESULTS.md', '\n'.join(lines))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-root', required=True, type=Path)
    parser.add_argument('--pid', action='append', default=[], metavar='TASK=PID')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    pids = {task: int(pid) for task, pid in (value.split('=', 1) for value in args.pid)}
    if args.watch and set(pids) != set(TASKS):
        parser.error('--watch requires a --pid for each of vehicle, ship and plane')
    while True:
        report = summarize(args.work_root.resolve(), pids)
        print(report['updated_utc'], {t: v['status'] for t, v in report['tasks'].items()}, flush=True)
        if not args.watch or report['complete']:
            break
        if all(v['status'] in ('completed', 'stopped_without_complete_outputs')
               for v in report['tasks'].values()):
            raise SystemExit('One or more runs stopped without final outputs; inspect task logs.')
        time.sleep(30)


if __name__ == '__main__':
    main()

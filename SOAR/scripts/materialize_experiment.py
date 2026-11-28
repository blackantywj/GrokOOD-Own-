"""Reconstruct a selected SLIP-RS experiment source tree without its artifacts."""

import argparse
import json
import shutil
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / 'experiments/manifest.json').read_text())
    experiments = manifest['experiments']
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='list available experiment names')
    parser.add_argument('experiment', nargs='?')
    parser.add_argument('destination', nargs='?', type=Path)
    args = parser.parse_args()
    if args.list:
        print(manifest['reference'])
        print('\n'.join(experiments))
        return
    if args.experiment != manifest['reference'] and args.experiment not in experiments:
        parser.error('choose an experiment from --list')
    if args.destination is None:
        parser.error('provide a new destination directory')

    destination = args.destination.resolve()
    try:
        destination.mkdir(parents=True)
    except FileExistsError:
        parser.error(f'destination already exists: {destination}')
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc', '.pytest_cache')
    for name in ('code', 'source_snapshot'):
        shutil.copytree(root / name, destination / name, ignore=ignore)
    for name in ('config.py', 'domain_mapping.json', 'EXPERIMENT.md'):
        shutil.copy2(root / name, destination / name)
    (destination / 'reference').mkdir()
    shutil.copy2(root / 'reference/evaluation_groups.json', destination / 'reference')

    if args.experiment in experiments:
        for name in experiments[args.experiment]['removed']:
            (destination / name).unlink()
        overlay = root / 'experiments' / args.experiment
        if overlay.exists():
            shutil.copytree(overlay, destination, dirs_exist_ok=True, ignore=ignore)
    print(destination)


if __name__ == '__main__':
    main()

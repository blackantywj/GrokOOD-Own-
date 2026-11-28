"""Train with DDP and retain the reference periodic Polyak artifacts."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import importlib.util
import json
import pickle
import traceback
from pathlib import Path

import torch.distributed as dist
from mmcv import Config
from transport_migration.compat import install as install_compat
from transport_migration.periodic_eval_ddp import install as install_eval
from transport_migration.evaluate import evaluate


def main():
    install_compat()
    install_eval()
    path = Path(__file__).resolve().parent.parent / 'tools/train.py'
    spec = importlib.util.spec_from_file_location('mmdet_tools_train', path)
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    args = train.parse_args()
    cfg = Config.fromfile(args.config)
    if args.cfg_options:
        cfg.merge_from_dict(args.cfg_options)
    work = Path(args.work_dir or cfg.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    try:
        train.main()
        failure = [None]
        if dist.get_rank() == 0:
            try:
                for name in ('best.pth', 'best.json', 'evaluation_history.jsonl',
                             'test_predictions.pkl', 'prediction_manifest.json'):
                    if not (work / name).is_file():
                        raise RuntimeError('Missing final artifact: ' + name)
                with (work / 'test_predictions.pkl').open('rb') as stream:
                    predictions = pickle.load(stream)
                manifest = json.loads((work / 'prediction_manifest.json').read_text())
                evaluate(predictions, manifest['annotation'], work / 'metrics.json')
                (work / 'completed.json').write_text(json.dumps(dict(
                    status='completed', metrics=str(work / 'metrics.json')), indent=2))
            except Exception:
                failure[0] = traceback.format_exc()
        dist.broadcast_object_list(failure, src=0)
        if failure[0] is not None:
            raise RuntimeError(failure[0])
    except BaseException:
        rank = int(os.environ.get('RANK', 0))
        (work / f'failed_rank{rank}.json').write_text(json.dumps(dict(
            status='failed', error=traceback.format_exc()), indent=2))
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()

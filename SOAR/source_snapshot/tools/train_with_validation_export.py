"""Run the unchanged train entry point and retain its original val results.

This wrapper adds observation only: evaluate receives the identical result
object and arguments, and returns its original metric object. No model,
sampler, optimizer, RNG, precision or evaluation option is overridden.
"""
import hashlib
import json
from pathlib import Path
import pickle
import runpy
import sys


def export_evaluator(original, directory, expected_annotation):
    directory = Path(directory)
    expected_annotation = Path(expected_annotation).resolve()

    def evaluate(dataset, results, *args, **kwargs):
        if Path(dataset.ann_file).resolve() != expected_annotation:
            raise ValueError('Unexpected evaluation annotation; refusing to mix predictions')
        if len(results) != len(dataset) or len(dataset.img_ids) != len(results):
            raise ValueError('Prediction/image sequence length mismatch')
        destination = directory/'validation_predictions_epoch1.pkl'
        directory.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents a repeated evaluation overwriting evidence.
        with destination.open('xb') as stream:
            pickle.dump(results, stream, protocol=pickle.HIGHEST_PROTOCOL)
        digest = hashlib.sha256()
        with destination.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        manifest = dict(annotation=str(expected_annotation),
            images=len(results), image_ids=[int(v) for v in dataset.img_ids],
            predictions=str(destination), sha256=digest.hexdigest(),
            original_evaluator_called=False)
        manifest_path = directory/'validation_export.json'
        manifest_path.write_text(json.dumps(manifest, indent=2))
        # Delegate without replacing, copying, filtering or rescoring results.
        metrics = original(dataset, results, *args, **kwargs)
        manifest['original_evaluator_called'] = True
        manifest['original_metrics'] = metrics
        manifest_path.write_text(json.dumps(manifest, indent=2))
        return metrics

    return evaluate


def main():
    from mmcv import Config
    from mmdet.datasets.rs_dataset import RS_Dataset
    cfg = Config.fromfile(sys.argv[1])
    original = RS_Dataset.evaluate
    RS_Dataset.evaluate = export_evaluator(original, cfg.work_dir, cfg.data.val.ann_file)
    sys.argv[0] = 'tools/train.py'
    try:
        runpy.run_path('tools/train.py', run_name='__main__')
    finally:
        RS_Dataset.evaluate = original


if __name__ == '__main__':
    main()

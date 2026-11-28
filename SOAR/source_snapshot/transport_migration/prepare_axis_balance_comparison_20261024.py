"""Create three controlled semantic-filtered IntraOrth comparison configs."""
import hashlib
import json
from pathlib import Path
import sys

from mmcv import Config


REPO = Path(__file__).resolve().parents[1]
WORKS = REPO / 'work_dirs'
sys.path.insert(0, str(REPO / 'tools'))
sys.path.insert(0, str(REPO / 'transport_migration'))
SOURCE = WORKS / 'transport_intraorth_balancedqueue_semantic_filtered_test5_20261024'
AXIS_CACHE = WORKS / 'transport_baseline_intraorth_fulltrain_axes_test5_20261019' / 'all_train_axes'
ANNOTATION = Path(
    '/storage/disk1/ywj/data/transport_open_set/transport_open_set/'
    'intraorth_semantic_filtered_20261022/train.json')
EXPERIMENTS = (
    ('axisfix_filtered_originalintraorth_gpu1_20261024', 1,
     'instance_topquality_frozenvisualaxis_margin', False),
    ('axisfix_filtered_existingqueue_gpu2_20261024', 2,
     'instance_topquality_frozenvisualaxis_balancedqueue_margin', False),
    ('axisfix_filtered_equalquota_gpu3_20261024', 3,
     'instance_topquality_frozenvisualaxis_balancedqueue_margin', True),
)
NAMES = ('vehicle', 'ship', 'plane')


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def main():
    if not SOURCE.joinpath('config.py').is_file():
        raise FileNotFoundError(SOURCE / 'config.py')
    if not ANNOTATION.is_file():
        raise FileNotFoundError(ANNOTATION)
    for name in NAMES:
        if not (AXIS_CACHE / f'{name}_axis.pth').is_file():
            raise FileNotFoundError(AXIS_CACHE / f'{name}_axis.pth')

    outputs = []
    for exp_name, gpu, mode, equal_quota in EXPERIMENTS:
        work = WORKS / exp_name
        if work.exists():
            if any(work.iterdir()):
                raise FileExistsError(f'Refusing to overwrite {work}')
        else:
            work.mkdir(parents=True)
        cfg = Config.fromfile(str(SOURCE / 'config.py'))
        assert Path(cfg.data.train.ann_file).resolve() == ANNOTATION.resolve()
        assert Path(cfg.data.val.ann_file).resolve() == Path(
            '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/'
            'transport_migration/assets/test5_seed3407.json')

        branches = [cfg.model.roi_head, *cfg.model.extra_roi_heads]
        assert len(branches) == len(NAMES)
        for name, roi in zip(NAMES, branches):
            head = roi.bbox_head
            head.dosl_intraorth_mode = mode
            head.dosl_visual_axis_path = str(AXIS_CACHE / f'{name}_axis.pth')
            head.dosl_intraorth_balance_equal_quota = equal_quota

        hook = cfg.custom_hooks[-1]
        assert hook.type == 'FullTrainingPairedAxisHook'
        hook.cache = str(AXIS_CACHE)
        hook.config = str(work / 'config.py')
        hook.domain_filter_annotation = str(ANNOTATION)
        cfg.work_dir = str(work)
        cfg.dump(str(work / 'config.py'))
        metadata = dict(
            name=exp_name,
            physical_gpu=gpu,
            source_config=str(SOURCE / 'config.py'),
            config=str(work / 'config.py'),
            work_dir=str(work),
            train_annotation=str(ANNOTATION),
            train_annotation_sha256=digest(ANNOTATION),
            validation_annotation=str(cfg.data.val.ann_file),
            visual_axis_cache=str(AXIS_CACHE),
            visual_axis_source='all coarse-class positives; original full-train cache',
            intraorth_mode=mode,
            equal_quota=equal_quota,
            seed=3407,
            deterministic=True,
            queue=(dict(capacity=64, current_per_domain=4, min_support=8,
                        support_domains=2,
                        sampling='two global support domains, up to four FIFO samples each')
                   if equal_quota else None),
        )
        (work / 'experiment.json').write_text(
            json.dumps(metadata, indent=2) + '\n')
        outputs.append(metadata)
    print(json.dumps(outputs, indent=2))


if __name__ == '__main__':
    main()

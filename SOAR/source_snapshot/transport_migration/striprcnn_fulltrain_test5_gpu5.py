"""Strip R-CNN on the full transport training set and fixed test5 subset.

This keeps the StripNet detector settings from the corrected 10% experiment
while matching the baseline data split and Polyak evaluation protocol.
"""
_base_ = [
    '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/'
    'striprcnn_hbb_10pct_gpu6_corrected_v2_20261022/striprcnn_hbb_10pct_gpu6.py'
]

data = dict(
    train=dict(
        ann_file='/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/'
                 'transport_migration/assets/train.json'),
    val=dict(
        ann_file='/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/'
                 'transport_migration/assets/test5_seed3407.json'),
    test=dict(
        ann_file='/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/'
                 'transport_migration/assets/test5_seed3407.json'))

# Match baseline selection: evaluate Polyak weights every 1000 iterations.
checkpoint_config = None
evaluation = dict(interval=1000, by_epoch=False, metric='bbox')
transport_periodic_eval = True
work_dir = '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/'
work_dir += 'striprcnn_fulltrain_test5_gpu5_20261023'
load_from = None
resume_from = None
custom_imports = dict(
    imports=['transport_migration.model', 'transport_migration.periodic_eval',
             'mmdet.models.backbones.stripnet_rs'],
    allow_failed_imports=False)
custom_hooks = [
    dict(type='SetEpochInfoHook'),
    dict(type='TransportPolyakAverageHook', start_iter=500,
         priority='ABOVE_NORMAL')]
gpu_ids = [0]

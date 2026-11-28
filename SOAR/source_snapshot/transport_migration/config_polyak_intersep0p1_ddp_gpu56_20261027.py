"""Filtered IntraOrth + Polyak, with the reference weight-0.1 InterSep contrast."""

_base_ = '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/transport_migration/config_polyak_ddp_gpu34_20261027.py'

work_dir = '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_ort_semantic_filtered_20261022/restart_polyak_bhcl0p1_ddp_gpu56_20261027'

model = dict(
    type='ContrastiveTransportSLIP',
    roi_contrastive_mode='intersep_major_prototype',
    roi_contrastive_weight=0.1,
    roi_contrastive_temperature=0.1,
    roi_contrastive_balance_power=1.0,
)

custom_imports = dict(
    imports=[
        'transport_migration.model',
        'transport_migration.hook',
        'transport_migration.full_train_axes',
        'transport_migration.roi_contrastive',
    ],
    allow_failed_imports=False,
)

custom_hooks = [
    dict(type='SetEpochInfoHook'),
    dict(type='WarmupPolyakAverageHook', start_iter=500,
         priority='ABOVE_NORMAL'),
    dict(
        type='FullTrainingPairedAxisHook',
        cache='/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_baseline_ort_fulltrain_axes_test5_20261019/all_train_axes',
        config='/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_baseline_ort_fulltrain_axes_test5_20261019/train/config.py',
        refresh_iter=500,
        priority='LOWEST'),
    dict(type='RoIContrastiveStepHook', priority='VERY_HIGH'),
]

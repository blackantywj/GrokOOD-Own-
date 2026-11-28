"""Repeat the filtered IntraOrth run with post-warmup Polyak checkpoint weights."""

_base_ = '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_ort_semantic_filtered_20261022/restart_nopolyak_ddp_gpu34_20261027/config_nopolyak_ddp_gpu34_20261027.py'

work_dir = '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_ort_semantic_filtered_20261022/restart_polyak_ddp_gpu34_20261027'

custom_hooks = [
    dict(type='SetEpochInfoHook'),
    # Run after the optimizer, before the checkpoint hook at epoch end.
    dict(type='WarmupPolyakAverageHook', start_iter=500,
         priority='ABOVE_NORMAL'),
    dict(
        type='FullTrainingPairedAxisHook',
        cache='/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_baseline_ort_fulltrain_axes_test5_20261019/all_train_axes',
        config='/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_baseline_ort_fulltrain_axes_test5_20261019/train/config.py',
        refresh_iter=500,
        priority='LOWEST'),
]

find_unused_parameters = True
transport_periodic_eval = False
resume_from = None
auto_resume = False

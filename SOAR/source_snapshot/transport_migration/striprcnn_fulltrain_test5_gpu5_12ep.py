"""12-epoch Strip R-CNN run on the full transport train split and fixed test5."""
_base_ = ['./striprcnn_fulltrain_test5_gpu5.py']

runner = dict(type='EpochBasedRunner', max_epochs=12)
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[8, 11])
checkpoint_config = None
evaluation = dict(interval=1000, by_epoch=False, metric='bbox')
transport_periodic_eval = True
work_dir = '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/'
work_dir += 'striprcnn_fulltrain_test5_gpu5_12ep_20261023'
custom_hooks = [
    dict(type='SetEpochInfoHook'),
    dict(type='TransportPolyakAverageHook', start_iter=500,
         priority='ABOVE_NORMAL')]

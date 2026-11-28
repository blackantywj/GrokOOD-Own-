"""Strip R-CNN backbone with the benchmark's standard HBB detector/head."""
_base_ = ['./baseline_10pct_unseen500_gpu5.py']

model = dict(
    backbone=dict(
        _delete_=True,
        type='StripNet',
        embed_dims=[32, 64, 160, 256],
        k1s=[1, 1, 1, 1],
        k2s=[19, 19, 19, 19],
        drop_rate=0.1,
        drop_path_rate=0.15,
        depths=[3, 3, 5, 2],
        init_cfg=dict(
            type='Pretrained',
            checkpoint='/storage/disk1/ywj/SLIP-RS/remote_hbb_benchmark/checkpoints/stripnet_t_backbone.pth'),
        norm_cfg=dict(type='BN', requires_grad=True)),
    neck=dict(in_channels=[32, 64, 160, 256], out_channels=256, num_outs=5))

data = dict(
    val=dict(ann_file='/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/transport_migration/assets/hbb_benchmark_10pct_seed3407/test_unseen500_freq.json'),
    test=dict(ann_file='/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/transport_migration/assets/hbb_benchmark_10pct_seed3407/test_unseen500_freq.json'))

# Train for the same single 10% data epoch as SLIP-RS. Evaluate only once after
# training, then use the saved checkpoint for both frozen frequency subsets.
transport_periodic_eval = False
evaluation = dict(interval=1, by_epoch=True, metric='bbox')
checkpoint_config = dict(_delete_=True, interval=1)
work_dir = '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/striprcnn_hbb_10pct_gpu6_20261022'
# The base benchmark config points to the SLIP-RS/ConvNeXt checkpoint. That
# whole-detector checkpoint is incompatible with StripNet and silently prevents
# the pretrained StripNet initialization above from defining the backbone.
load_from = None
resume_from = None
custom_imports = dict(
    imports=['transport_migration.model', 'transport_migration.periodic_eval',
             'mmdet.models.backbones.stripnet_rs'],
    allow_failed_imports=False)

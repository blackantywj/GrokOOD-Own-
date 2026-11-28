_base_ = ['./baseline_10pct_unseen500_gpu5.py']

model = dict(
    backbone=dict(
        _delete_=True,
        type='LSKNet',
        embed_dims=[32, 64, 160, 256],
        drop_rate=0.1,
        drop_path_rate=0.1,
        depths=[3, 3, 5, 2],
        init_cfg=dict(type='Pretrained', checkpoint='/storage/disk1/ywj/SLIP-RS/remote_hbb_benchmark/checkpoints/lsk_t_backbone_state_dict.pth'),
        norm_cfg=dict(type='BN', requires_grad=True)),
    neck=dict(in_channels=[32, 64, 160, 256], out_channels=256, num_outs=5))

work_dir = '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/lsknet_hbb_10pct_unseen500_gpu6_20261022'
gpu_ids = [0]

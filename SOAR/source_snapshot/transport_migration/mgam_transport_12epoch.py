_base_ = [
    '../../remote_hbb_benchmark/vendor/MGAM/configs/mgam/visdrone/faster-rcnn_r50_fpn_1x_visdrone.py'
]

classes = ('vehicle', 'ship', 'plane')
data_root = '/storage/disk1/ywj/data/transport_open_set/transport_open_set/'
train_ann = data_root + 'intraorth_semantic_filtered_20261022/train.json'
train_img = data_root + 'train/images/'
test_ann = ('/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/'
            'transport_migration/assets/test5_seed3407.json')
test_img = data_root + 'test/images/'
work_dir = ('/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/'
            'transport_mgam_semantic_filtered_test5_20261023')

custom_imports = dict(
    imports=['mmdetection_sliprs.transport_migration.mgam_register'],
    allow_failed_imports=False)

max_epochs = 12
train_batch_size_per_gpu = 4
train_num_workers = 4

model = dict(
    roi_head=dict(bbox_head=dict(num_classes=3)))

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PackDetInputs')
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(1024, 1024), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs', meta_keys=(
        'img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))
]

train_dataloader = dict(
    batch_size=train_batch_size_per_gpu,
    num_workers=train_num_workers,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    batch_sampler=dict(type='AspectRatioBatchSampler'),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file=train_ann,
        data_prefix=dict(img=train_img),
        metainfo=dict(classes=classes),
        filter_cfg=dict(filter_empty_gt=False, min_size=1),
        pipeline=train_pipeline))

test_dataset = dict(
    type='CocoDataset',
    data_root=data_root,
    ann_file=test_ann,
    data_prefix=dict(img=test_img),
    metainfo=dict(classes=classes),
    test_mode=True,
    pipeline=test_pipeline)
val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=test_dataset)
test_dataloader = val_dataloader
val_evaluator = dict(type='CocoMetric', ann_file=test_ann, metric='bbox', classwise=True, proposal_nums=(100, 300, 1500))
test_evaluator = val_evaluator

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs,
                 val_begin=1, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(type='MultiStepLR', begin=0, end=max_epochs, by_epoch=True,
         milestones=[8, 11], gamma=0.1)
]
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='SGD', lr=0.005, momentum=0.9, weight_decay=0.0001))
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', by_epoch=True, interval=1,
                    max_keep_ckpts=6, save_best='coco/bbox_mAP'),
    logger=dict(type='LoggerHook', interval=50))
visualizer = dict(vis_backends=[dict(type='LocalVisBackend')])
auto_scale_lr = dict(enable=False, base_batch_size=train_batch_size_per_gpu)
randomness = dict(seed=3407, deterministic=False)

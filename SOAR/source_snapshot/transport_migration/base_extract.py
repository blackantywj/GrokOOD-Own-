pretrained = None
text_encoder_checkpoint = '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/model_weights/vehicle_text_init.pth'
model = dict(
    type='SLIP_RS',
    backbone=dict(
        type='ConvNeXt',
        depths=[3, 3, 27, 3],
        dims=[192, 384, 768, 1536],
        pretrain=None,
        lora_r=0,
        lora_alpha=1,
        lora_dropout=0.0,
        freeze_backbone=False),
    text_encoder=dict(
        type='CLIP_Text_Encoder',
        embed_dim=512,
        context_length=77,
        vocab_size=49408,
        transformer_width=512,
        transformer_heads=8,
        transformer_layers=12,
        position='all',
        params=['q', 'k', 'v'],
        r=0,
        alpha=1,
        dropout_rate=0.0,
        checkpoint=
        '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/model_weights/vehicle_text_init.pth',
        freeze=True),
    neck=dict(
        type='FPN',
        in_channels=[192, 384, 768, 1536],
        out_channels=256,
        num_outs=5),
    rpn_head=dict(
        type='RPNHead',
        in_channels=256,
        feat_channels=256,
        anchor_generator=dict(
            type='AnchorGenerator',
            scales=[8],
            ratios=[0.5, 1.0, 2.0],
            strides=[4, 8, 16, 32, 64]),
        bbox_coder=dict(
            type='DeltaXYWHBBoxCoder',
            target_means=[0.0, 0.0, 0.0, 0.0],
            target_stds=[1.0, 1.0, 1.0, 1.0]),
        loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=True),
        loss_bbox=dict(type='L1Loss')),
    roi_head=dict(
        type='SLIP_RS_RoIHead',
        bbox_roi_extractor=dict(
            type='SingleRoIExtractor',
            roi_layer=dict(type='RoIAlign', output_size=7, sampling_ratio=0),
            out_channels=256,
            featmap_strides=[4, 8, 16, 32]),
        bbox_head=dict(
            type='SLIP_RS_FCBBoxHead',
            in_channels=256,
            fc_out_channels=1024,
            roi_feat_size=7,
            embed_dim=512,
            bbox_coder=dict(
                type='DeltaXYWHBBoxCoder',
                target_means=[0.0, 0.0, 0.0, 0.0],
                target_stds=[0.1, 0.1, 0.2, 0.2]),
            loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=True),
            loss_bbox=dict(type='L1Loss'),
            use_dosl=False,
            dosl_generic_prompt='vehicle',
            dosl_domain_prompts=['car', 'suv', 'van', 'truck', 'bus'],
            dosl_lambda_con=0.08,
            dosl_lambda_intraorth=0.1,
            dosl_con_margin=0.2,
            dosl_intraorth_margin=0.001,
            dosl_warmup_epochs=0.0,
            dosl_ramp_epochs=0.0,
            dosl_on_cls_embedding=True,
            dosl_con_mode='linear',
            dosl_legacy_cls_loss=True,
            dosl_fusion_mode='none',
            use_adaptive_vehicle=False,
            dosl_lambda_individual=0.0,
            dosl_lambda_common_cls=0.0,
            dosl_group_prompts=['car', 'van', 'truck', 'bus'],
            dosl_domain_group_map=[0, 0, 1, 2, 3],
            dosl_intraorth_mode='matched_square',
            dosl_visual_axis_path=None)),
    train_cfg=dict(
        rpn=dict(
            assigner=dict(
                type='HieAssigner',
                ignore_iof_thr=-1,
                gpu_assign_thr=1200,
                iou_calculator=dict(type='BboxDistanceMetric'),
                assign_metric='kl',
                topk=[2, 1],
                ratio=0.9),
            sampler=dict(
                type='RandomSampler',
                num=256,
                pos_fraction=0.5,
                add_gt_as_proposals=False),
            allowed_border=-1,
            pos_weight=-1,
            debug=False),
        rpn_proposal=dict(
            nms_pre=3000,
            max_per_img=3000,
            nms=dict(type='nms', iou_threshold=0.7),
            min_bbox_size=0),
        rcnn=dict(
            assigner=dict(
                type='MaxIoUAssigner',
                pos_iou_thr=0.5,
                neg_iou_thr=0.5,
                min_pos_iou=0.5,
                match_low_quality=False,
                ignore_iof_thr=0.5,
                gpu_assign_thr=1200),
            sampler=dict(
                type='RandomSampler',
                num=512,
                pos_fraction=0.25,
                add_gt_as_proposals=True),
            pos_weight=-1,
            debug=False)),
    test_cfg=dict(
        rpn=dict(
            nms_pre=3000,
            max_per_img=3000,
            nms=dict(type='nms', iou_threshold=0.7),
            min_bbox_size=0),
        rcnn=dict(
            score_thr=0.05,
            nms=dict(type='nms', iou_threshold=0.5),
            max_per_img=3000)))
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(
        type='LoadAnnotationsCustom',
        with_bbox=True,
        with_text=True,
        with_domain=True),
    dict(type='Resize', img_scale=(1024, 1024), keep_ratio=True),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(
        type='Normalize',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        to_rgb=True),
    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundleCustom'),
    dict(
        type='Collect',
        keys=['img', 'gt_bboxes', 'gt_labels', 'gt_domains', 'text_prompts'])
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotationsCustom', with_bbox=True, with_text=True),
    dict(
        type='MultiScaleFlipAug',
        img_scale=(1024, 1024),
        flip=False,
        transforms=[
            dict(type='Resize', keep_ratio=True),
            dict(type='RandomFlip'),
            dict(
                type='Normalize',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(type='Pad', size_divisor=32),
            dict(type='DefaultFormatBundleCustom'),
            dict(type='Collect', keys=['img', 'text_prompts'])
        ])
]
data = dict(
    samples_per_gpu=4,
    workers_per_gpu=4,
    train=dict(
        type='TransportDataset',
        classes=('vehicle', 'ship', 'plane'),
        ann_file=
        '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/transport_migration/assets/train.json',
        img_prefix=
        '/storage/disk1/ywj/data/transport_open_set/transport_open_set/train/images/',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(
                type='LoadAnnotationsCustom',
                with_bbox=True,
                with_text=True,
                with_domain=True),
            dict(type='Resize', img_scale=(1024, 1024), keep_ratio=True),
            dict(type='RandomFlip', flip_ratio=0.5),
            dict(
                type='Normalize',
                mean=[123.675, 116.28, 103.53],
                std=[58.395, 57.12, 57.375],
                to_rgb=True),
            dict(type='Pad', size_divisor=32),
            dict(type='DefaultFormatBundleCustom'),
            dict(
                type='Collect',
                keys=[
                    'img', 'gt_bboxes', 'gt_labels', 'gt_domains',
                    'text_prompts', 'gt_bboxes_ignore'
                ])
        ],
        text_template='{}'),
    val=dict(
        type='TransportDataset',
        classes=('vehicle', 'ship', 'plane'),
        ann_file=
        '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/transport_migration/assets/test.json',
        img_prefix=
        '/storage/disk1/ywj/data/transport_open_set/transport_open_set/test/images/',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotationsCustom', with_bbox=True, with_text=True),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(1024, 1024),
                flip=False,
                transforms=[
                    dict(type='Resize', keep_ratio=True),
                    dict(type='RandomFlip'),
                    dict(
                        type='Normalize',
                        mean=[123.675, 116.28, 103.53],
                        std=[58.395, 57.12, 57.375],
                        to_rgb=True),
                    dict(type='Pad', size_divisor=32),
                    dict(type='DefaultFormatBundleCustom'),
                    dict(type='Collect', keys=['img', 'text_prompts'])
                ])
        ],
        text_template='{}',
        test_mode=True),
    test=dict(
        type='TransportDataset',
        classes=('vehicle', 'ship', 'plane'),
        ann_file=
        '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/transport_migration/assets/test.json',
        img_prefix=
        '/storage/disk1/ywj/data/transport_open_set/transport_open_set/test/images/',
        pipeline=[
            dict(type='LoadImageFromFile'),
            dict(type='LoadAnnotationsCustom', with_bbox=True, with_text=True),
            dict(
                type='MultiScaleFlipAug',
                img_scale=(1024, 1024),
                flip=False,
                transforms=[
                    dict(type='Resize', keep_ratio=True),
                    dict(type='RandomFlip'),
                    dict(
                        type='Normalize',
                        mean=[123.675, 116.28, 103.53],
                        std=[58.395, 57.12, 57.375],
                        to_rgb=True),
                    dict(type='Pad', size_divisor=32),
                    dict(type='DefaultFormatBundleCustom'),
                    dict(type='Collect', keys=['img', 'text_prompts'])
                ])
        ],
        text_template='{}',
        test_mode=True))
optimizer = dict(type='AdamW', lr=1e-05, betas=(0.9, 0.999), weight_decay=0.05)
optimizer_config = dict(grad_clip=None)
fp16 = dict(loss_scale='dynamic')
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[8, 11])
runner = dict(type='EpochBasedRunner', max_epochs=1)
checkpoint_config = dict(interval=1, save_optimizer=False)
evaluation = dict(interval=1, metric='bbox')
log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook')])
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = '/storage/disk1/ywj/SLIP-RS/SLIP_RS_L.pth'
resume_from = None
workflow = [('train', 1)]
opencv_num_threads = 0
mp_start_method = 'fork'
work_dir = '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_pairedaxis_polyak_e1_20261019'
auto_resume = False
custom_imports = dict(
    imports=['transport_migration.model'], allow_failed_imports=False)

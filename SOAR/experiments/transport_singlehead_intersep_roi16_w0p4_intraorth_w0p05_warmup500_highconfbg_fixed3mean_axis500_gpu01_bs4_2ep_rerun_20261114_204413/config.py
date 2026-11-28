pretrained = None
text_encoder_checkpoint = '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/model_weights/vehicle_text_init.pth'
model = dict(
    type='SOAR',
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
        type='SingleHeadRoIHead',
        bbox_roi_extractor=dict(
            type='SingleRoIExtractor',
            roi_layer=dict(type='RoIAlign', output_size=7, sampling_ratio=0),
            out_channels=256,
            featmap_strides=[4, 8, 16, 32]),
        bbox_head=dict(
            type='AllFineWithinMajorBBoxHead',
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
            use_dosl=True,
            dosl_generic_prompt='transport object',
            dosl_domain_prompts=[
                'car', 'bus', 'camping_car', 'Cargo Truck', 'dump truck',
                'pickup', 'small-vehicle', 'Trailer', 'Truck Tractor', 'van',
                'bargePontoon', 'bulkCarrier', 'Car_carrier', 'Container_Ship',
                'Dock', 'dredgerReclamation', 'dredging', 'Engineering_Ship',
                'Fishing_Vessel', 'Hovercraft', 'Large_sail_ship',
                'Liquid_Cargo_Ship', 'lpg', 'Merchant', 'offshore',
                'oreCarrier', 'passenger', 'RoRo', 'serviceCraft',
                'Small_leisure_craft', 'small_Ro-Ro_ferry', 'tiny_boat',
                'tiny_ship', 'Tugboat', 'yacht', 'Auxiliary Ships',
                'Sanantonio AS', 'Ticonderoga', 'other Commander', 'Nimitz',
                'other Aircraft carrier', 'Arleigh Burke DD', 'Asagiri DD',
                'Atago DD', 'Hatsuyuki DD', 'Hyuga DDH', 'other Destroyer',
                'Perry FF', 'Frigate', 'Austin LL', 'LHA LL', 'LSD_41 LL',
                'Wasp LL', 'LL', 'other Warship', 'patrolForce', 'Submarine',
                'Test ship', 'A220', 'A321', 'A330', 'A350', 'ARJ21',
                'Boeing737', 'Boeing747', 'Boeing777', 'Boeing787', 'B-1',
                'B-1B', 'B-2', 'B-52', 'C-130', 'C-135', 'C-17', 'C-21', 'C-5',
                'E-3', 'E-8', 'F-15', 'F-16', 'F-22', 'FA-18', 'KC-10',
                'KC-135', 'P-3C', 'SU-24', 'SU-34', 'SU-35', 'TU-22', 'TU-95',
                'U-2', 'other-airplane'
            ],
            dosl_lambda_con=0.0,
            dosl_lambda_intraorth=0.05,
            intraorth_warmup_steps=500,
            dosl_con_margin=0.2,
            dosl_intraorth_margin=0.001,
            dosl_warmup_epochs=0.0,
            dosl_ramp_epochs=0.0,
            dosl_on_cls_embedding=True,
            dosl_con_mode='linear',
            dosl_legacy_cls_loss=False,
            dosl_fusion_mode='none',
            use_adaptive_vehicle=False,
            dosl_lambda_individual=0.0,
            dosl_lambda_common_cls=0.0,
            dosl_group_prompts=[
                'car', 'bus', 'camping_car', 'Cargo Truck', 'dump truck',
                'pickup', 'small-vehicle', 'Trailer', 'Truck Tractor', 'van',
                'bargePontoon', 'bulkCarrier', 'Car_carrier', 'Container_Ship',
                'Dock', 'dredgerReclamation', 'dredging', 'Engineering_Ship',
                'Fishing_Vessel', 'Hovercraft', 'Large_sail_ship',
                'Liquid_Cargo_Ship', 'lpg', 'Merchant', 'offshore',
                'oreCarrier', 'passenger', 'RoRo', 'serviceCraft',
                'Small_leisure_craft', 'small_Ro-Ro_ferry', 'tiny_boat',
                'tiny_ship', 'Tugboat', 'yacht', 'Auxiliary Ships',
                'Sanantonio AS', 'Ticonderoga', 'other Commander', 'Nimitz',
                'other Aircraft carrier', 'Arleigh Burke DD', 'Asagiri DD',
                'Atago DD', 'Hatsuyuki DD', 'Hyuga DDH', 'other Destroyer',
                'Perry FF', 'Frigate', 'Austin LL', 'LHA LL', 'LSD_41 LL',
                'Wasp LL', 'LL', 'other Warship', 'patrolForce', 'Submarine',
                'Test ship', 'A220', 'A321', 'A330', 'A350', 'ARJ21',
                'Boeing737', 'Boeing747', 'Boeing777', 'Boeing787', 'B-1',
                'B-1B', 'B-2', 'B-52', 'C-130', 'C-135', 'C-17', 'C-21', 'C-5',
                'E-3', 'E-8', 'F-15', 'F-16', 'F-22', 'FA-18', 'KC-10',
                'KC-135', 'P-3C', 'SU-24', 'SU-34', 'SU-35', 'TU-22', 'TU-95',
                'U-2', 'other-airplane'
            ],
            dosl_domain_group_map=[
                0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17,
                18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
                34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
                50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
                66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81,
                82, 83, 84, 85, 86, 87, 88, 89, 90, 91
            ],
            dosl_intraorth_mode='instance_topquality_frozenvisualaxis_margin',
            dosl_visual_axis_path=
            '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_singlehead_bhcl_roi16_w0p4_ort_w0p05_warmup500_highconfbg_fixed3mean_axis500_gpu01_bs4_2ep_rerun_20261114_204413/single_head_transport_axis.pth',
            class_axis_path=
            '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_singlehead_bhcl_roi16_w0p4_ort_w0p05_warmup500_highconfbg_fixed3mean_axis500_gpu01_bs4_2ep_rerun_20261114_204413/class_visual_axes.pth',
            dosl_intraorth_local_gradient_protection=False,
            dosl_intraorth_use_class_prototypes=False,
            dosl_intraorth_proto_weight=0.25,
            dosl_intraorth_finepair_subsuper_mean=True)),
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
            max_per_img=3000)),
    extra_roi_heads=[],
    domain_counts=[92],
    roi_contrastive_mode='intersep_major_prototype',
    roi_contrastive_weight=0.4,
    roi_contrastive_temperature=0.1,
    ablation='sibling_ignore_no_query_balance',
    auxiliary_chunk=32,
    roi_contrastive_balance_power=1.0,
    domain_mapping_path=
    '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_singlehead_bhcl_roi16_w0p4_ort_w0p05_warmup500_highconfbg_fixed3mean_axis500_gpu01_bs4_2ep_rerun_20261114_204413/domain_mapping.json'
)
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
        '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/transport_migration/assets/test5_seed3407.json',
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
        '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/transport_migration/assets/test5_seed3407.json',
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
runner = dict(type='EpochBasedRunner', max_epochs=2)
checkpoint_config = None
evaluation = dict(interval=1000, by_epoch=False, metric='bbox')
log_config = dict(interval=50, hooks=[dict(type='TextLoggerHook')])
dist_params = dict(backend='gloo')
log_level = 'INFO'
load_from = '/storage/disk1/ywj/SLIP-RS/SLIP_RS_L.pth'
resume_from = None
workflow = [('train', 1)]
opencv_num_threads = 0
mp_start_method = 'fork'
work_dir = '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_singlehead_bhcl_roi16_w0p4_ort_w0p05_warmup500_highconfbg_fixed3mean_axis500_gpu01_bs4_2ep_rerun_20261114_204413'
auto_resume = False
custom_imports = dict(
    imports=[
        'transport_migration.model', 'transport_migration.hook',
        'transport_migration.full_train_axes',
        'transport_migration.roi_contrastive', 'intersep_ablation',
        'sibling_ignore_no_query', 'ddp_ablation_audit', 'dual_domain_intersep',
        'soar', 'singlehead_axis_hook',
        'singlehead_class_axis_hook', 'allfine_withinmajor'
    ],
    allow_failed_imports=False)
custom_hooks = [
    dict(type='SetEpochInfoHook'),
    dict(
        type='TransportPolyakAverageHook',
        start_iter=500,
        priority='ABOVE_NORMAL'),
    dict(type='RoIContrastiveStepHook', priority='VERY_HIGH'),
    dict(
        type='SingleHeadClassAxisRefreshHook',
        hard_cache=
        '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_singlehead_ort_w0p05_knownfine_classhardbg_p0p5_bgmargin_nms_fixed3mean_axis500_gpu01_bs4_2ep_20261112_213158/hard_background_cache',
        cache=
        '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_baseline_ort_fulltrain_axes_test5_20261019/all_train_axes',
        config=
        '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_singlehead_bhcl_roi16_w0p4_ort_w0p05_warmup500_highconfbg_fixed3mean_axis500_gpu01_bs4_2ep_rerun_20261114_204413/config.py',
        axis_path=
        '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_singlehead_bhcl_roi16_w0p4_ort_w0p05_warmup500_highconfbg_fixed3mean_axis500_gpu01_bs4_2ep_rerun_20261114_204413/class_visual_axes.pth',
        refresh_iter=500,
        priority='LOWEST'),
    dict(type='DDPAblationAuditHook', priority='LOWEST')
]
transport_periodic_eval = True
transport_subset_audit = '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/transport_migration/assets/test5_seed3407_audit.json'
gpu_ids = range(0, 2)
find_unused_parameters = True

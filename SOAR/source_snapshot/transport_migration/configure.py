import copy,json
from pathlib import Path
from mmcv import Config
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent
DATA=Path('/storage/disk1/ywj/data/transport_open_set/transport_open_set')
SOURCE=REPO/'work_dirs/sliprs_l_vehicle_freight_pairedaxis_polyak_e1_20261009/slip-rs_convnext-l_vehicle_freight_pairedaxis_polyak_e1_20261009.py'
def main():
    cfg=Config.fromfile(str(SOURCE))
    cfg.load_from=str(REPO.parent/'SLIP_RS_L.pth')
    cfg.model.text_encoder.checkpoint=str(REPO/'model_weights/vehicle_text_init.pth')
    cfg.text_encoder_checkpoint=cfg.model.text_encoder.checkpoint
    for key in ('dataset','dataset_test','_ood_test_ann','gpu_ids','custom_hooks','custom_imports'):
        cfg.pop(key,None)
    for split,target in [('train','train'),('val','test'),('test','test')]:
        cfg.data[split].update(type='TransportDataset',classes=('vehicle','ship','plane'),ann_file=str(ROOT/'assets'/f'{target}.json'),img_prefix=str(DATA/target/'images')+'/')
        for step in cfg.data[split].pipeline:
            if step.type=='Collect' and split=='train':
                step['keys'].append('gt_bboxes_ignore')
    # A shared RPN sees every coarse GT; other-major GT are ignored in each
    # binary RCNN branch instead of accidentally becoming background.
    cfg.model.train_cfg.rcnn.assigner.ignore_iof_thr=0.5
    cfg.data.samples_per_gpu=4
    cfg.data.workers_per_gpu=4
    cfg.log_config.interval=50
    # MMCV's TextLoggerHook writes both text and JSON logs.
    cfg.log_config.hooks=[dict(type='TextLoggerHook')]
    cfg.work_dir=str(REPO/'work_dirs/transport_pairedaxis_polyak_eval1000_20261019')
    cfg.checkpoint_config=None
    cfg.evaluation=dict(interval=1000,by_epoch=False,metric='bbox')
    cfg.transport_periodic_eval=True
    cfg.custom_imports=dict(imports=['transport_migration.model','transport_migration.hook'],allow_failed_imports=False)
    base=copy.deepcopy(cfg)
    base.model.roi_head.bbox_head.update(type='SLIP_RS_FCBBoxHead',use_dosl=False,dosl_intraorth_mode='matched_square',dosl_visual_axis_path=None)
    base.model.roi_head.bbox_head.pop('private_group_basis_path')
    base.custom_imports=dict(imports=['transport_migration.model'],allow_failed_imports=False)
    base.dump(str(ROOT/'base_extract.py'))
    groups=json.loads((ROOT/'assets/fine_groups.json').read_text())
    roi=[]
    for name in ('vehicle','ship','plane'):
        h=copy.deepcopy(cfg.model.roi_head)
        prompts=[c['name'] for c in groups[name]]
        h.bbox_head.update(type='TransportEvenHead',dosl_generic_prompt=name,
            dosl_domain_prompts=prompts,dosl_group_prompts=prompts,
            dosl_domain_group_map=list(range(len(prompts))),
            dosl_visual_axis_path=str(ROOT/'assets'/f'{name}_axis.pth'),
            private_group_basis_path=str(ROOT/'assets'/f'{name}_basis.json'))
        roi.append(h)
    cfg.model.type='TransportSLIP'
    cfg.model.roi_head=roi[0]
    cfg.model.extra_roi_heads=roi[1:]
    cfg.model.domain_counts=[len(groups[n]) for n in ('vehicle','ship','plane')]
    cfg.custom_hooks=[dict(type='SetEpochInfoHook'),
        dict(type='TransportPolyakAverageHook',start_iter=500,priority='ABOVE_NORMAL'),
        dict(type='TransportPairedAxisHook',manifest=str(ROOT/'assets/anchor_manifest.json'),
             config=str(ROOT/'train.py'),refresh_iter=500,priority='LOWEST')]
    cfg.dump(str(ROOT/'train.py'))
if __name__=='__main__':main()

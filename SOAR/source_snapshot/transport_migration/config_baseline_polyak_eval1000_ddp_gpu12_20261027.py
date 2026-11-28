"""Repeat the 20261019_223824 baseline with two GPUs and four images each."""
_base_ = '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_baseline_polyak_eval1000_gpu5_test5_20261019/baseline.py'

work_dir = '/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_baseline_polyak_eval1000_ddp_gpu12_test5_20261027'
data = dict(samples_per_gpu=4, workers_per_gpu=4)
find_unused_parameters = True
custom_imports = dict(
    imports=['transport_migration.model', 'transport_migration.periodic_eval_ddp'],
    allow_failed_imports=False)

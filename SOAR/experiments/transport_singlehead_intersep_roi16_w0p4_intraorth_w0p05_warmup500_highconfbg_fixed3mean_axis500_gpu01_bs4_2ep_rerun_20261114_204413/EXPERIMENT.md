# From-scratch rerun

Original experiment: /storage/disk1/ywj/SLIP-RS/mmdetection_sliprs/work_dirs/transport_singlehead_bhcl_roi16_w0p4_ort_w0p05_warmup500_highconfbg_fixed3mean_axis500_gpu01_bs4_2ep_20261114_073108

Physical GPUs: 0,1. All model, loss, schedule, data and evaluation settings retained exactly. Original SLIP_RS_L.pth initialization; no checkpoint resume. Source code and initial assets verified byte-for-byte.

CUDA recovered; rerun launched and both ranks verified from original initialization. See launch_verification.json and train.log.

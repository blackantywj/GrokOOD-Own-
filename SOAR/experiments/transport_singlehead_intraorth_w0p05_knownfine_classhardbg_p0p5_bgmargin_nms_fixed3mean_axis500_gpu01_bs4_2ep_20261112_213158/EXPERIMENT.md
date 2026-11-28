# High-confidence class hard backgrounds, fixed3 IntraOrth

Source experiment: `transport_singlehead_intraorth_w0p05_knownfine_classhardbg_fixed3mean_axis500_gpu01_bs4_2ep_20261112_072034`.

Keep source detector code and normalization, IntraOrth0.05, no gradient protection, fixed superclass denominator3, seed3407, batch4 per GPU, 2epochs, full-training image-balanced positive projection RMS scale policy, and one paired axis rotation at step500. Start from `SLIP_RS_L.pth`, not a trained checkpoint.

Mine all training images with the original FP32 detector. Exclude proposals overlapping any annotation. For each coarse class, require class logit>=0 (sigmoid>=0.5) and class logit strictly greater than background logit. Apply class-specific NMS with IoU0.5, then keep at most16 in descending class-score order. Never fill from ineligible candidates. A candidate may qualify for multiple coarse classes. Original foreground prototypes are reused bit-for-bit. Within-image background mean and then equal mean across images WITH qualified backgrounds define each background prototype. No eligible ROI means no contribution for that image/class.

New class axes and full-training projection RMS values are built from these backgrounds. Step500 uses the matching new background boxes, with foreground/background each half the alignment weight. Scales stay frozen thereafter. No firstbatch scale or detection-loss changes.

The complete RPN pool must be re-mined: the previous top16-only cache cannot guarantee filtering/NMS-before-cap semantics. Workers on physical GPUs0,1 write `hard_background_cache/progress_rank*.json`; `hard_background_pipeline.json` records durable pipeline status. The supervisor automatically finalizes prototypes, validates all selected boxes and scales, reruns fixed3 tests, launches DDP training, and evaluates best/final Seen/Unseen.

Validation: `highconfidence_background_tests.json`, `hard_background_tests.json`, `preflight/fixed3_tests.json`, `hard_background_smoke/completed_rank0.json`, and `preparation_audit.json`.

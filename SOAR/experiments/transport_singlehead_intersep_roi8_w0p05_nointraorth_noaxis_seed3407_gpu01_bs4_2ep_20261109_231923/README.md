Single-head baseline + InterSep only, weight 0.05, ROI8.

Uses the shared detector, initialization, data, seed 3407, batch 4/GPU, 2 epochs, FP16, Polyak and evaluation schedule from baseline_config.py. DoSL/IntraOrth and visual-axis loading/refresh remain disabled. InterSep follows the supplied ROI8 reference: temperature 0.1, grouped sampling, reference balance power 1, no query balance, sibling-ignore for known fine labels, no projection forward or prototype use, 500-step ramp, rank-local keys. The same shared embedding is used for all three superclass query groups.

Queue waits for the predecessor pipeline (training and best/final evaluation) to complete and GPUs 0,1 to be idle. Automatic best/final matched evaluation follows training.

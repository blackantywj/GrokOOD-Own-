# No-IntraOrth, no-axis baseline

DoSL disabled, IntraOrth weight zero, visual-axis path removed, axis-refresh hook removed. Inert IntraOrth mode reset to matched_square to remove the constructor requirement for a frozen visual axis. Detection loss remains dosl_legacy_cls_loss=False. Seed 3407, GPUs 0/1, batch 8, 2 epochs, original foundation initialization with no resume. Automatic best/final Polyak matched evaluation.

"""Fresh train-only empirical banks before training and after inherited warmup."""
from contextlib import contextmanager
import json
from pathlib import Path
import numpy as np
import torch
from mmcv import Config
from mmcv.runner import HOOKS
import train_with_detector_error_probe as original
from probe_multimodal_private_prototypes import unit, image_group_bank


def capture_mixture_components(head, roi, texts, rois):
    if torch.is_grad_enabled() or head.training or not head._mixture_bypass:
        raise RuntimeError('Bank collection requires read-only factual inference')
    records = []
    def observe(module, inputs, output):
        records.append(dict(private_raw=head._mixture_private.clone(),
                            common_raw=head._common.detach().clone(), factual=output.detach().clone()))
    handle = head.fc_cls.register_forward_hook(observe)
    try:
        logits, bbox = head.forward_test(roi, texts, rois)
    finally:
        handle.remove()
    assert len(records) == 2
    for key in records[0]:
        torch.testing.assert_close(records[0][key], records[1][key], atol=0, rtol=0)
    f = records[0]['factual']; t = texts / texts.norm(dim=1, keepdim=True).clamp_min(1e-6)
    expected = head.logit_scale.exp() * (f / f.norm(dim=1, keepdim=True).clamp_min(1e-6)) @ t.T
    torch.testing.assert_close(expected, logits, atol=0, rtol=0)
    result = {key:value.cpu().numpy().copy() for key,value in records[0].items()}
    result.update(logits=logits.float().cpu().numpy().copy(), bbox_delta=bbox.float().cpu().numpy().copy())
    return result


@contextmanager
def factual_capture(head):
    saved, bypass = original.capture_components, head._mixture_bypass
    original.capture_components = capture_mixture_components
    head._mixture_bypass = True
    try:
        yield
    finally:
        original.capture_components = saved
        head._mixture_bypass = bypass
        head._mixture_private = None


@HOOKS.register_module()
class MixturePrototypeBankHook(original.DetectorErrorObservationHook):
    @torch.no_grad()
    def install(self, runner, phase):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        head = model.roi_head.bbox_head
        with factual_capture(head):
            path, data, rows = super().collect(runner, phase)
        u = np.asarray(data['task_basis'], dtype=float); p = np.asarray(data['private_raw'], dtype=float)
        x = unit(p - (p @ u) @ u.T)
        status = data['status'][:, 0]; positive = status == 0; negative = np.isin(status, [1, 2])
        fg = image_group_bank(x[positive], data['image_id'][positive], data['matched_group'][positive, 0])
        bg = image_group_bank(x[negative], data['image_id'][negative])
        device = next(head.parameters()).device
        for name, values, dtype in (
            ('mixture_fg', fg['vectors'], torch.float32), ('mixture_bg', bg['vectors'], torch.float32),
            ('mixture_fg_ids', fg['images'], torch.long), ('mixture_fg_groups', fg['groups'], torch.long),
            ('mixture_bg_ids', bg['images'], torch.long)):
            setattr(head, name, torch.as_tensor(values, device=device, dtype=dtype))
        head.mixture_revision.add_(1)
        report = dict(phase=phase, revision=int(head.mixture_revision), images=len(rows),
            gt=len(data['gt_group']), detections=len(status), positive=int(positive.sum()),
            negative=int(negative.sum()), foreground_prototypes=len(fg['images']),
            background_prototypes=len(bg['images']), groups=np.unique(fg['groups']).tolist(),
            cache=str(path), state_rng_restored_before_bank_install=True,
            original_nms_exact=True, residual_bypassed_for_bank=True, model_weights_changed=False)
        (Path(runner.work_dir) / (phase + '_mixture_bank.json')).write_text(json.dumps(report, indent=2))
        runner.logger.info('MIXTURE_PROTOTYPE_BANK %s', json.dumps(report))

    def before_run(self, runner):
        warmups = [h.warmup_iters for h in runner.hooks if getattr(h, 'warmup', None) is not None]
        assert warmups == [500], warmups
        self.refresh_iter = 500
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        cfg = Config.fromfile(self.source_config)
        ann = json.loads(Path(cfg.data.train.ann_file).read_text())
        model.roi_head.bbox_head._mixture_image_lookup = {
            str((Path(cfg.data.train.img_prefix) / image['file_name']).resolve()): int(image['id'])
            for image in ann['images']}
        self.install(runner, 'initial')

    def after_train_iter(self, runner):
        if runner.iter + 1 == self.refresh_iter:
            self.install(runner, 'warmup_end')

    def after_run(self, runner):
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        assert int(model.roi_head.bbox_head.mixture_revision) == 2

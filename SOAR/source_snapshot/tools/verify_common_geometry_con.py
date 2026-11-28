"""CPU-only evidence audit; never loads images, predictions, or a GPU model."""
import argparse
import contextlib
import hashlib
import inspect
import io
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import torch
import CLIP.clip as clip
from torch import nn
from torch.nn import functional as F
from mmcv import Config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
from test_ood450_loo_source_groups import SourceGroupsFixture
from mmdet.models.SLIP_RS.slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead
from mmdet.models.SLIP_RS.slip_rs import SLIP_RS
from mmdet.models.SLIP_RS.slip_rs_source_groups import SLIPRSSourceGroups
from mmdet.models.SLIP_RS.clip_text_encoder import CLIP_Text_Encoder
from mmdet.models.SLIP_RS.prototype_common_geometry_head import SourceGroupCommonGeometryBBoxHead

CONFIGS = {
    'van_S': 'slip-rs_convnext-l_vehicle_loo_van_s_polyak_e1_20261009.py',
    'best28': 'slip-rs_convnext-l_vehicle_freight_protoevenreadout_polyak_e1_20260927.py',
}
FLAGS = ('use_dosl', 'dosl_con_mode', 'dosl_lambda_con', 'dosl_generic_prompt',
         'dosl_con_margin', 'dosl_intraorth_mode', 'dosl_warmup_epochs', 'dosl_ramp_epochs',
         'dosl_on_cls_embedding', 'dosl_con_on_individual', 'dosl_detach_input',
         'dosl_gradient_scale', 'dosl_detach_cls_for_dosl', 'use_object_style_aux',
         'dosl_style_intraorth_only', 'dosl_use_gt_rois', 'use_visual_three_branch',
         'dosl_lambda_group_risk_con')


def config_evidence():
    defaults = inspect.signature(SLIP_RS_FCBBoxHead.__init__).parameters
    result = {}
    for name, filename in CONFIGS.items():
        cfg = Config.fromfile(str(ROOT / 'sliprs_configs' / filename))
        head = cfg.model.roi_head.bbox_head
        result[name] = dict(config=filename,
            flags={key: head.get(key, defaults[key].default) for key in FLAGS},
            main_vehicle_prompt=cfg.data.train.text_template.format(cfg.data.train.classes[0]),
            main_prompt_bank=['vehicle', 'background'],
            con_prompt_bank=[head.dosl_generic_prompt] + [
                p for p in head.dosl_group_prompts if name != 'van_S' or p != 'van'
            ] + ['background'])
    return result


def tiny_head_evidence(candidate=False):
    fixture = SourceGroupsFixture()
    fixture.setUp()
    try:
        fixture.arguments.update(dosl_con_mode='linear', dosl_warmup_epochs=0.,
                                 dosl_ramp_epochs=0., dosl_lambda_common_cls=0.,
                                 dosl_lambda_individual=0.)
        if candidate:
            torch.manual_seed(3407)
            head = SourceGroupCommonGeometryBBoxHead(**fixture.arguments,
                group_ids=(0, 2, 3), group_means=fixture.means_rank2,
                basis=fixture.private_basis_rank2, task_basis=fixture.task_basis)
        else:
            head = fixture.source_head()
        with torch.no_grad():
            head.private_task_readout.normal_(std=.05)
        x = torch.randn(8, 1, 1, 1, requires_grad=True)
        out = head(x, fixture.text, fixture.rois)
        labels = [torch.tensor([0, 0, 1, 1])] * 2
        anchors = fixture.anchors()
        losses = head.loss_dosl(out[2], out[0], labels,
            [torch.tensor([0, 1])] * 2,
            [torch.tensor([0, 3]), torch.tensor([4, 0])], anchors,
            pos_iou_list=[torch.tensor([.95, .90])] * 2, intraorth_embedding_list=out[3])
        positive = torch.cat([z[lab == 0] for z, lab in zip(out[2], labels)])
        cosines = F.normalize(positive.float(), dim=-1, eps=1e-6) @ F.normalize(
            anchors['generic'], dim=0, eps=1e-6)
        expected = .08 * (1 - cosines).mean()
        actual = losses['loss_dosl_con']
        names = ['common_shared_fcs.0.weight', 'common_fc_cls.weight',
                 'shared_fcs.0.weight', 'fc_cls.weight', 'private_task_readout',
                 'logit_scale', 'fc_reg.weight']
        if candidate:
            names.append('common_geometry_weight')
        params = dict(head.named_parameters())
        grads = torch.autograd.grad(actual, [params[n] for n in names] + [x],
                                    retain_graph=True, allow_unused=True)
        gradient_norms = {name: None if grad is None else float(grad.norm())
                          for name, grad in zip(names + ['roi_input'], grads)}
        # Independently compare derivatives at the actual returned observations.
        obs_actual = torch.autograd.grad(actual, out[2], retain_graph=True)
        obs_expected = torch.autograd.grad(expected, out[2], retain_graph=True)
        derivative_error = max(float((a-b).abs().max())
                               for a, b in zip(obs_actual, obs_expected))
        return dict(actual=float(actual.detach()), formula=float(expected.detach()),
            absolute_error=float((actual-expected).abs().detach()),
            observation_gradient_max_error=derivative_error,
            actual_mean_cosine=float(cosines.mean().detach()),
            implied_mean_cosine=1-float(actual.detach())/.08,
            gradient_norms=gradient_norms,
            note='Synthetic source-head CPU fixture, nonzero private readout; not trained image features.')
    finally:
        fixture.doCleanups()


def text_target_evidence():
    """Actual frozen text module, constructor checkpoint then load_from overwrite."""
    cfg = Config.fromfile(str(ROOT / 'sliprs_configs' / CONFIGS['van_S']))
    options = dict(cfg.model.text_encoder)
    options.pop('type')
    with contextlib.redirect_stdout(io.StringIO()):
        encoder = CLIP_Text_Encoder(**options).cpu()
    with torch.no_grad():
        constructor_vehicle = F.normalize(encoder(clip.tokenize(
            ['vehicle', 'background'])).float(), dim=-1)[0].clone()
    checkpoint = torch.load(cfg.load_from, map_location='cpu', mmap=True, weights_only=False)
    state = checkpoint.get('state_dict', checkpoint)
    prefix = 'text_encoder.'
    text_state = {key[len(prefix):]: value for key, value in state.items()
                  if key.startswith(prefix)}
    loaded = encoder.load_state_dict(text_state, strict=False)
    assert not loaded.missing_keys, loaded.missing_keys
    assert all('w_lora_' in key for key in loaded.unexpected_keys), loaded.unexpected_keys
    encoder.eval()
    fixture = SourceGroupsFixture()
    fixture.setUp()
    try:
        shell = SLIPRSSourceGroups.__new__(SLIPRSSourceGroups)
        nn.Module.__init__(shell)
        shell.text_encoder = encoder
        shell.roi_head = SimpleNamespace(bbox_head=fixture.source_head())
        shell._dosl_text_anchor_cache = {}
        with torch.no_grad():
            main = F.normalize(shell.extract_text_embedding([[['vehicle']]],
                device='cpu')[0].float(), dim=-1)[0]
            source = shell.extract_dosl_text_anchors(device='cpu')['generic']
            full = SLIP_RS.extract_dosl_text_anchors(shell, device='cpu')['generic']
        def compare(value):
            return dict(cosine=float(main @ value), max_abs_difference=float((main-value).abs().max()),
                        exact_equal=bool(torch.equal(main, value)),
                        close_at_1e_6=bool(torch.allclose(main, value, atol=1e-6, rtol=1e-6)))
        return dict(source_bank_vs_main=compare(source), full_bank_vs_main=compare(full),
            constructor_only_vs_post_load_main=compare(constructor_vehicle),
            constructor_checkpoint=options['checkpoint'], load_from=cfg.load_from,
            matched_text_parameter_keys=len(text_state)-len(loaded.unexpected_keys),
            ignored_checkpoint_lora_keys=len(loaded.unexpected_keys),
            all_text_parameters_frozen=not any(p.requires_grad for p in encoder.parameters()),
            main_target_origin='Actual SLIP_RS.extract_text_embedding; no text_features_for_classes buffer in this implementation.',
            con_cache_order='SLIP_RS.__init__ creates empty cache; runner.load_checkpoint precedes first forward, then source CON extractor fills cache.',
            checkpoint_classifier_logit_scale=float(state['roi_head.bbox_head.logit_scale']),
            checkpoint_classifier_alpha=float(state['roi_head.bbox_head.logit_scale'].exp()),
            note='CPU FP32 numerical reproduction with actual loaded text weights. Historical CUDA/AMP target tensors were not exported; exact bitwise identity there is not asserted.')
    finally:
        fixture.doCleanups()


def parse_log(path, coefficient=.08):
    rows = []
    expression = re.compile(r'Epoch \[(\d+)\]\[(\d+)/(\d+)\].*?loss_dosl_con: ([\d.eE+-]+)')
    for line in Path(path).read_text().splitlines():
        match = expression.search(line)
        if match:
            epoch, iteration, total, value = match.groups()
            loss = float(value)
            rows.append(dict(epoch=int(epoch), iteration=int(iteration), total_iterations=int(total),
                             loss_dosl_con=loss, implied_window_mean_cosine=1-loss/coefficient))
    if not rows:
        raise ValueError(f'No formal training windows in {path}')
    values = [r['implied_window_mean_cosine'] for r in rows]
    return dict(path=str(path), sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        windows=len(rows), first=rows[0], last=rows[-1],
        implied_cosine_min=min(values), implied_cosine_max=max(values),
        note='Rounded TextLogger interval/window means, not individual RoI/GT or held-out feature measurements. Assumes nonempty-positive batches; no per-batch counts exported.')


def run_audit():
    torch.set_num_threads(1)
    log_paths = {
        'van_S': ROOT/'work_dirs/ood450_loo_20261009/van_S/launcher.log',
        'van_candidate': ROOT/'work_dirs/ood450_common_geometry_20261009/van/launcher.log',
        'best28': ROOT/'work_dirs/sliprs_l_vehicle_freight_protoevenreadout_polyak_e1_20260927/launcher.log',
    }
    return dict(configs=config_evidence(), tiny_source=tiny_head_evidence(),
        tiny_candidate=tiny_head_evidence(candidate=True), text_targets=text_target_evidence(),
        training_log_windows={name:parse_log(path) for name,path in log_paths.items()},
        interpretation=dict(formula='loss_CON = 0.08 × mean_positive_RoI(1 − cos(composed_z, generic_vehicle_text))',
            value_0_078_implies_mean_cosine=.025, raw_con_logged=False,
            raw_con_derivable='loss_dosl_con / 0.08 (scale=1)', saturation_established=False,
            unavailable=['Historical CUDA/AMP exact CON-vs-classifier target tensors',
                'Held-out trained latent cosine or per-known-group training cosine',
                'Causal attribution of AP/FP changes to a specific loss or representation component']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-prefix', type=Path)
    args = parser.parse_args()
    report = run_audit()
    encoded = json.dumps(report, indent=2, allow_nan=False)
    if args.output_prefix:
        path = args.output_prefix.with_suffix('.json')
        with path.open('x') as stream:
            stream.write(encoded+'\n')
    print(encoded)


if __name__ == '__main__':
    main()

"""Fail closed on an unintended change to the saved 0.419 protocol."""
import argparse
import hashlib
import json
from pathlib import Path

from mmcv import Config


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'work_dirs/sliprs_l_vehicle_allstages_con008_nointraorth_fulltest_e1_strictdet/slip-rs_convnext-l_vehicle_allstages_con008_nointraorth_fulltest_e1_strictdet.py'
ALLOWED = {
    'work_dir', 'model.roi_head.bbox_head.dosl_use_dmg_masks',
    'model.roi_head.bbox_head.dosl_intraorth_mode',
    'model.roi_head.bbox_head.dosl_lambda_intraorth',
    'model.roi_head.bbox_head.dosl_dmg_inference_mode',
}


def differences(a, b, prefix=''):
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for key in sorted(set(a) | set(b)):
            path = f'{prefix}.{key}' if prefix else key
            if key not in a or key not in b:
                out.append(dict(path=path, reference=a.get(key), candidate=b.get(key)))
            else:
                out.extend(differences(a[key], b[key], path))
        return out
    return [] if a == b else [dict(path=prefix, reference=a, candidate=b)]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('candidate')
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    reference = Config.fromfile(str(REFERENCE), import_custom_modules=False)._cfg_dict.to_dict()
    candidate = Config.fromfile(args.candidate, import_custom_modules=False)._cfg_dict.to_dict()
    diff = differences(reference, candidate)
    unexpected = [d for d in diff if d['path'] not in ALLOWED]
    head = candidate['model']['roi_head']['bbox_head']
    task_network = head['type'] in ('SLIP_RS_DMGTaskBBoxHead', 'SLIP_RS_DMGSampledTaskBBoxHead')
    if task_network:
        unexpected = [d for d in unexpected if d['path'] not in
                      ('custom_imports', 'model.roi_head.bbox_head.type')]
    assert not unexpected, f'Unexpected protocol differences: {unexpected}'
    assert head['dosl_lambda_con'] == 0.08
    assert head['dosl_lambda_intraorth'] in (0.0, 0.05)
    assert head['dosl_dmg_inference_mode'] == ('ensemble_domains' if task_network else 'shared')
    if task_network:
        assert head['dosl_lambda_intraorth'] == 0.05, 'User requires IntraOrth explicitly ON'
    assert candidate['model']['backbone']['lora_r'] == 0
    assert candidate['model']['backbone']['trainable_stages'] == [0, 1, 2, 3]
    assert candidate['model']['text_encoder']['freeze']
    assert candidate['checkpoint_config'] is None
    paths = {
        'reference_config': str(REFERENCE), 'candidate_config': args.candidate,
        'train_annotation': candidate['data']['train']['ann_file'],
        'validation_annotation': candidate['data']['val']['ann_file'],
        'test_annotation': candidate['data']['test']['ann_file'],
        'initial_checkpoint': candidate['load_from'],
        'text_checkpoint': candidate['model']['text_encoder']['checkpoint'],
        'bbox_head_source': str(ROOT / 'mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py'),
    }
    if task_network:
        paths['task_head_source'] = str(ROOT / 'mmdet/models/SLIP_RS/slip_rs_dmg_task_head.py')
    if head['type'] == 'SLIP_RS_DMGSampledTaskBBoxHead':
        paths['sampled_task_head_source'] = str(ROOT / 'mmdet/models/SLIP_RS/slip_rs_dmg_sampled_task_head.py')
    report = dict(
        status='PASS', differences=diff,
        required_launch=dict(seed=3407, deterministic=True,
                             CUBLAS_WORKSPACE_CONFIG=':4096:8'),
        note='Frozen text r=2 is intentionally preserved from the historical 0.419; no trainable LoRA.',
        auxiliary_task_weight=0.0 if task_network else head['dosl_lambda_con'],
        auxiliary_task_note=('Main classification is evaluated once on source subnetworks; no extra classification term.'
                             if task_network else 'Extra task is a method change; do not attribute all gains to IntraOrth.'),
        artifacts={name: dict(path=path, sha256=digest(path)) for name, path in paths.items()})
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(status='PASS', differences=diff, report=str(report_path)), indent=2))


if __name__ == '__main__':
    main()

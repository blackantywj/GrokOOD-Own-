"""Audit, smoke, then one fixed epoch with candidate and stage observations.

This launcher refuses CPU fallback. It does not tune on evaluation labels.
Re-running a blocked preflight is allowed; an existing training log is not.
"""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / 'sliprs_configs/slip-rs_convnext-l_vehicle_freight_protoevenreadout_polyak_e1_20260927.py'


def differences(a, b, prefix=''):
    found = []
    for key in sorted(set(a) | set(b)):
        x, y = a.get(key), b.get(key)
        name = f'{prefix}.{key}'
        if isinstance(x, dict) and isinstance(y, dict):
            found.extend(differences(x, y, name))
        elif x != y:
            found.append(dict(path=name, reference=x, method=y))
    return found


def run_observed_training(config):
    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.runner import HOOKS, Hook

    @HOOKS.register_module()
    class CandidateObservationHook(Hook):
        def before_run(self, runner):
            self.directory = Path(runner.work_dir) / 'candidate_observations'
            self.directory.mkdir(exist_ok=True)
            self.train_index = self.eval_index = 0
            self.step_count = 0
            self.handle = runner.optimizer.register_step_post_hook(self.record_step)

            def observer(phase, meta, payload):
                if phase == 'train':
                    index = self.train_index
                    self.train_index += 1
                    # First ten batches, then one batch per 100 iterations.
                    if runner.iter >= 10 and runner.iter % 100:
                        return
                else:
                    index = self.eval_index
                    self.eval_index += 1
                dest = self.directory / f'{phase}_{index:06d}.npz'
                with dest.open('xb') as stream:
                    np.savez_compressed(stream, **{
                        key: value.detach().cpu().numpy()
                        for key, value in payload.items()})
                record = dict(phase=phase, iteration=int(runner.iter),
                    filename=str(meta.get('ori_filename', meta.get('filename', ''))),
                    shape=list(meta['img_shape']),
                    scale_factor=np.asarray(meta['scale_factor']).tolist(),
                    flip=bool(meta.get('flip', False)),
                    coordinates='resized' if phase == 'train' else 'original',
                    file=dest.name)
                with (self.directory / 'index.jsonl').open('a') as stream:
                    stream.write(json.dumps(record) + '\n')

            runner.model.module.roi_head.competition_observer = observer

        def record_step(self, *_args, **_kwargs):
            self.step_count += 1

        def after_train_iter(self, runner):
            record = dict(iteration=int(runner.iter), optimizer_steps=self.step_count,
                          **runner.outputs['log_vars'])
            record['amp_scales'] = [float(h.loss_scaler.get_scale())
                for h in runner.hooks if hasattr(h, 'loss_scaler')
                and hasattr(h.loss_scaler, 'get_scale')]
            record['peak_gpu_memory_bytes'] = torch.cuda.max_memory_allocated()
            with (self.directory / 'iterations.jsonl').open('a') as stream:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
            runner.model.module.roi_head._competition_train_loss = None

        def after_run(self, runner):
            runner.model.module.roi_head.competition_observer = None
            self.handle.remove()

    cfg = Config.fromfile(str(config))
    cfg.custom_hooks.append(dict(type='CandidateObservationHook', priority='LOWEST'))
    snapshot = Path(cfg.work_dir) / 'observed_training_config.py'
    cfg.dump(str(snapshot))
    sys.argv = ['tools/train_with_stage_export.py', str(snapshot),
                '--seed', '3407', '--deterministic', '--gpu-id', '0']
    from train_with_stage_export import main
    main()


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--training-child', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = Path(args.config).resolve()
    if args.training_child:
        run_observed_training(config)
        return
    import torch
    from mmcv import Config
    reference, method = [Config.fromfile(str(p)) for p in (REFERENCE, config)]
    delta = differences(reference._cfg_dict.to_dict(), method._cfg_dict.to_dict())
    assert {v['path'] for v in delta} == {
        '.work_dir', '.custom_imports.imports', '.model.roi_head.type'}, delta
    custom_imports = method.custom_imports.imports
    assert custom_imports == [
        'mmdet.models.SLIP_RS.prototype_even_readout_head',
        'mmdet.models.SLIP_RS.candidate_competition_roi_head']
    head = method.model.roi_head.bbox_head
    assert (head.dosl_lambda_con, head.dosl_lambda_intraorth) == (.08, .10)
    assert head.dosl_intraorth_mode == 'instance_topquality_frozenvisualaxis_margin'
    assert method.model.backbone.lora_r == 0 and not method.model.backbone.freeze_backbone
    assert method.model.text_encoder.freeze and method.model.text_encoder.r == 0
    assert method.data.samples_per_gpu == 4 and method.runner.max_epochs == 1
    assert method.checkpoint_config is None and method.optimizer_config.grad_clip is None
    output = Path(method.work_dir)
    output.mkdir(parents=True, exist_ok=True)
    if list(output.glob('*.log.json')) or (output / 'training_launcher.log').exists():
        raise RuntimeError('Existing experiment; refusing to overwrite or silently retrain')
    nvml = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
    audit = dict(status='preflight', time=datetime.now().astimezone().isoformat(),
        differences=delta, seed=3407, deterministic=True,
        cuda_available=torch.cuda.is_available(), nvml_exit=nvml.returncode,
        nvml_output=nvml.stdout + nvml.stderr, historical_reference_ap=.4397617553258449,
        historical_freight_ap=.13104917266128568,
        annotation=method.data.train.ann_file, checkpoint=method.load_from)
    paths = [config, REFERENCE, Path(__file__),
        ROOT / 'tools/smoke_candidate_competition.py',
        ROOT / 'mmdet/models/SLIP_RS/candidate_competition.py',
        ROOT / 'mmdet/models/SLIP_RS/candidate_competition_roi_head.py',
        ROOT / 'mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py',
        ROOT / 'mmdet/models/SLIP_RS/slip_rs_roi_head.py',
        Path(method.data.train.ann_file), Path(method.data.val.ann_file)]
    audit['hashes'] = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    audit_path = output / 'competition_protocol_audit.json'
    def record(status):
        audit['status'] = status
        audit_path.write_text(json.dumps(audit, indent=2))
    record('preflight')
    if not audit['cuda_available']:
        record('blocked_cuda')
        raise SystemExit('CUDA unavailable; no smoke iterations or training updates executed. ' + str(audit_path))
    env = dict(os.environ, PYTHONPATH=str(ROOT), CUDA_VISIBLE_DEVICES='0',
        OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    try:
        record('smoke_running')
        smoke = output / 'smoke'
        smoke.mkdir(exist_ok=True)
        with (smoke / 'launcher.log').open('w') as stream:
            subprocess.run([sys.executable, '-u', 'tools/smoke_candidate_competition.py',
                str(config), '--work-dir', str(smoke)], env=env, stdout=stream,
                stderr=subprocess.STDOUT, check=True)
        assert json.loads((smoke / 'smoke_results.json').read_text())['status'] == 'passed'
        record('training')
        with (output / 'training_launcher.log').open('x') as stream:
            subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                str(config), '--training-child'], env=env, stdout=stream,
                stderr=subprocess.STDOUT, check=True)
        audit['evaluation'] = json.loads((output / 'validation_export.json').read_text())
        record('completed')
    except BaseException:
        record('failed_' + audit['status'])
        raise


if __name__ == '__main__':
    main()

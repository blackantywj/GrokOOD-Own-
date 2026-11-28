"""Prepare, smoke-check or run one coarse task on transport_open_set."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys


def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    parser = argparse.ArgumentParser()
    parser.add_argument('--work-root', required=True, type=Path)
    parser.add_argument('--task', choices=['vehicle', 'ship', 'plane'], required=True)
    parser.add_argument('--stage', choices=['config', 'artifacts', 'smoke-artifacts', 'smoke', 'train'], required=True)
    parser.add_argument('--output-dir', type=Path,
                        help='Fresh output directory, e.g. for a smoke retry')
    args = parser.parse_args()
    from transport_pairedaxis import ROOT, make_config, build_artifacts, dump_config
    os.chdir(ROOT)
    work = args.work_root.resolve()
    smoke = args.stage.startswith('smoke')
    artifacts = work / args.task / ('smoke_artifacts' if smoke else 'artifacts')
    output = (args.output_dir.resolve() if args.output_dir else
              work / args.task / ('smoke' if smoke else 'train'))
    if (args.stage in ('smoke', 'train') and
            ((output / 'smoke_passed.json').exists() or
             list(output.glob('*.log.json')))):
        raise FileExistsError('Use a fresh output directory: ' + str(output))
    cfg = make_config(work, args.task, artifacts, output)
    if args.stage == 'config':
        return
    if args.stage in ('artifacts', 'smoke-artifacts'):
        build_artifacts(cfg, artifacts, smoke)
        return
    audit = json.loads((artifacts / 'artifact_audit.json').read_text())
    if audit['smoke'] != smoke:
        raise ValueError('Do not use smoke artifacts for formal training')
    import transport_runtime
    # MMCV 1.x passes integer devices to the private PyTorch stream helper;
    # PyTorch 2.9 expects torch.device. Scope compatibility to this launcher.
    import torch
    import mmcv.parallel._functions as mmcv_parallel
    from torch.nn.parallel._functions import _get_stream
    mmcv_parallel._get_stream = lambda device: _get_stream(
        torch.device('cuda', device) if isinstance(device, int) else device)
    if smoke:
        cfg.custom_hooks[-1]['smoke'] = True
        cfg.custom_hooks.append(dict(type='TransportSmokeHook', priority='LOWEST'))
        cfg.log_config.interval = 1
        cfg.checkpoint_config = None
        # Deterministic fine-labelled subset includes every training group.
        from transport_pairedaxis import annotations, choose_images
        images, rows = annotations(cfg)
        wanted = set(choose_images(images, rows, 128, len(cfg.model.roi_head.bbox_head.dosl_group_prompts)))
        data = json.loads(Path(cfg.data.train.ann_file).read_text())
        data['images'] = [i for i in data['images'] if i['id'] in wanted]
        data['annotations'] = [a for a in data['annotations'] if a['image_id'] in wanted]
        subset = output / 'smoke_train.json'
        subset.write_text(json.dumps(data, separators=(',', ':')))
        cfg.data.train.ann_file = str(subset)
    dump_config(cfg, output / 'config.py')
    sys.argv = ['tools/train.py', str(output / 'config.py'), '--seed', '3407', '--deterministic', '--gpu-id', '0']
    if smoke:
        sys.argv.append('--no-validate')
    try:
        runpy.run_path(str(ROOT / 'tools/train.py'), run_name='__main__')
    except transport_runtime.TransportSmokeComplete:
        if not smoke:
            raise
        print('TRANSPORT SMOKE PASSED', flush=True)


if __name__ == '__main__':
    main()

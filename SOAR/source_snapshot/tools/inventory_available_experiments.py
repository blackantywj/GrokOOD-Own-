"""Census of available evaluation logs, without changing any experiment."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from mmcv import Config


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol(directory):
    files = sorted(directory.glob('slip*.py'))
    if len(files) != 1:
        return dict(available=False, reason='Expected one archived config', candidates=[str(p) for p in files])
    path = files[0]
    try:
        cfg = Config.fromfile(str(path))
        head = cfg.model.get('roi_head', {}).get('bbox_head', {})
        return dict(available=True, config=str(path), config_sha256=digest(path),
            train_annotation=cfg.data.train.get('ann_file'), test_annotation=cfg.data.val.get('ann_file'),
            head_type=head.get('type'), con=head.get('dosl_lambda_con'), intraorth=head.get('dosl_lambda_intraorth'),
            intraorth_mode=head.get('dosl_intraorth_mode'),
            teacher={k:v for k,v in head.items() if 'teacher' in k and 'lambda' in k},
            polyak=any('Polyak' in h.get('type', '') for h in cfg.get('custom_hooks', [])),
            batch=cfg.data.get('samples_per_gpu'), runner=dict(cfg.get('runner', {})),
            optimizer=dict(cfg.get('optimizer', {})), lr_config=dict(cfg.get('lr_config', {})),
            load_from=cfg.get('load_from'), backbone=dict(cfg.model.get('backbone', {})))
    except Exception as exc:
        return dict(available=False, config=str(path), reason=repr(exc))


def collect(root):
    records=[]; protocols={}; errors=[]
    for path in sorted((root/'work_dirs').rglob('*.log.json')):
        for line_number, line in enumerate(path.read_text().splitlines(), 1):
            if '"bbox_mAP"' not in line:
                continue
            try:
                row=json.loads(line)
            except ValueError as exc:
                errors.append(dict(path=str(path),line=line_number,error=repr(exc)))
                continue
            if 'bbox_mAP' not in row:
                continue
            directory=path.parent
            if str(directory) not in protocols:
                protocols[str(directory)]=protocol(directory)
            audit_path=directory/'protocol_audit.json'
            audit=json.loads(audit_path.read_text()) if audit_path.exists() else {}
            records.append(dict(work_dir=str(directory),name=directory.name,log=str(path),
                log_sha256=digest(path),line=line_number,epoch=row.get('epoch'),
                ap1500_logged=row['bbox_mAP'],ap50=row.get('bbox_mAP_50'),
                ap75=row.get('bbox_mAP_75'),copypaste=row.get('bbox_mAP_copypaste'),
                audit_status=audit.get('status','not recorded here'),raw_evaluation=row))
    return records,protocols,errors


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-prefix',type=Path)
    args=parser.parse_args();root=Path(__file__).resolve().parents[1];now=datetime.now().astimezone()
    prefix=(args.output_prefix or root/'dataset_stats'/('experiment_inventory_'+now.strftime('%Y%m%d_%H%M%S'))).resolve()
    assert not prefix.with_suffix('.json').exists() and not prefix.with_suffix('.md').exists()
    records,protocols,errors=collect(root)
    payload=dict(date=now.isoformat(),command=' '.join(sys.argv),root=str(root),
        scope='All available work_dirs/**/*.log.json evaluation rows; deleted/external logs excluded',
        metric_caveat='AP1500 applies to the current RS vehicle evaluator; check other datasets separately. AP100 copypaste is retained, not substituted.',
        records=records,protocols=protocols,parse_errors=errors,source_sha256=digest(Path(__file__)))
    prefix.parent.mkdir(parents=True,exist_ok=True)
    prefix.with_suffix('.json').write_text(json.dumps(payload,indent=2))
    lines=['# Available experiment evidence inventory','',
        'Date: '+payload['date'],'Root: '+str(root),'Command: '+payload['command'],
        'Scope: '+payload['scope'],payload['metric_caveat'],'',
        f'Evaluation rows: {len(records)}; directories: {len(protocols)}; parse errors: {len(errors)}.',
        'An evaluation row does not prove the entire launcher succeeded. Config presence is not a completed experiment. Different datasets, CON/IntraOrth, teachers, LoRA/freeze states and averaging are not one comparable ranking. Full original records, annotation paths and hashes are in JSON.','',
        '| Work directory | Epoch | bbox_mAP | AP50 | AP75 | CON | IntraOrth | Polyak | Audit |',
        '|---|---:|---:|---:|---:|---:|---:|---|---|']
    for r in records:
        p=protocols[r['work_dir']]
        lines.append(f'| {r["name"]} | {r["epoch"]} | {r["ap1500_logged"]:.3f} | {r["ap50"]} | {r["ap75"]} | {p.get("con")} | {p.get("intraorth")} | {p.get("polyak")} | {r["audit_status"]} |')
    lines += ['','Full optimizer/LR, annotation and initialization metadata are retained per archived config. No model, dataset or evaluation setting was changed by this inventory.','']
    prefix.with_suffix('.md').write_text('\n'.join(lines))
    print(json.dumps(dict(report=str(prefix.with_suffix('.md')),json=str(prefix.with_suffix('.json')),
        evaluations=len(records),directories=len(protocols),parse_errors=len(errors),
        protocol_unavailable=sum(not p['available'] for p in protocols.values())),indent=2))
    for r in records:
        if not r['name'].startswith('sliprs_l_vehicle_freight_proto'):
            print(json.dumps({k:r[k] for k in ('name','epoch','ap1500_logged','ap50','ap75')}))


if __name__=='__main__':
    main()

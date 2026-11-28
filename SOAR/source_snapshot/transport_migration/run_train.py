"""Keep prediction artifacts and run group-aware evaluation after training."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import importlib.util,json,pickle,runpy,sys,traceback
from pathlib import Path
from mmcv import Config
from transport_migration.model import TransportDataset
from transport_migration.evaluate import evaluate
from transport_migration.compat import install

def main():
    install()
    spec=importlib.util.spec_from_file_location('mmdet_tools_train',Path(__file__).resolve().parent.parent/'tools/train.py')
    train_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(train_module)
    args=train_module.parse_args()
    config=Config.fromfile(sys.argv[1])
    if args.cfg_options:
        config.merge_from_dict(args.cfg_options)
    if args.work_dir:
        config.work_dir=args.work_dir
    work=Path(config.work_dir);work.mkdir(parents=True,exist_ok=True)
    periodic = config.get('transport_periodic_eval', False)
    if periodic:
        from transport_migration.periodic_eval import install as install_periodic
        install_periodic()
    def export(dataset,results,*args,**kwargs):
        path=work/'test_predictions.pkl'
        with path.open('wb') as f:pickle.dump(results,f,protocol=pickle.HIGHEST_PROTOCOL)
        (work/'prediction_manifest.json').write_text(json.dumps(dict(annotation=dataset.ann_file,image_ids=dataset.img_ids,classes=list(dataset.CLASSES))))
        report=evaluate(results,dataset.ann_file,work/'metrics.json')
        return {group+'_AP':values['macro'].get('AP',0.) for group,values in report['groups'].items()}
    TransportDataset.evaluate=export
    sys.argv[0]='tools/train.py'
    try:
        runpy.run_path('tools/train.py',run_name='__main__')
    except BaseException:
        (work/'failed.json').write_text(json.dumps(dict(status='failed',error=traceback.format_exc()),indent=2))
        raise
    if not args.no_validate:
        if periodic:
            with (work/'test_predictions.pkl').open('rb') as stream:
                predictions=pickle.load(stream)
            manifest=json.loads((work/'prediction_manifest.json').read_text())
            evaluate(predictions,manifest['annotation'],work/'metrics.json')
        required=(['best.pth','best.json','evaluation_history.jsonl'] if periodic
                  else ['epoch_1.pth'])+['test_predictions.pkl','metrics.json']
        if any(getattr(h, 'type', None) == 'TransportPairedAxisHook'
               for h in config.get('custom_hooks', [])):
            required.append('paired_transport_refresh.json')
        for name in required:
            if not (work/name).is_file():
                raise RuntimeError('Missing final artifact: '+name)
        (work/'completed.json').write_text(json.dumps(dict(status='completed',metrics=str(work/'metrics.json')),indent=2))
if __name__=='__main__':main()

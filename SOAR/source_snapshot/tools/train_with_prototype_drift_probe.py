"""Observation-only reference training: fixed train RoIs before/after Polyak.

No prototype is changed in training. Final axes are descriptive train-only
measurements with image-disjoint LOSO checks, never used for test inference.
"""
from contextlib import contextmanager
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from mmcv.runner import HOOKS, Hook


def model_digest(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@contextmanager
def preserved_observation(model):
    """Restore lazy bbox-head preparation, buffers, module modes and all RNGs."""
    head = model.roi_head.bbox_head
    modes = {m:m.training for m in model.modules()}
    head_state = {k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    buffers = {k:v.detach().cpu().clone() for k,v in model.named_buffers()}
    transient = {k:copy.copy(getattr(head,k)) for k in
                 ('_common','_intraorth_common','_intraorth_observation','_dual_stats') if hasattr(head,k)}
    py, np_state = random.getstate(), np.random.get_state()
    before = model_digest(model)
    devices = sorted({p.device.index for p in model.parameters() if p.is_cuda})
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            model.eval()
            try:
                yield
            finally:
                head.load_state_dict(head_state, strict=True)
                for name, value in model.named_buffers():
                    value.copy_(buffers[name])
                for name, value in transient.items():
                    setattr(head,name,value)
    finally:
        for module, flag in modes.items():
            module.training = flag
        random.setstate(py)
        np.random.set_state(np_state)
    if model_digest(model) != before:
        raise RuntimeError('Observer mutated model parameters or buffers')


def normalized(x):
    x = np.asarray(x, dtype=np.float64)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def factual_embedding(captures, texts, logit_scale, scores):
    """Validate the two historical fc_cls calls against actual detector logits.

    The first call is the individual detection embedding; the second is the
    historical common path. In best28 both receive identical inputs and both
    include the already-registered composition hook. Refuse other heads or
    extra logit readouts instead of silently observing the wrong feature.
    Keep native device/dtype for the check, including the caller's AMP mode.
    """
    assert len(captures)==2, 'Expected individual and historical common calls'
    x=captures[0]
    assert torch.equal(x,captures[1]), 'Repeated fc_cls outputs differ'
    unit=x/x.norm(dim=1,keepdim=True).clamp_min(1e-6)
    text_unit=texts/texts.norm(dim=1,keepdim=True).clamp_min(1e-6)
    reconstructed=logit_scale*unit@text_unit.T
    assert torch.allclose(reconstructed,scores,atol=1e-4,rtol=1e-4), (
        'Captured feature does not reproduce factual logits',
        float((reconstructed-scores).abs().max()))
    return F.normalize(x.detach().float().cpu(),dim=-1,eps=1e-6)


def prototype_axis(p,n,groups,pi,ni):
    from probe_loso_prototype_evidence import balanced_weights
    wp,wn = balanced_weights(groups,pi,ni)
    pos = normalized(np.average(p,axis=0,weights=wp))
    neg = normalized(np.average(n,axis=0,weights=wn))
    raw = pos-neg
    if np.linalg.norm(raw) < 1e-8:
        raise ValueError('Degenerate visual prototype axis')
    return normalized(raw),pos,neg


def drift_analysis(initial, final):
    from probe_loso_prototype_evidence import split_images
    from probe_private_background_evidence import group_comparison
    for key in ('groups','positive_image_ids','negative_image_ids'):
        np.testing.assert_array_equal(initial[key],final[key])
    g,pi,ni = [initial[k] for k in ('groups','positive_image_ids','negative_image_ids')]
    p0,n0,p1,n1 = [normalized(v) for v in
                  (initial['positives'],initial['negatives'],final['positives'],final['negatives'])]
    old = normalized(initial['offline_axis'])
    np.testing.assert_array_equal(initial['offline_axis'],final['offline_axis'])
    a0,fg0,bg0 = prototype_axis(p0,n0,g,pi,ni)
    a1,fg1,bg1 = prototype_axis(p1,n1,g,pi,ni)
    summary = dict(offline_initial_sample_axis_cos=float(old@a0),
        offline_final_sample_axis_cos=float(old@a1), sample_axis_before_after_cos=float(a0@a1),
        foreground_prototype_cos=float(fg0@fg1), background_prototype_cos=float(bg0@bg1),
        mean_positive_feature_cos=float(np.mean(np.sum(p0*p1,axis=1))),
        mean_negative_feature_cos=float(np.mean(np.sum(n0*n1,axis=1))))
    comparisons = {}
    for name,ps,ns in (
        ('initial_offline_axis',p0@old,n0@old),('final_offline_axis',p1@old,n1@old),
        ('final_initial_sample_axis',p1@a0,n1@a0),('final_updated_sample_axis',p1@a1,n1@a1),
        ('initial_vehicle_logit',initial['positive_logits'][:,0],initial['negative_logits'][:,0]),
        ('final_vehicle_logit',final['positive_logits'][:,0],final['negative_logits'][:,0])):
        comparisons[name] = group_comparison(ps,ns,g,pi,ni)
    folds = {}
    for query in np.unique(g):
        sp,sn,qp,qn = split_images(g,pi,ni,int(query))
        a,b,c = prototype_axis(p0[sp],n0[sn],g[sp],pi[sp],ni[sn])
        new,b,c = prototype_axis(p1[sp],n1[sn],g[sp],pi[sp],ni[sn])
        measurements = {}
        for name,axis in (('initial_support_axis',a),('updated_support_axis',new),('offline_axis',old)):
            measurements[name] = group_comparison(p1[qp]@axis,n1[qn]@axis,g[qp],pi[qp],ni[qn])[int(query)]
        folds[int(query)] = dict(support_images=int(len(np.unique(pi[sp]))),support_gt=int(sp.sum()),
            query_images=int(len(np.unique(pi[qp]))),query_gt=int(qp.sum()),
            support_axis_before_after_cos=float(a@new),measurements=measurements)
    return dict(drift=summary,descriptive_group_auc=comparisons,loso_folds=folds)


@HOOKS.register_module()
class PrototypeDriftObservationHook(Hook):
    def __init__(self, source_config, selection_report, diagnostic_images=512):
        self.source_config = source_config
        self.selection_report = selection_report
        self.diagnostic_images = diagnostic_images
        self.box_bank = {}
        self.initial = None

    def collect(self,runner,phase):
        import mmcv
        from mmcv import Config
        from mmdet.core import bbox2roi, bbox_overlaps
        from build_hard_negative_visual_axis import load_coco_boxes, resize_norm_pad, select_hard_background
        cfg = Config.fromfile(self.source_config)
        selection = json.loads(Path(self.selection_report).read_text())
        assert selection['split']=='train only' and selection['annotation']==cfg.data.train.ann_file
        images, anns = load_coco_boxes(cfg.data.train.ann_file)
        wanted = selection['image_ids'][:self.diagnostic_images]
        lookup = {i['id']:i for i in images}
        model = runner.model.module if hasattr(runner.model,'module') else runner.model
        head = model.roi_head.bbox_head
        device = next(model.parameters()).device
        result = {k:[] for k in ('positives','negatives','positive_logits','negative_logits',
                                 'groups','positive_image_ids','negative_image_ids')}
        rng_before = torch.random.get_rng_state().clone()
        with preserved_observation(model), torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
            # Existing runtime normalized prompts avoid precision-dependent
            # re-preparation; on initialization mimic training's AMP text call.
            if bool(head.dual_ready):
                texts = head.dual_texts.detach().clone()
            else:
                with torch.autocast(device_type=device.type,enabled=device.type=='cuda'):
                    texts = model.extract_text_embedding(['vehicle'],device,False)
            capture = []
            handle = head.fc_cls.register_forward_hook(lambda m,i,o:capture.append(o.detach().clone()))
            try:
                for step,image_id in enumerate(wanted,1):
                    info, rows = lookup[image_id],anns[image_id]
                    if any(r[4] not in range(5) for r in rows):
                        raise ValueError('Invalid training GT domain')
                    img = mmcv.imread(str(Path(cfg.data.train.img_prefix)/info['file_name']))
                    if img is None:
                        raise FileNotFoundError(info['file_name'])
                    image,scale,resized,padded = resize_norm_pad(img,cfg)
                    boxes = torch.tensor([r[:4] for r in rows],device=device)*scale
                    meta = dict(img_shape=(*resized,3),pad_shape=(*padded,3),ori_shape=img.shape,
                                scale_factor=np.array([scale]*4,dtype=np.float32),flip=False)
                    feats = model.extract_feat(image.to(device))
                    if phase=='initial':
                        negatives,_ = select_hard_background(model,feats,meta,boxes,None,
                            SimpleNamespace(score_mode='rpn-objectness',bg_iou_thr=0.,hard_background_per_image=16),device)
                        self.box_bank[image_id] = negatives.detach().cpu().clone()
                    else:
                        negatives = self.box_bank[image_id].to(device)
                    assert len(negatives) and float(bbox_overlaps(negatives,boxes).max())==0.
                    rois = bbox2roi([torch.cat((boxes,negatives))])
                    ext = model.roi_head.bbox_roi_extractor
                    roi = ext(feats[:ext.num_inputs],rois)
                    capture.clear()
                    scores,_ = head.forward_test(roi,texts,rois)
                    values = factual_embedding(capture,texts,head.logit_scale.exp(),scores).numpy()
                    logits = scores.detach().float().cpu().numpy()
                    assert np.isfinite(values).all() and np.isfinite(logits).all()
                    count = len(boxes)
                    for k,v in (('positives',values[:count]),('negatives',values[count:]),
                                ('positive_logits',logits[:count]),('negative_logits',logits[count:])):
                        result[k].append(v)
                    result['groups'].extend([0,0,1,2,3][r[4]] for r in rows)
                    result['positive_image_ids'].extend([image_id]*count)
                    result['negative_image_ids'].extend([image_id]*len(negatives))
                    if step%32==0 or step==len(wanted):
                        runner.logger.info('PROTOTYPE_DRIFT_OBSERVATION %s %d/%d',phase,step,len(wanted))
            finally:
                handle.remove()
            result['offline_axis'] = head.frozen_visual_task_axis.detach().cpu().numpy().copy()
        assert torch.equal(rng_before,torch.random.get_rng_state())
        for key in result:
            if key=='offline_axis':
                continue
            result[key] = np.concatenate(result[key]) if key in (
                'positives','negatives','positive_logits','negative_logits') else np.array(result[key])
        np.savez_compressed(Path(runner.work_dir)/(phase+'_prototype_features.npz'),**result)
        return result

    def before_run(self,runner):
        self.initial = self.collect(runner,'initial')

    def after_train_iter(self,runner):
        if runner.iter != 0:
            return
        root = Path(__file__).resolve().parents[1]
        expected = json.loads((root/'work_dirs/sliprs_l_vehicle_freight_protosplit_pair_20260926/smoke/smoke_results.json').read_text())['records'][0]
        keys = ('loss_rpn_cls','loss_rpn_bbox','loss_cls','loss_bbox','loss_dosl_con','loss_dosl_intraorth',
                'intraorth_support_margin_scale','intraorth_support_pair_count')
        delta = {k:float(runner.outputs['log_vars'][k])-expected[k] for k in keys}
        assert all(abs(v)<1e-5 for v in delta.values()),delta
        (Path(runner.work_dir)/'observer_first_batch_parity.json').write_text(json.dumps(delta,indent=2))

    def after_run(self,runner):
        averages = [h for h in runner.hooks if type(h).__name__=='WarmupPolyakAverageHook']
        assert len(averages)==1 and averages[0].count==988 and averages[0]._original is not None
        final = self.collect(runner,'polyak_final')
        result = drift_analysis(self.initial,final)
        self.write_report(runner,result)
        self.initial = None
        self.box_bank.clear()

    def write_report(self,runner,result):
        from mmcv import Config
        cfg=Config.fromfile(self.source_config)
        now=datetime.now().astimezone()
        root=Path(__file__).resolve().parents[1]
        base=root/'dataset_stats'/('atr_umod_prototype_drift_'+now.strftime('%Y%m%d_%H%M%S'))
        counts={int(g):dict(gt=int((self.initial['groups']==g).sum()),
            images=len(np.unique(self.initial['positive_image_ids'][self.initial['groups']==g]))) for g in np.unique(self.initial['groups'])}
        payload=dict(date=now.isoformat(),command=' '.join(sys.argv),split='train only',
            dataset_root=cfg.data.train.img_prefix,annotation=cfg.data.train.ann_file,
            images=self.diagnostic_images,gt=len(self.initial['positives']),backgrounds=len(self.initial['negatives']),
            counts=counts,work_dir=str(runner.work_dir),polyak_count=988,results=result,
            protocol='Same512 train images, GT RoIs and INITIAL-model top16 IoU-zero RPN background boxes '
            'reused after training. CUDA AMP both observations, outputs accumulated in FP32/FP64; runtime prompt embeddings retained. '
            'Model state hash, lazy head state, RNG and training modes restored after each observation. '
            'FG groups then images then RoIs balanced; negatives image-balanced. '
            'LOSO fitting excludes ALL query-containing images. Full-sample axes are descriptive, '
            'not held-out. The offline axis used the whole training set so its LOSO score is a reference '
            'with query-label exposure, not a held-out fit. Model itself was fine-tuned on all seen groups: '
            'LOSO tests AXIS fitting only, not unseen detector training. No test fitting or axis replacement.')
        base.with_suffix('.json').write_text(json.dumps(payload,indent=2))
        names={0:'car',1:'van',2:'truck',3:'bus'}
        lines=['# Training prototype drift under unchanged best28','',
            'Date: '+payload['date'],'Dataset: '+payload['dataset_root'],'Annotation: '+payload['annotation'],
            'Split: train only','Command: '+payload['command'],payload['protocol'],'',
            f'Images: {payload["images"]}; GT: {payload["gt"]}; background RoIs: {payload["backgrounds"]}.','',
            '| Group | GT (% of sample) | Images |','|---|---:|---:|']
        lines += [f'| {names[g]} | {c["gt"]} ({c["gt"]/payload["gt"]:.2%}) | {c["images"]} |' for g,c in counts.items()]
        lines += ['','## Feature/axis cosines','']+[f'- {k}: {v:.6f}' for k,v in result['drift'].items()]
        lines += ['','## Per-group image-balanced AUC','',
            '| Group | Initial old axis | Final old axis | Final initial sample axis | Final updated sample axis | Final detector logit |',
            '|---|---:|---:|---:|---:|---:|']
        keys=['initial_offline_axis','final_offline_axis','final_initial_sample_axis','final_updated_sample_axis','final_vehicle_logit']
        for g in counts:
            lines.append('| '+names[g]+' | '+' | '.join(f'{result["descriptive_group_auc"][k][g]["image_balanced_auc"]:.6f}' for k in keys)+' |')
        lines += ['','## Image-disjoint query-group axis fit','',
            '| Query | Support images/GT | Initial support axis AUC | Updated support axis AUC |','|---|---:|---:|---:|']
        for g,v in result['loso_folds'].items():
            m=v['measurements']
            lines.append(f'| {names[g]} | {v["support_images"]}/{v["support_gt"]} | '
                f'{m["initial_support_axis"]["image_balanced_auc"]:.6f} | {m["updated_support_axis"]["image_balanced_auc"]:.6f} |')
        lines += ['','Conclusion: compare old/new axes on identical final features and boxes. '
            'A drifted direction alone does not establish worse discrimination. '
            'Updated-axis gains must survive query-image exclusion before motivating adaptation. '
            'AUC here is not AP or an estimated AP gain; GT crops and fixed old negatives are easier '
            'than the full final proposal distribution.','']
        base.with_suffix('.md').write_text('\n'.join(lines))
        (Path(runner.work_dir)/'prototype_drift_report.json').write_text(json.dumps(dict(report=str(base.with_suffix('.md')),json=str(base.with_suffix('.json')))))


def main():
    sys.modules.setdefault('train_with_prototype_drift_probe',sys.modules[__name__])
    from train_with_stage_export import main as train
    train()


if __name__=='__main__':
    main()

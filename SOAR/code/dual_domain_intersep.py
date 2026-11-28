"""Identity-route InterSep original domains to both InterSep and IntraOrth."""
import json
from pathlib import Path
import torch
import torch.distributed as dist
from mmcv.runner import HOOKS, Hook
from mmdet.models.builder import DETECTORS
from transport_migration.model import TransportSLIP
from sibling_ignore_no_query import SiblingIgnoreNoQueryTransportSLIP


@DETECTORS.register_module()
class DualDomainInterSepTransportSLIP(SiblingIgnoreNoQueryTransportSLIP):
    def __init__(self, domain_mapping_path, **kwargs):
        super().__init__(**kwargs)
        self.domain_mapping_path = str(domain_mapping_path)
        record = json.loads(Path(domain_mapping_path).read_text())
        assert record['all_annotation_pairs_verified'] and record['detection_gt_identical']
        # Plain immutable integer tables do not change detector state or its RNG.
        self._intraorth_domain_tables = []
        for major in range(1, 4):
            mapping = {int(k):int(v) for k,v in record['mapping'][str(major)].items()}
            assert mapping[-1] == -1
            table = [-999] * (max(mapping) + 2)
            for source, target in mapping.items(): table[source+1] = target
            self._intraorth_domain_tables.append(tuple(table))
        self._domain_route_audit = None

    def intraorth_domains_from_original(self, labels, domains):
        assert domains is not None and len(labels) == len(domains)
        mapped = []
        for major, fine in zip(labels, domains):
            assert major.shape == fine.shape and fine.ndim == 1
            assert bool(((major >= 0) & (major < 3)).all())
            assert bool((fine >= -1).all())
            target = torch.full_like(fine, -999)
            for c, values in enumerate(self._intraorth_domain_tables):
                mask = major == c
                if not bool(mask.any()): continue
                table = fine.new_tensor(values)
                index = fine[mask] + 1
                assert bool((index < len(values)).all())
                target[mask] = table[index]
            assert bool((target >= -1).all()), 'Unverified original domain encountered'
            mapped.append(target)
        return mapped

    def roi_head_loss(self, x, img_metas, proposal_list, gt_bboxes, gt_labels,
                      text_prompts, gt_bboxes_ignore, gt_domains=None, **kwargs):
        intraorth_domains = self.intraorth_domains_from_original(gt_labels, gt_domains)
        losses = TransportSLIP.roi_head_loss(
            self, x, img_metas, proposal_list, gt_bboxes, gt_labels,
            text_prompts, gt_bboxes_ignore, gt_domains=intraorth_domains, **kwargs)
        # Exactly the reference InterSep RNG isolation and original ROI16 method.
        device = x[0].device
        devices = [device.index or 0] if device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(93407 + self.contrastive_step)
            losses.update(self._contrastive_losses(
                x, img_metas, gt_bboxes, gt_labels, gt_domains))
        step = self.contrastive_step + 1
        if step in (1, 10, 50) or step % 100 == 0:
            original = torch.cat(gt_domains)
            filtered = torch.cat(intraorth_domains)
            self._domain_route_audit = dict(
                iter=step, total_gt=int(original.numel()),
                intersep_known=int((original >= 0).sum()),
                intraorth_known=int((filtered >= 0).sum()),
                domains_different=int((original != filtered).sum()),
                known_to_unknown=int(((original >= 0) & (filtered < 0)).sum()),
                independent_tensor_storage=all(a.numel()==0 or a.data_ptr()!=b.data_ptr()
                                              for a,b in zip(gt_domains,intraorth_domains)),
                intersep_uses_original=True, intraorth_uses_filtered=False, intraorth_uses_intersep_labels=True)
        return losses


@HOOKS.register_module()
class DualDomainRoutingAuditHook(Hook):
    def before_run(self, runner):
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.work = Path(runner.work_dir)
        model = runner.model.module if hasattr(runner.model, 'module') else runner.model
        assert type(model).__name__ == 'DualDomainInterSepTransportSLIP'
        assert model.roi_contrastive_weight == .05
        assert model.ablation == 'sibling_ignore_no_query_balance'
        for roi in model.branches:
            h=roi.bbox_head
            assert h.use_dosl and h.dosl_lambda_intraorth == .05 and h.dosl_lambda_con == 0
            assert h.dosl_intraorth_local_gradient_protection and not h.dosl_intraorth_use_class_prototypes
        (self.work/f'dual_domain_startup_rank{self.rank}.json').write_text(json.dumps(dict(
            model_type=type(model).__name__, mapping=model.domain_mapping_path,
            intersep_weight=.05,intraorth_weight=.05,intersep_cap=16,
            annotation=json.loads(Path(model.domain_mapping_path).read_text())['intersep_annotation']),indent=2))

    def after_train_iter(self, runner):
        model = runner.model.module if hasattr(runner.model,'module') else runner.model
        record = model._domain_route_audit
        step = runner.iter+1
        if record is None or record['iter'] != step: return
        assert record['independent_tensor_storage']
        assert record['domains_different'] == 0 and record['known_to_unknown'] == 0
        assert record['intersep_known'] == record['intraorth_known']
        values = runner.outputs['log_vars']
        assert 'loss_roi_intersep_major_prototype' in values
        assert all(f'{c}_loss_dosl_intraorth' in values for c in ['vehicle','ship','plane'])
        record = dict(record, intersep_loss=float(values['loss_roi_intersep_major_prototype']),
                      intraorth_loss={c:float(values[f'{c}_loss_dosl_intraorth']) for c in ['vehicle','ship','plane']})
        target=self.work/f'dual_domain_progress_rank{self.rank}.json'
        temp=target.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2));temp.replace(target)
        if step in (1,10,50):
            (self.work/f'dual_domain_iter{step}_rank{self.rank}.json').write_text(json.dumps(record,indent=2))

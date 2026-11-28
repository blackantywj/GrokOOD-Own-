import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
import CLIP.clip as clip
from mmdet.models.detectors.base import BaseDetector
from mmdet.models.builder import DETECTORS, build_backbone, build_head, build_neck, build_text_encoder
from mmdet.utils.soar_checkpoint import migrate_objective_keys


@DETECTORS.register_module()
class SLIP_RS(BaseDetector):
    """Implementation of SLIP-RS"""

    def __init__(self,
                 backbone,
                 rpn_head,
                 roi_head,
                 train_cfg,
                 test_cfg,
                 neck=None,
                 text_encoder=None,
                 text_pad_length=None,
                 pretrained=None,
                 lora_only=False,
                 foundation_lora_only=False,
                 use_gt_token_style_norm=False,
                 gt_token_style_stage=0,
                 gt_token_style_channels=None,
                 gt_token_style_perturb=False,
                 use_proposal_token_style_norm=False,
                 proposal_token_style_stage=0,
                 proposal_token_style_channels=None,
                 pcgrad_intraorth=False,
                 protection_teacher_checkpoint=None,
                 init_cfg=None):
        super(SLIP_RS, self).__init__(init_cfg)
        self.text_pad_length = text_pad_length

        # cfg for backbone
        if pretrained:
            backbone.pretrained = pretrained
        self.backbone = build_backbone(backbone)

        # cfg for text_encoder
        self.text_encoder = build_text_encoder(text_encoder)
        text_total_params = sum(p.numel() for p in self.text_encoder.parameters())
        text_trainable_params = sum(
            p.numel() for p in self.text_encoder.parameters() if p.requires_grad)
        print('Text encoder params: '
              f'trainable={text_trainable_params:,} / total={text_total_params:,}')

        # cfg for neck and rpn head
        self.neck = build_neck(neck)
        rpn_train_cfg = train_cfg.rpn if train_cfg is not None else None
        rpn_head_ = rpn_head.copy()
        rpn_head_.update(train_cfg=rpn_train_cfg, test_cfg=test_cfg.rpn)
        self.rpn_head = build_head(rpn_head_)

        # cfg for rcnn head
        rcnn_train_cfg = train_cfg.rcnn if train_cfg is not None else None
        roi_head.update(train_cfg=rcnn_train_cfg)
        roi_head.update(test_cfg=test_cfg.rcnn)
        self.roi_head = build_head(roi_head)

        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        self.epoch = 0
        self._dosl_text_anchor_cache = {}

        # Object-token StyleNorm is intentionally applied after a shallow
        # ConvNeXt stage and before FPN.  It receives GT boxes only in
        # training, so its channel statistics are computed from object tokens
        # rather than a whole scene or a mixture of unrelated instances.
        self.use_gt_token_style_norm = bool(use_gt_token_style_norm)
        self.gt_token_style_stage = int(gt_token_style_stage)
        # Paper-fixed DoSL augmentation: p=0.5 and mean-noise scale 0.15.
        # This switch is a mechanism ablation, not a tuned training weight.
        self.gt_token_style_perturb = bool(gt_token_style_perturb)
        self.gt_token_style_theta = None
        self.gt_token_style_omega = None
        if self.use_gt_token_style_norm:
            if gt_token_style_channels is None:
                raise ValueError('gt_token_style_channels is required when token StyleNorm is enabled')
            channels = int(gt_token_style_channels)
            # Eq. (3) DoSL affine; exact identity at initialization.
            self.gt_token_style_theta = nn.Parameter(
                torch.zeros(1, channels, 1, 1))
            self.gt_token_style_omega = nn.Parameter(
                torch.zeros(1, channels, 1, 1))

        self.use_proposal_token_style_norm = bool(
            use_proposal_token_style_norm)
        self.proposal_token_style_stage = int(proposal_token_style_stage)
        self.proposal_token_style_theta = None
        self.proposal_token_style_omega = None
        if self.use_proposal_token_style_norm:
            if proposal_token_style_channels is None:
                raise ValueError('proposal_token_style_channels is required')
            channels = int(proposal_token_style_channels)
            self.proposal_token_style_theta = nn.Parameter(
                torch.zeros(1, channels, 1, 1))
            self.proposal_token_style_omega = nn.Parameter(
                torch.zeros(1, channels, 1, 1))

        # When enabled, the optimizer hook receives the classification and
        # DoSL terms separately and projects only the IntraOrth gradient whenever it
        # conflicts with the classification gradient.  The forward model and
        # all ordinary loss weights remain unchanged.
        self.pcgrad_intraorth = bool(pcgrad_intraorth)

        # Frozen strict-baseline teacher used only by protected IntraOrth. Keep it
        # outside the registered module tree so it never enters the optimizer
        # or doubles the student's checkpoint. It observes the same sampled
        # proposals as the student.
        self.protection_teacher_checkpoint = protection_teacher_checkpoint
        self._protection_teacher_loaded = False
        if protection_teacher_checkpoint:
            self.__dict__['_protection_teacher'] = dict(
                backbone=copy.deepcopy(self.backbone),
                neck=copy.deepcopy(self.neck),
                bbox_roi_extractor=copy.deepcopy(
                    self.roi_head.bbox_roi_extractor),
                bbox_head=copy.deepcopy(self.roi_head.bbox_head))
            for module in self._protection_teacher.values():
                module.requires_grad_(False)
                module.eval()
        else:
            self.__dict__['_protection_teacher'] = None

        # Strict parameter-efficient fine-tuning mode.  ``freeze_backbone``
        # alone only freezes the ConvNeXt base; FPN/RPN/RoI parameters would
        # otherwise still drift.  Apply this after every submodule is built so
        # the optimiser sees exactly LoRA matrices and nothing else.
        self.lora_only = bool(lora_only)
        self.foundation_lora_only = bool(foundation_lora_only)
        if self.lora_only and self.foundation_lora_only:
            raise ValueError('Choose either lora_only or foundation_lora_only, not both.')
        if self.lora_only:
            for name, param in self.named_parameters():
                param.requires_grad = 'lora_' in name
            trainable = sum(p.numel() for p in self.parameters()
                            if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            print('Strict LoRA-only params: '
                  f'trainable={trainable:,} / total={total:,}')
        elif self.foundation_lora_only:
            # Parameter-efficient adaptation of the two pretrained
            # foundations, while retaining ordinary detector-head learning.
            # FPN/RPN/RoI layers are task-specific rather than part of the
            # pretrained SLIP-RS representation, so freezing them makes the
            # detector unable to adapt to the vehicle-only training labels.
            for name, param in self.named_parameters():
                if name.startswith(('backbone.', 'text_encoder.')):
                    param.requires_grad = 'lora_' in name
                else:
                    param.requires_grad = True
            foundation_trainable = sum(
                p.numel() for n, p in self.named_parameters()
                if n.startswith(('backbone.', 'text_encoder.')) and p.requires_grad)
            head_trainable = sum(
                p.numel() for n, p in self.named_parameters()
                if not n.startswith(('backbone.', 'text_encoder.')) and p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            print('Foundation-LoRA + detector-head params: '
                  f'foundation_lora={foundation_trainable:,}, '
                  f'detector_head={head_trainable:,}, total={total:,}')

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        migrate_objective_keys(state_dict, prefix)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def set_epoch(self, epoch):
        self.epoch = epoch
        if hasattr(self.roi_head, 'set_epoch'):
            self.roi_head.set_epoch(epoch)
        elif hasattr(self.roi_head, 'bbox_head'):
            self.roi_head.bbox_head.epoch = epoch

    def train_step(self, data, optimizer):
        """Training step with optional separate terms for IntraOrth PCGrad.

        The ordinary ``loss`` and logging values are identical to
        :class:`BaseDetector`.  Two non-loss output entries are retained only
        for ``PCGradOptimizerHook``; they are deliberately not included in
        the parsed scalar loss a second time.
        """
        losses = self(**data)
        loss, log_vars = self._parse_losses(losses)
        outputs = dict(
            loss=loss,
            log_vars=log_vars,
            num_samples=len(data['img_metas']))
        if self.pcgrad_intraorth:
            cls_term = losses.get('loss_cls', loss.new_zeros(()))
            if isinstance(cls_term, (list, tuple)):
                cls_term = sum(v.mean() for v in cls_term)
            def _mean_or_zero(key):
                value = losses.get(key, None)
                if value is None:
                    return loss.new_zeros(())
                if isinstance(value, (list, tuple)):
                    return sum(v.mean() for v in value)
                return value.mean()

            con_term = _mean_or_zero('loss_dosl_con')
            intraorth_term = _mean_or_zero('loss_dosl_intraorth')
            outputs['pcgrad_cls_term'] = cls_term
            outputs['pcgrad_con_term'] = con_term
            outputs['pcgrad_intraorth_term'] = intraorth_term
        if ('pareto_query_cls' in losses or
                'pareto_query_bbox' in losses):
            query_cls = losses.get('pareto_query_cls', loss.new_zeros(()))
            query_bbox = losses.get('pareto_query_bbox', loss.new_zeros(()))
            if isinstance(query_cls, (list, tuple)):
                query_cls = sum(value.mean() for value in query_cls)
            if isinstance(query_bbox, (list, tuple)):
                query_bbox = sum(value.mean() for value in query_bbox)
            intraorth_term = losses.get('loss_dosl_intraorth', loss.new_zeros(()))
            if isinstance(intraorth_term, (list, tuple)):
                intraorth_term = sum(value.mean() for value in intraorth_term)
            outputs['pareto_query_term'] = (
                query_cls.mean() + query_bbox.mean())
            outputs['pareto_intraorth_term'] = intraorth_term.mean()
        group_terms = []
        for key in sorted(name for name in losses if name.startswith(
                'groupcone_term_')):
            value = losses[key]
            if isinstance(value, (list, tuple)):
                value = sum(item.mean() for item in value)
            else:
                value = value.mean()
            group_terms.append(value)
        if group_terms:
            intraorth_term = losses.get('loss_dosl_intraorth', loss.new_zeros(()))
            if isinstance(intraorth_term, (list, tuple)):
                intraorth_term = sum(value.mean() for value in intraorth_term)
            outputs['groupcone_terms'] = group_terms
            outputs['groupcone_intraorth_term'] = intraorth_term.mean()
        return outputs
    
    def extract_text_embedding(self, batch_text_prompts, device=None, train_mode=True):
        """Directly extract text-embeddings from the text-encoder."""
        if train_mode:
            batch_unique_texts = []
            for img_prompts in batch_text_prompts:
                img_texts = []
                for instance_prompts in img_prompts:
                    if isinstance(instance_prompts, str):
                        instance_prompts = [instance_prompts]
                    for txt in instance_prompts:
                        if txt not in img_texts:
                            img_texts.append(txt)

                img_unique_texts = list(img_texts)
                img_unique_texts.append("background")

                img_text_embeddings = clip.tokenize(img_unique_texts).to(device)
                img_text_embeddings = self.text_encoder(img_text_embeddings).float()
                batch_unique_texts.append(img_text_embeddings)
            return batch_unique_texts
        else:
            # get the text embeddings
            prompts = batch_text_prompts
            if isinstance(prompts, str):
                prompts = [prompts]
            elif len(prompts) == 1 and isinstance(prompts[0], (list, tuple)):
                prompts = list(prompts[0])
            else:
                prompts = list(prompts)
            prompts = prompts + ["background"]
            with torch.no_grad():
                img_text_embeddings = clip.tokenize(prompts).to(device)
                img_text_embeddings = self.text_encoder(img_text_embeddings).float()

            return img_text_embeddings

    def extract_dosl_text_anchors(self, device=None):
        """Build frozen text anchors for DoSL from the current SLIP-RS text encoder."""
        bbox_head = getattr(self.roi_head, 'bbox_head', None)
        if bbox_head is None or not getattr(bbox_head, 'use_dosl', False):
            return None

        generic_prompt = getattr(bbox_head, 'dosl_generic_prompt', None)
        domain_prompts = getattr(bbox_head, 'dosl_domain_prompts', None)
        if not generic_prompt or not domain_prompts:
            return None

        group_prompts = getattr(bbox_head, 'dosl_group_prompts', None)
        group_map = getattr(bbox_head, 'dosl_domain_group_map', None)
        use_explicit_groups = bool(group_prompts)
        prompts = ([generic_prompt] + list(group_prompts) + ['background']
                   if use_explicit_groups else
                   [generic_prompt] + list(domain_prompts) + ['background'])
        can_cache = not any(p.requires_grad for p in self.text_encoder.parameters())
        cache_key = (str(device), tuple(prompts))
        if can_cache and cache_key in self._dosl_text_anchor_cache:
            return self._dosl_text_anchor_cache[cache_key]

        with torch.no_grad():
            text = clip.tokenize(prompts).to(device)
            text_embeddings = self.text_encoder(text).float()
            text_embeddings = F.normalize(text_embeddings, dim=-1, eps=1e-6)

        generic = text_embeddings[0]
        domain = text_embeddings[1:]
        background = domain[-1]
        domain = domain[:-1]

        # The fine annotation taxonomy can be mapped to semantic DoSL groups
        # without changing the detector labels.  For the explicit car-or-SUV
        # group, use its own text embedding rather than averaging two nearly
        # identical synonyms.  This gives the nuisance direction a coherent
        # coarse concept before subtracting the vehicle-common component.
        if use_explicit_groups:
            if not group_map or len(group_map) != len(domain_prompts):
                raise ValueError('dosl_domain_group_map must map every fine '
                                 'domain prompt to an explicit DoSL group')
            domain_group_map = torch.tensor(group_map, device=domain.device,
                                            dtype=torch.long)
            if (domain_group_map.min() < 0 or
                    domain_group_map.max() >= domain.size(0)):
                raise ValueError('dosl_domain_group_map contains an invalid '
                                 'DoSL group index')
        else:
            # Default grouping retained for existing vehicle DoSL configs.
            domain_group_map = torch.tensor([0, 0, 1, 2, 3],
                                            device=domain.device,
                                            dtype=torch.long)
            domain = torch.stack((
                F.normalize(domain[:2].mean(dim=0), dim=0, eps=1e-6),
                domain[2], domain[3], domain[4]), dim=0)
        residual = domain - (domain @ generic).unsqueeze(-1) * generic.unsqueeze(0)
        anchors = dict(
            generic=generic,
            domain=domain,
            background=background,
            # Preserve the post-subtraction norm.  Normalizing each residual
            # independently would amplify near-vehicle synonyms such as
            # ``car`` and ``suv`` and make IntraOrth constrain noise.
            domain_residual_raw=residual,
            domain_residual=F.normalize(residual, dim=-1, eps=1e-6),
            domain_group_map=domain_group_map)
        if can_cache:
            self._dosl_text_anchor_cache[cache_key] = anchors
        return anchors

    def _apply_gt_token_style_norm(self, features, gt_bboxes, img_metas):
        """DoSL StyleNorm on shallow tokens covered by a GT object only.

        Each GT box computes its own channel mean/std in stage coordinates.
        If boxes overlap, their zero-initialized affine deltas are averaged.
        All outside tokens are carried through bit-identically.  This avoids
        the invalid global-scene statistic while preserving each object's
        token layout for downstream FPN/RoIAlign.
        """
        if (not self.use_gt_token_style_norm or not self.training or
                gt_bboxes is None or not features):
            return features
        stage = self.gt_token_style_stage
        if stage >= len(features):
            raise ValueError('gt_token_style_stage is absent from backbone outputs')
        feat = features[stage]
        out = feat.clone()
        _, _, fh, fw = feat.shape
        for image_id, boxes in enumerate(gt_bboxes):
            if boxes is None or boxes.numel() == 0:
                continue
            meta = img_metas[image_id]
            image_h, image_w = meta['img_shape'][:2]
            delta_sum = feat.new_zeros((feat.size(1), fh, fw))
            delta_count = feat.new_zeros((1, fh, fw))
            for box in boxes:
                x1 = int(torch.floor(box[0] * fw / image_w).item())
                y1 = int(torch.floor(box[1] * fh / image_h).item())
                x2 = int(torch.ceil(box[2] * fw / image_w).item())
                y2 = int(torch.ceil(box[3] * fh / image_h).item())
                x1, x2 = max(0, x1), min(fw, x2)
                y1, y2 = max(0, y1), min(fh, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                region = feat[image_id:image_id + 1, :, y1:y2, x1:x2]
                mean = region.mean(dim=(-2, -1), keepdim=True)
                std = region.var(dim=(-2, -1), unbiased=False,
                                 keepdim=True).add(1e-6).sqrt()
                region_style = region
                if (self.gt_token_style_perturb and
                        torch.rand((), device=region.device) < 0.5):
                    # DoSL Sec. 3.2: diversify only the style mean, with the
                    # channel scale detached from the optimization shortcut.
                    region_style = region + torch.randn_like(mean) * (0.15 * std.detach())
                    mean = region_style.mean(dim=(-2, -1), keepdim=True)
                    std = region_style.var(dim=(-2, -1), unbiased=False,
                                            keepdim=True).add(1e-6).sqrt()
                styled = ((std + self.gt_token_style_theta).clamp_min(1e-6)
                          * (region_style - mean) / std + mean +
                          self.gt_token_style_omega)
                delta_sum[:, y1:y2, x1:x2] += (styled - region)[0]
                delta_count[:, y1:y2, x1:x2] += 1
            valid = delta_count > 0
            out[image_id] = feat[image_id] + delta_sum / delta_count.clamp_min(1.) * valid
        features = list(features)
        features[stage] = out
        return tuple(features)

    def extract_feat(self, img, gt_bboxes=None, img_metas=None):
        """Directly extract features from the backbone+neck."""
        x = self.backbone(img)
        if gt_bboxes is not None and img_metas is not None:
            x = self._apply_gt_token_style_norm(x, gt_bboxes, img_metas)
        if self.with_neck:
            x = self.neck(x)
        return x

    def _apply_proposal_token_style_norm(self, features, proposal_list,
                                         img_metas):
        """Apply StyleNorm on the union of RPN object regions.

        The raw backbone/FPN pass supplies proposals in both training and
        inference.  Their union is used as an objectness support, so scene
        background outside candidate objects is never normalized.  A single
        channel statistic per image avoids per-proposal loops and preserves
        token geometry inside the support.  Zero theta/omega gives an exact
        identity at initialization.
        """
        if (not self.use_proposal_token_style_norm or not features or
                proposal_list is None):
            return features
        stage = self.proposal_token_style_stage
        if stage >= len(features):
            raise ValueError('proposal_token_style_stage is absent from outputs')
        feat = features[stage]
        out = feat.clone()
        _, _, fh, fw = feat.shape
        theta = self.proposal_token_style_theta
        omega = self.proposal_token_style_omega
        for image_id, proposals in enumerate(proposal_list):
            if proposals is None or proposals.numel() == 0:
                continue
            meta = img_metas[image_id]
            image_h, image_w = meta['img_shape'][:2]
            mask = torch.zeros((fh, fw), dtype=torch.bool, device=feat.device)
            boxes = proposals[..., :4]
            for box in boxes:
                x1 = int(torch.floor(box[0] * fw / image_w).item())
                y1 = int(torch.floor(box[1] * fh / image_h).item())
                x2 = int(torch.ceil(box[2] * fw / image_w).item())
                y2 = int(torch.ceil(box[3] * fh / image_h).item())
                x1, x2 = max(0, x1), min(fw, x2)
                y1, y2 = max(0, y1), min(fh, y2)
                if x2 > x1 and y2 > y1:
                    mask[y1:y2, x1:x2] = True
            if not mask.any():
                continue
            values = feat[image_id, :, mask]
            mean = values.mean(dim=-1, keepdim=True).view(1, -1, 1)
            std = values.var(dim=-1, unbiased=False,
                            keepdim=True).add(1e-6).sqrt().view(1, -1, 1)
            styled = ((std + theta.view(1, -1, 1)).clamp_min(1e-6) *
                      (values.view(1, values.size(0), -1) - mean) / std +
                      mean + omega.view(1, -1, 1)).view(values.size(0), -1)
            out[image_id, :, mask] = styled
        features = list(features)
        features[stage] = out
        return tuple(features)
        
    def forward_train(self,
                      img,
                      img_metas,
                      gt_bboxes,
                      gt_labels,
                      text_prompts,
                      gt_bboxes_ignore=None,
                      **kwargs):

        gt_domains = kwargs.pop('gt_domains', None)
        if self.use_proposal_token_style_norm:
            # First pass is deliberately unmodified: it creates the same RPN
            # proposals used by the baseline.  A second pass applies the
            # proposal-conditioned shallow-token transform for RoI training.
            backbone_features = self.backbone(img)
            x = self.neck(backbone_features) if self.with_neck else backbone_features
        else:
            x = self.extract_feat(img, gt_bboxes=gt_bboxes, img_metas=img_metas)

        protection_teacher = None
        if self._protection_teacher is not None:
            protection_teacher = dict(
                features=self._protection_teacher_features(img),
                bbox_roi_extractor=self._protection_teacher[
                    'bbox_roi_extractor'],
                bbox_head=self._protection_teacher['bbox_head'])

        losses = dict()

        # RPN forward and loss
        proposal_cfg = self.train_cfg.get('rpn_proposal',
                                            self.test_cfg.rpn)
        rpn_losses, proposal_list = self.rpn_head.forward_train(
            x,
            img_metas,
            gt_bboxes,
            gt_labels=None,
            gt_bboxes_ignore=gt_bboxes_ignore,
            proposal_cfg=proposal_cfg,
            # ``gt_domains`` is consumed only by the optional RPN positive
            # aggregation.  It remains a keyword so legacy RPN heads that
            # accept ``**kwargs`` continue to work; inference never reaches
            # this training-only call.
            gt_domains=gt_domains,
            **kwargs)
        losses.update(rpn_losses)

        if self.use_proposal_token_style_norm:
            styled_backbone = self._apply_proposal_token_style_norm(
                backbone_features, proposal_list, img_metas)
            x = self.neck(styled_backbone) if self.with_neck else styled_backbone

        roi_losses = self.roi_head_loss(x, img_metas, proposal_list, gt_bboxes, 
                                        gt_labels, text_prompts, gt_bboxes_ignore,
                                        gt_domains=gt_domains,
                                        protection_teacher=protection_teacher,
                                        **kwargs)
        losses.update(roi_losses)

        return losses
    
    def roi_head_loss(self, x, img_metas, proposal_list, gt_bboxes, gt_labels, 
                      text_prompts, gt_bboxes_ignore, gt_domains=None,
                      protection_teacher=None, **kwargs):
        
        batch_unique_texts_list = self.extract_text_embedding(text_prompts, x[0].device)
        dosl_text_anchors = self.extract_dosl_text_anchors(x[0].device)
        
        roi_losses = self.roi_head.forward_train(x, img_metas, proposal_list,
                                                 gt_bboxes, gt_labels, batch_unique_texts_list, 
                                                 gt_bboxes_ignore,
                                                 gt_domains=gt_domains,
                                                 dosl_text_anchors=dosl_text_anchors,
                                                 protection_teacher=protection_teacher,
                                                 **kwargs)
        
        return roi_losses
    
    def forward_test(self, imgs, img_metas, **kwargs):

        return self.simple_test(imgs[0], img_metas[0], **kwargs)
        
    def simple_test(self, img, img_metas, rescale=False, text_prompts=None, **kwargs):
        
        assert text_prompts != None, 'text_prompts must be implemented.'
        if self.use_proposal_token_style_norm:
            backbone_features = self.backbone(img)
            x_raw = self.neck(backbone_features) if self.with_neck else backbone_features
            proposal_list = self.rpn_head.simple_test_rpn(x_raw, img_metas)
            styled_backbone = self._apply_proposal_token_style_norm(
                backbone_features, proposal_list, img_metas)
            x = self.neck(styled_backbone) if self.with_neck else styled_backbone
        else:
            x = self.extract_feat(img)
            proposal_list = self.rpn_head.simple_test_rpn(x, img_metas)

        text_embeddings = self.extract_text_embedding(text_prompts[0], device=x[0].device, train_mode=False)
        dosl_text_anchors = self.extract_dosl_text_anchors(x[0].device)

        return self.roi_head.simple_test(
            x, proposal_list, text_embeddings, img_metas, rescale=rescale,
            dosl_text_anchors=dosl_text_anchors)
    
    def aug_test(self, imgs, img_metas, rescale=False):

        NotImplementedError
    
    
    def _load_protection_teacher(self, device):
        """Load the strict baseline into the unregistered frozen teacher."""
        teacher = self._protection_teacher
        if teacher is None:
            return None
        if not self._protection_teacher_loaded:
            checkpoint = torch.load(
                self.protection_teacher_checkpoint, map_location='cpu',
                weights_only=False)
            state_dict = checkpoint.get('state_dict', checkpoint)
            prefixes = dict(
                backbone='backbone.', neck='neck.',
                bbox_roi_extractor='roi_head.bbox_roi_extractor.',
                bbox_head='roi_head.bbox_head.')
            for name, module in teacher.items():
                prefix = prefixes[name]
                component = {
                    key[len(prefix):]: value
                    for key, value in state_dict.items()
                    if key.startswith(prefix)
                }
                if not component:
                    # RoI extractors such as SingleRoIExtractor/ RoIAlign
                    # contain no learnable or persistent state.  Their
                    # checkpoint prefix is therefore legitimately absent;
                    # the deep-copied module already has the exact structure.
                    if len(module.state_dict()) == 0:
                        continue
                    raise RuntimeError(
                        f'Protection teacher checkpoint has no {prefix} keys')
                current_state = module.state_dict()
                compatible = {
                    key: value for key, value in component.items()
                    if key in current_state and
                    tuple(value.shape) == tuple(current_state[key].shape)
                }
                module.load_state_dict(compatible, strict=False)
            del checkpoint, state_dict
            self._protection_teacher_loaded = True
        for module in teacher.values():
            module.to(device)
            module.eval()
        return teacher

    def _protection_teacher_features(self, img):
        teacher = self._load_protection_teacher(img.device)
        if teacher is None:
            return None
        with torch.no_grad():
            features = teacher['backbone'](img)
            features = teacher['neck'](features)
        return features

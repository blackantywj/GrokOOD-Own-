"""Spatial commonality only for IntraOrth; CON and detector remain factual.

The existing frozen visual-axis attribution creates an object-local spatial
prototype C and private residual R on the *same* RoIAlign map X. Detection
and CON consume the original X view. Only IntraOrth consumes an equal-valued
auxiliary view whose input derivative passes through C(X). Thus the method
does not replace classifier scores, decoded boxes, or CON's stable vehicle
alignment. The spatial attribution is detached, while the factual head
parameters remain differentiable. No new parameters, losses, weights, gates,
or inference computation are introduced.
"""
import copy
import torch
from torch.nn import functional as F
from mmdet.models.builder import HEADS
from .slip_rs_fcbbox_head import SLIP_RS_FCBBoxHead
from .prototype_saliency import frozen_axis_input_gradient, visual_spatial_prototype


@HEADS.register_module()
class PrototypeSpatialORTBBoxHead(SLIP_RS_FCBBoxHead):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if (not self.frozen_visual_axis_ready.item() or
                not self.dosl_on_cls_embedding or self.num_shared_fcs <= 0 or
                self.dosl_gradient_scale != 1. or self.dosl_detach_input or
                self.dosl_detach_cls_for_dosl or self.dosl_feature_pcgrad or
                self.use_object_style_norm or self.use_object_style_aux or
                self.use_visual_three_branch or self.dosl_use_dmg_masks or
                self.prototype_gradient_split is not None or
                self.dosl_coordinate_down is not None or
                self.dosl_intraorth_mode != 'instance_topquality_frozenvisualaxis_margin'):
            raise ValueError('Requires the factual reference IntraOrth/CON head')
        self.reference_shared_fcs = copy.deepcopy(self.shared_fcs)
        self.reference_shared_fcs.requires_grad_(False)
        self.register_buffer('spatial_intraorth_classifier_weight',
                             self.fc_cls.weight.detach().clone())
        self.register_buffer('spatial_intraorth_reference_ready',
                             torch.zeros((),dtype=torch.bool))
        self._spatial_intraorth_stats = {}
        self._spatial_intraorth_gradient_stats = {}

    @torch.no_grad()
    def _prepare_spatial_reference(self):
        if not self.spatial_intraorth_reference_ready.item():
            for source,target in zip(self.shared_fcs.parameters(),
                                     self.reference_shared_fcs.parameters()):
                target.copy_(source)
            self.spatial_intraorth_classifier_weight.copy_(self.fc_cls.weight)
            self.spatial_intraorth_reference_ready.fill_(True)

    def _common_map(self,x):
        self._prepare_spatial_reference()
        attribution=frozen_axis_input_gradient(x,self.reference_shared_fcs,
            self.spatial_intraorth_classifier_weight,self.frozen_visual_task_axis)
        common,_,stats=visual_spatial_prototype(x,attribution)
        self._spatial_intraorth_stats=stats
        return common

    def _record_gradient(self,name):
        def observe(gradient):
            self._spatial_intraorth_gradient_stats[name]=gradient.detach().float().norm()
        return observe

    def forward(self,x,cls_text_embedding_list,rois,dosl_text_anchors=None,
                roi_domain_labels=None):
        result=list(super().forward(x,cls_text_embedding_list,rois,
            dosl_text_anchors,roi_domain_labels=roi_domain_labels))
        if not self.training:
            return tuple(result)
        common=self._common_map(x)
        # DoSL index 3 is the IntraOrth-only embedding; index 2 (CON) stays factual.
        proxy_input=x.detach()+(common-common.detach()).to(x.dtype)
        self._spatial_intraorth_gradient_stats={}
        if proxy_input.requires_grad:
            proxy_input.register_hook(self._record_gradient('intraorth_input_norm'))
            common.register_hook(self._record_gradient('common_input_norm'))
        proxy=proxy_input.flatten(1)
        for layer in self.shared_fcs:
            proxy=self.relu(layer(proxy))
        proxy=F.linear(proxy,self.fc_cls.weight,self.fc_cls.bias)
        replacement=[]
        for factual,image_id in zip(result[3],rois[:,0].unique().tolist()):
            observed=proxy[rois[:,0]==image_id]
            replacement.append(factual.detach()+(observed-observed.detach()))
        result[3]=replacement
        return tuple(result)

    def loss(self,*args,**kwargs):
        result=super().loss(*args,**kwargs)
        result.update(self._spatial_intraorth_stats)
        return result

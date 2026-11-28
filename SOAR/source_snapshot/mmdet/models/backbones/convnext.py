# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging
from functools import partial
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNeXtLoRALinear(nn.Linear):
    """Linear layer with an optional frozen base projection and LoRA update."""
    def __init__(self, linear, r=0, alpha=1, dropout=0.0, freeze_base=True):
        super().__init__(linear.in_features, linear.out_features,
                         bias=linear.bias is not None)
        self.weight.data.copy_(linear.weight.data)
        if linear.bias is not None:
            self.bias.data.copy_(linear.bias.data)
        self.weight.requires_grad = not freeze_base
        if self.bias is not None:
            self.bias.requires_grad = not freeze_base
        self.r = int(r)
        self.scaling = alpha / self.r if self.r > 0 else 0.0
        if self.r > 0:
            self.lora_A = nn.Parameter(torch.zeros(self.r, linear.in_features))
            self.lora_B = nn.Parameter(torch.zeros(linear.out_features, self.r))
            nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        else:
            # ``r=0`` is a true no-LoRA mode: no low-rank parameters are
            # allocated and the forward path returns only the base linear.
            self.register_parameter('lora_A', None)
            self.register_parameter('lora_B', None)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        base = F.linear(x, self.weight, self.bias)
        if self.r <= 0:
            return base
        update = self.dropout(x) @ self.lora_A.t() @ self.lora_B.t()
        return base + update * self.scaling
import torch.nn.init
from torch import Tensor, nn
from ..builder import BACKBONES
from urllib.parse import urlparse
from pathlib import Path


def is_url(path: str) -> bool:
    parsed = urlparse(path)
    return parsed.scheme in ("https", "file")


def convert_path_or_url_to_url(path: str) -> str:
    if is_url(path):
        return path
    return Path(path).expanduser().resolve().as_uri()


logger = logging.getLogger("dinov3")


def drop_path(x: Tensor, drop_prob: float = 0.0, training: bool = False) -> Tensor:
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob=None) -> None:
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        return drop_path(x, self.drop_prob, self.training)


class ConvNeXtStyleNorm(nn.Module):
    """DoSL-style channel-statistics normalization for a feature stage.

    The operation is intentionally channel-wise over the spatial tokens.  A
    zero-initialized ``theta/omega`` makes the deterministic path an exact
    identity at initialization, preserving the pretrained ConvNeXt feature
    distribution.  Optional mean perturbation is training-only and follows
    the DoSL formulation; it is disabled for the first location ablation.
    """

    def __init__(self, channels, perturb=False, perturb_scale=0.15, eps=1e-6,
                 object_weighted=False):
        super().__init__()
        self.theta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.omega = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.perturb = bool(perturb)
        self.perturb_scale = float(perturb_scale)
        self.eps = float(eps)
        self.object_weighted = bool(object_weighted)

    def forward(self, x):
        if x.dim() != 4:
            raise ValueError('ConvNeXtStyleNorm expects B x C x H x W')
        activity = None
        if self.object_weighted:
            # Label-free foreground proxy: high channel energy is more likely
            # to belong to an object than to a large uniform background.  The
            # weights are detached so StyleNorm cannot manufacture its own
            # foreground mask as an optimization shortcut.
            energy = x.detach().pow(2).mean(dim=1, keepdim=True).sqrt()
            weights = torch.softmax(energy.flatten(2), dim=-1).view_as(energy)
            mu = (x * weights).sum(dim=(-2, -1), keepdim=True)
            sigma = ((x - mu).pow(2) * weights).sum(
                dim=(-2, -1), keepdim=True).add(self.eps).sqrt()
            activity = (energy / energy.amax(dim=(-2, -1), keepdim=True)
                        .clamp_min(self.eps)).detach()
        else:
            mu = x.mean(dim=(-2, -1), keepdim=True)
            sigma = x.var(dim=(-2, -1), unbiased=False,
                          keepdim=True).add(self.eps).sqrt()
        x_style = x
        if (self.training and self.perturb and
                torch.rand((), device=x.device) < 0.5):
            # Only the style mean is randomized.  Stop-gradient on sigma
            # keeps the perturbation scale from becoming an optimization
            # shortcut and matches DoSL's nuisance-style interpretation.
            eta = torch.randn_like(mu) * (self.perturb_scale * sigma.detach())
            x_style = x + eta
            if self.object_weighted:
                mu = (x_style * weights).sum(dim=(-2, -1), keepdim=True)
                sigma = ((x_style - mu).pow(2) * weights).sum(
                    dim=(-2, -1), keepdim=True).add(self.eps).sqrt()
            else:
                mu = x_style.mean(dim=(-2, -1), keepdim=True)
                sigma = x_style.var(dim=(-2, -1), unbiased=False,
                                    keepdim=True).add(self.eps).sqrt()
        # DoSL constrains the learned biased standard deviation to remain
        # positive; without this clamp a negative theta can invert channels
        # and destabilize the shallow ConvNeXt representation.
        biased_sigma = (sigma + self.theta).clamp_min(self.eps)
        styled = biased_sigma * (x_style - mu) / sigma + mu + self.omega
        if activity is not None:
            # Preserve low-energy/background tokens and object geometry while
            # still exposing the learned style affine to object-like tokens.
            return x + activity * (styled - x)
        return styled


class Block(nn.Module):
    r"""ConvNeXt Block. There are two equivalent implementations:
    (1) DwConv -> LayerNorm (channels_first) -> 1x1 Conv -> GELU -> 1x1 Conv; all in (N, C, H, W)
    (2) DwConv -> Permute to (N, H, W, C); LayerNorm (channels_last) -> Linear -> GELU -> Linear; Permute back
    We use (2) as we find it slightly faster in PyTorch

    Args:
        dim (int): Number of input channels.
        drop_path (float): Stochastic depth rate. Default: 0.0
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.

    Source: https://github.com/facebookresearch/ConvNeXt/blob/main/models/convnext.py
    """

    def __init__(self, dim, drop_path=0.0, layer_scale_init_value=1e-6,
                 lora_r=0, lora_alpha=1, lora_dropout=0.0,
                 freeze_lora_base=True):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)  # depthwise conv
        self.norm = LayerNorm(dim, eps=1e-6)
        pwconv1 = nn.Linear(dim, 4 * dim)  # pointwise/1x1 convs, implemented with linear layers
        self.act = nn.GELU()
        pwconv2 = nn.Linear(4 * dim, dim)
        self.pwconv1 = ConvNeXtLoRALinear(pwconv1, r=lora_r, alpha=lora_alpha,
                                           dropout=lora_dropout,
                                           freeze_base=freeze_lora_base) if lora_r > 0 else pwconv1
        self.pwconv2 = ConvNeXtLoRALinear(pwconv2, r=lora_r, alpha=lora_alpha,
                                           dropout=lora_dropout,
                                           freeze_base=freeze_lora_base) if lora_r > 0 else pwconv2
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
            if layer_scale_init_value > 0
            else None
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)

        x = input + self.drop_path(x)
        return x


class LayerNorm(nn.Module):
    r"""LayerNorm that supports two data formats: channels_last (default) or channels_first.
    The ordering of the dimensions in the inputs. channels_last corresponds to inputs with
    shape (batch_size, height, width, channels) while channels_first corresponds to inputs
    with shape (batch_size, channels, height, width).

    Source: https://github.com/facebookresearch/ConvNeXt/blob/main/models/convnext.py
    """

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None, None] * x + self.bias[:, None, None]
            return x


@BACKBONES.register_module()
class ConvNeXt(nn.Module):
    r"""
    Code adapted from https://github.com/facebookresearch/ConvNeXt/blob/main/models/convnext.pyConvNeXt

    A PyTorch impl of : `A ConvNet for the 2020s`  -
        https://arxiv.org/pdf/2201.03545.pdf

    Args:
        in_chans (int): Number of input image channels. Default: 3
        num_classes (int): Number of classes for classification head. Default: 1000
        depths (tuple(int)): Number of blocks at each stage. Default: [3, 3, 9, 3]
        dims (int): Feature dimension at each stage. Default: [96, 192, 384, 768]
        drop_path_rate (float): Stochastic depth rate. Default: 0.
        layer_scale_init_value (float): Init value for Layer Scale. Default: 1e-6.
        patch_size (int | None): Pseudo patch size. Used to resize feature maps to those of a ViT with a given patch size. If None, no resizing is performed
    """

    def __init__(
        self,
        # original ConvNeXt arguments
        in_chans: int = 3,
        depths: List[int] = [3, 3, 9, 3],
        dims: List[int] = [96, 192, 384, 768],
        drop_path_rate: float = 0.0,
        layer_scale_init_value: float = 1e-6,
        # DINO arguments
        patch_size = None,
        pretrain=None,
        lora_r=0,
        lora_alpha=1,
        lora_dropout=0.0,
        freeze_backbone=False,
        trainable_stages=None,
        use_style_norm=False,
        style_norm_stage=0,
        style_norm_position='after',
        style_norm_perturb=False,
        style_norm_perturb_scale=0.15,
        style_norm_object_weighted=False,
        **ignored_kwargs,
    ):
        super().__init__()
        if len(ignored_kwargs) > 0:
            logger.warning(f"Ignored kwargs: {ignored_kwargs}")
        del ignored_kwargs

        # ==== ConvNeXt's original init =====
        self.downsample_layers = nn.ModuleList()  # stem and 3 intermediate downsampling conv layers
        stem = nn.Sequential(
            nn.Conv2d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = nn.ModuleList()  # 4 feature resolution stages, each consisting of multiple residual blocks
        dp_rates = [x for x in np.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[
                    Block(dim=dims[i], drop_path=dp_rates[cur + j], layer_scale_init_value=layer_scale_init_value,
                          lora_r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                          freeze_lora_base=freeze_backbone)
                    for j in range(depths[i])
                ]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.use_style_norm = bool(use_style_norm)
        self.style_norm_stage = int(style_norm_stage)
        self.style_norm_position = str(style_norm_position).lower()
        if self.use_style_norm and not 0 <= self.style_norm_stage < 4:
            raise ValueError('style_norm_stage must be one of 0, 1, 2, 3')
        if self.style_norm_position not in ('before', 'after', 'before_norm', 'after_block', 'branch_after'):
            raise ValueError("style_norm_position must be 'before', 'after', 'before_norm', 'after_block', or 'branch_after'")
        self.style_norms = nn.ModuleList([
            ConvNeXtStyleNorm(
                dims[i], perturb=style_norm_perturb,
                perturb_scale=style_norm_perturb_scale,
                object_weighted=style_norm_object_weighted)
            if self.use_style_norm and i == self.style_norm_stage else nn.Identity()
            for i in range(4)
        ])

        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)  # final norm layer
        # ==== End of ConvNeXt's original init =====

        # ==== DINO adaptation ====
        self.head = nn.Identity()  # remove classification head
        self.embed_dim = dims[-1]
        self.embed_dims = dims  # per layer dimensions
        self.n_blocks = len(self.downsample_layers)  # 4
        self.chunked_blocks = False
        self.n_storage_tokens = 0  # no registers

        self.norms = nn.ModuleList([nn.Identity() for i in range(3)])
        self.norms.append(self.norm)

        self.patch_size = patch_size
        self.input_pad_size = 4  # first convolution with kernel_size = 4, stride = 4

        self.pretrain = pretrain
        self.lora_r = lora_r
        self.freeze_backbone = freeze_backbone
        self.trainable_stages = tuple(int(i) for i in (trainable_stages or ()))
        if freeze_backbone:
            for name, param in self.named_parameters():
                param.requires_grad = ('lora_' in name)
            # Optional partial unfreezing without adding LoRA.  A stage is
            # paired with the downsampling layer that feeds it.
            for stage_idx in self.trainable_stages:
                if not 0 <= stage_idx < len(self.stages):
                    raise ValueError('trainable_stages contains an invalid index')
                for param in self.stages[stage_idx].parameters():
                    param.requires_grad = True
                if stage_idx < len(self.downsample_layers):
                    for param in self.downsample_layers[stage_idx].parameters():
                        param.requires_grad = True
            if (len(self.stages) - 1) in self.trainable_stages:
                for param in self.norm.parameters():
                    param.requires_grad = True
    
    def load_pretrain_weights(self, pretrain):
        url = convert_path_or_url_to_url(pretrain)
        state_dict = torch.hub.load_state_dict_from_url(url, map_location="cpu", check_hash=False)
        self.load_state_dict(state_dict, strict=True)

    def init_weights(self):
        self.apply(self._init_weights)
        print("Init weights successfully!!!")
        if self.pretrain is not None:
            self.load_pretrain_weights(self.pretrain)
            print("Load Dinov3 weights successfully!!!")

    def _init_weights(self, module):
        if isinstance(module, nn.LayerNorm):
            module.reset_parameters()
        if isinstance(module, LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            torch.nn.init.trunc_normal_(module.weight, std=0.02)
            nn.init.constant_(module.bias, 0)

    def _get_intermediate_layers(self, x, n=1):
        h, w = x.shape[-2:]
        output, total_block_len = [], len(self.downsample_layers)
        blocks_to_take = range(total_block_len - n, total_block_len) if isinstance(n, int) else n
        for i in range(total_block_len):
            if (self.use_style_norm and i == 0 and
                    self.style_norm_stage == 0 and
                    self.style_norm_position == 'before_norm'):
                # ConvNeXt's stem is Conv2d -> LayerNorm.  This location
                # exposes the shallow convolutional style statistics before
                # the native token-wise LayerNorm, which is the closest
                # analogue to DoSL's post-first-convolution placement.
                x = self.downsample_layers[i][0](x)
                x = self.style_norms[i](x)
                x = self.downsample_layers[i][1](x)
            else:
                x = self.downsample_layers[i](x)
            # The default ablation inserts StyleNorm after a complete stage.
            # ``before`` is an explicit location variant: normalization is
            # applied at the stage input (after downsampling), allowing the
            # following ConvNeXt blocks to re-encode the normalized features.
            if (self.use_style_norm and i == self.style_norm_stage and
                    self.style_norm_position == 'before'):
                x = self.style_norms[i](x)
            branch_style = None
            if (self.use_style_norm and i == self.style_norm_stage and
                    self.style_norm_position == 'after_block'):
                for block_idx, block in enumerate(self.stages[i]):
                    x = block(x)
                    # The first residual block is the shallow semantic
                    # boundary used by DoSL's first-layer placement.
                    if block_idx == 0:
                        x = self.style_norms[i](x)
            else:
                x = self.stages[i](x)
            if (self.use_style_norm and i == self.style_norm_stage and
                    self.style_norm_position == 'after'):
                x = self.style_norms[i](x)
            if (self.use_style_norm and i == self.style_norm_stage and
                    self.style_norm_position == 'branch_after'):
                # Normalize only the feature emitted to FPN.  Keep the raw
                # stage output as the input to the next ConvNeXt stage so a
                # shallow style operation cannot distort deeper semantics.
                branch_style = self.style_norms[i](x)
            if i in blocks_to_take:
                emitted = branch_style if branch_style is not None else x
                x_pool = emitted.mean([-2, -1])
                x_patches = emitted
                if self.patch_size is not None:
                    # Resize output feature maps to that of a ViT with given patch_size
                    x_patches = nn.functional.interpolate(
                        x,
                        size=(h // self.patch_size, w // self.patch_size),
                        mode="bilinear",
                        antialias=True,
                    )
                output.append(
                    [
                        x_pool,  # CLS (B x C)
                        x_patches,  # B x C x H x W
                    ]
                )
        assert len(output) == len(blocks_to_take), f"only {len(output)} / {len(blocks_to_take)} blocks found"
        return output

    def forward(
        self,
        x,
        n: Union[int, Sequence] = 4,  # Layers or n last layers to take,
        reshape: bool = True,
        return_class_token: bool = False,
        norm: bool = True,
    ):
        outputs = self._get_intermediate_layers(x, n)

        if norm:
            nchw_shapes = [out[-1].shape for out in outputs]
            if isinstance(n, int):
                norms = self.norms[-n:]
            else:
                norms = [self.norms[i] for i in n]
            outputs = [
                (
                    norm(cls_token),  # N x C
                    norm(patches.flatten(-2, -1).permute(0, 2, 1)),  # N x HW x C
                )
                for (cls_token, patches), norm in zip(outputs, norms)
            ]
            if reshape:
                outputs = [
                    (cls_token, patches.permute(0, 2, 1).reshape(*nchw).contiguous())
                    for (cls_token, patches), nchw in zip(outputs, nchw_shapes)
                ]
        elif not reshape:
            # force B x N x C format for patch tokens
            outputs = [(cls_token, patches.flatten(-2, -1).permute(0, 2, 1)) for (cls_token, patches) in outputs]
        class_tokens = [out[0] for out in outputs]
        outputs = [out[1] for out in outputs]
        if return_class_token:
            return tuple(zip(outputs, class_tokens))
        return tuple(outputs)


convnext_sizes = {
    "tiny": dict(
        depths=[3, 3, 9, 3],
        dims=[96, 192, 384, 768],
    ),
    "small": dict(
        depths=[3, 3, 27, 3],
        dims=[96, 192, 384, 768],
    ),
    "base": dict(
        depths=[3, 3, 27, 3],
        dims=[128, 256, 512, 1024],
    ),
    "large": dict(
        depths=[3, 3, 27, 3],
        dims=[192, 384, 768, 1536],
    ),
}


def get_convnext_arch(arch_name):
    size_dict = None
    query_sizename = arch_name.split("_")[1]
    try:
        size_dict = convnext_sizes[query_sizename]
    except KeyError:
        raise NotImplementedError("didn't recognize vit size string")

    return partial(
        ConvNeXt,
        **size_dict,
    )

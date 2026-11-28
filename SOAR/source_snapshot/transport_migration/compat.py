"""Compatibility between MMCV 1.x and the installed PyTorch runtime."""
import torch
import mmcv.parallel._functions as mmcv_functions

def install():
    original = mmcv_functions._get_stream
    if getattr(original, '_transport_compatible', False):
        return
    def get_stream(device):
        if isinstance(device, int):
            device = torch.device('cuda', device)
        return original(device)
    get_stream._transport_compatible = True
    mmcv_functions._get_stream = get_stream

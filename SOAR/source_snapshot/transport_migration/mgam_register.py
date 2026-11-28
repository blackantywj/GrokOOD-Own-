"""Register MGAM's ResNet implementation in the installed MMDetection."""

import importlib.util
from pathlib import Path
import sys


source = (Path(__file__).resolve().parents[2] / 'remote_hbb_benchmark' /
          'vendor' / 'MGAM' / 'mmdet' / 'models' / 'backbones' /
          'resnet_mgam.py')
spec = importlib.util.spec_from_file_location(
    'mmdet.models.backbones.resnet_mgam', source)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

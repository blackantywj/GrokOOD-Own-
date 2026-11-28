# GrokOOD

**GrokOOD is a research toolbox for out-of-distribution (OOD) generalization in remote sensing object detection and recognition.** Its central question is how well a model trained under one set of conditions performs under another. The shift can come from the imagery (for example, a different sensor or geographic region) or from the objects themselves (for example, a subclass absent during training).

Methods share an experiment launcher and common run settings. Each subproject defines its own research question, model, data, and evaluation protocol.

## Current subprojects

| Subproblem | Method | Resources |
| --- | --- | --- |
| Subclass-generalizable object detection: can a detector label an unseen subclass, such as a bus, under a known superclass such as *vehicle*? | [SOAR](SOAR/README.md) | [Results](SOAR/README.md#results) · [Data and checkpoints](SOAR/README.md#data-and-checkpoints) · [Evaluation](SOAR/README.md#evaluation) |

## Install once

From this checkout, in a Python 3.10+ environment:

```bash
python -m pip install -e .
grokood list
```

The launcher itself needs no GPU or deep learning framework. For **SOAR training**, use the Python 3.10, PyTorch, torchvision and MMCV-full versions in the [method installation guide](SOAR/README.md#installation), then run `python -m pip install -e '.[soar]'` from the repository root for the remaining Python dependencies. The launcher runs methods from the checkout; from elsewhere use `grokood --root /path/to/GrokOOD-Own- list`.

## Configure a run

| Scope | File | What it controls |
| --- | --- | --- |
| All methods | [configs/common.ini](configs/common.ini) | Process count, seed, and parent output directory. |
| One method | [configs/methods/soar.ini](configs/methods/soar.ini) | Training script and model config; may also override shared settings. |
| This machine | `configs/local.ini` (untracked) | Local overrides, shared by all methods. |

Settings are read in that order; later values replace earlier ones with the same section and key. For example, to use one GPU and point compatible methods at the same images, create `configs/local.ini`:

```ini
[run]
processes = 1

[environment]
GROKOOD_DATA_ROOT = /datasets/transport_open_set
```

### Example: SOAR

SOAR reads training images from `train/images` and validation/test images from `test/images` under this root. Set the annotation, weight, and axis-cache paths separately in a local copy of the model config as described in the [reproduction guide](SOAR/docs/reproduction.md):

```bash
cp SOAR/config.py SOAR/config.local.py
# Edit SOAR/config.local.py for your assets before training.
grokood train soar --config SOAR/config.local.py --dry-run
CUDA_VISIBLE_DEVICES=0 grokood train soar --config SOAR/config.local.py
```

Outputs default to `work_dirs/<method>/`. Change `[run] output_root` for a separate run. The original [SOAR training](SOAR/README.md#training) and matched evaluation commands also remain available.

## Add a method

1. Put the implementation, model config and Bash training script in their own directory, for example `MyMethod/`.
2. Add `configs/methods/my_method.ini`. The filename becomes the CLI name; paths below are relative to the checkout root.

   ```ini
   [method]
   launcher = MyMethod/train.sh
   config = MyMethod/config.py
   ```

3. Have the script use `PYTHON` (the active interpreter), `CONFIG`, `WORK_DIR`, `SEED`, and `NPROC_PER_NODE`. Additional shared paths or settings arrive through `[environment]`; the method decides how to use them. The launcher starts the script from the checkout root.
4. Run `grokood list` and `grokood train my_method --dry-run` to check registration and resolved settings. No change to the installer or CLI is required.

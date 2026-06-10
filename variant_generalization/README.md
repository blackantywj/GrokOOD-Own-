# VariantGen: Fine-Grained Variant Generalization for Remote Sensing Object Detection

> 面向遥感目标检测的**型号泛化（Variant / Type Generalization）**官方源码

[![arXiv](https://img.shields.io/badge/arXiv-xxxx.xxxxx-b31b1b.svg)](https://arxiv.org/abs/xxxx.xxxxx)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

This repository is a sub-project of [**GrokOOD**](../README.md), the open-source toolbox for
Out-of-Distribution (OOD) generalization in remote sensing target detection and recognition.

---

## 1. Overview / 简介

In remote sensing imagery, targets of the same **super-category** (e.g. *aircraft*, *ship*, *vehicle*)
appear as many fine-grained **variants / types (型号)** — e.g. Boeing-737 vs. A320, destroyer vs. frigate,
specific aircraft and ship models. Real deployments routinely encounter **variants that were never seen
during training**: new aircraft models, foreign-built ships, newly fielded vehicles.

A detector trained on a fixed set of known types tends to **collapse** on these unseen types — either
missing them entirely (recall drop) or mis-assigning them to a seen type (fine-grained confusion).
**VariantGen** studies and improves the ability of an oriented object detector to **generalize to unseen
target types** while preserving discrimination among seen ones.

We formalize this as a **leave-one-variant-out (LOVO)** generalization problem and provide:

- A reproducible training/evaluation pipeline built on **OpenMMLab 2.x (MMDetection / MMRotate)**.
- A **variant-disentangled, part-aware detector** that separates *category-invariant* structure from
  *type-discriminative* cues, improving robustness to unseen types.
- **Leave-one-variant-out** splits and a dedicated **variant generalization metric**.

---

## 2. Problem Formulation / 问题定义

Let a super-category `c` contain a set of fine-grained types `V_c = {v_1, ..., v_K}`.
Training observes a *seen* subset `V_c^{seen} ⊂ V_c`; evaluation includes *unseen* types
`V_c^{unseen} = V_c \ V_c^{seen}`.

We evaluate two complementary objectives:

| Objective | Question | Metric |
|-----------|----------|--------|
| **Super-category robustness** | Are unseen-type objects still *detected* as the right super-category? | `mAP@super` on unseen types |
| **Fine-grained generalization** | How gracefully does fine-grained classification degrade on unseen types? | Variant-Gen score, open-set confusion |

This is distinct from closed-set fine-grained detection (all types known) and from generic domain
generalization (shift is in *scene/sensor*, not in *target type*). See [`docs/`](docs/) for the full
protocol and its relation to the [GrokOOD benchmark](../generalization_benchmark/README.md).

---

## 3. Repository Structure / 目录结构

```
variant_generalization/
├── configs/                         # OpenMMLab-style experiment configs
│   ├── _base_/
│   │   ├── datasets/                # FAIR1M / MAR20 variant dataset configs
│   │   ├── models/                  # base oriented detector (Oriented R-CNN, etc.)
│   │   ├── schedules/               # LR schedules
│   │   └── default_runtime.py
│   ├── variant_baseline/            # vanilla detector (no DG) — reference
│   └── variant_dg/                  # leave-one-variant-out DG experiments
├── src/variantgen/                  # core Python package
│   ├── datasets/                    # fine-grained RS dataset, variant sampler, transforms
│   ├── models/
│   │   ├── backbones/               # DG backbone (e.g. style-augmented Swin)
│   │   ├── necks/                   # part-aware FPN
│   │   ├── detectors/               # variant-disentangled detector
│   │   ├── heads/                   # fine-grained head + variant contrastive head
│   │   └── losses/                  # disentangle / variant-invariant losses
│   ├── engine/                      # custom hooks (style mixup) and DG runner
│   ├── evaluation/                  # leave-one-variant-out eval + variant metric
│   └── utils/                       # registry, t-SNE / confusion visualization
├── tools/
│   ├── train/                       # train.py
│   ├── test/                        # test.py
│   ├── analysis/                    # feature t-SNE, variant confusion matrices
│   └── data_prep/                   # build leave-one-variant-out splits
├── data/                            # symlinked datasets (not committed)
├── checkpoints/                     # released weights (not committed)
├── docs/                            # install / data prep / model zoo
├── requirements.txt
└── setup.py
```

---

## 4. Supported Datasets / 数据集

| Dataset | Super-categories | Fine-grained types | Annotation | Role |
|---------|------------------|--------------------|------------|------|
| **FAIR1M** | 5 | 37 fine-grained classes (plane/ship/vehicle/court/road) | oriented bbox | primary LOVO benchmark |
| **MAR20** | 1 (military aircraft) | 20 aircraft models | oriented bbox | aircraft-type generalization |
| **ShipRSImageNet** | 1 (ship) | 50 ship types (4-level hierarchy) | oriented bbox | ship-type generalization |

Download instructions and the expected `data/` layout are documented in
[`docs/data_preparation.md`](docs/data_preparation.md). Leave-one-variant-out splits are generated with:

```bash
python tools/data_prep/build_variant_split.py \
    --dataset fair1m --hold-out Boeing-787 A220 \
    --out data/splits/fair1m_lovo
```

---

## 5. Installation / 安装

Follows the GrokOOD / OpenMMLab 2.x stack. See [`docs/install.md`](docs/install.md) for details.

```bash
# 1. conda env
conda create -n variantgen python=3.9 -y && conda activate variantgen

# 2. PyTorch (match your CUDA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# 3. OpenMMLab 2.x
pip install -U openmim
mim install mmengine "mmcv>=2.0.0" "mmdet>=3.0.0" "mmrotate>=1.0.0rc1"

# 4. this package (editable)
pip install -r requirements.txt
pip install -e .
```

---

## 6. Getting Started / 快速开始

### Training

```bash
# single GPU
python tools/train/train.py configs/variant_dg/variant_dg_fair1m_leave_one_out.py

# multi GPU (4 cards)
bash tools/train/dist_train.sh \
    configs/variant_dg/variant_dg_fair1m_leave_one_out.py 4
```

### Evaluation (leave-one-variant-out)

```bash
python tools/test/test.py \
    configs/variant_dg/variant_dg_fair1m_leave_one_out.py \
    checkpoints/variant_dg_fair1m.pth \
    --eval variant_gen
```

### Analysis

```bash
# feature space of seen vs. unseen types
python tools/analysis/feature_tsne.py <config> <checkpoint>
# fine-grained confusion on unseen types
python tools/analysis/variant_confusion.py <config> <checkpoint>
```

---

## 7. Method / 方法

The detector decomposes target representation into two streams:

1. **Category-invariant stream** — captures shared geometric/structural cues of a super-category,
   driving the localization and super-category head (robust to unseen types).
2. **Type-discriminative stream** — a part-aware neck + contrastive variant head that captures
   fine-grained distinctions, regularized by a variant-invariant loss so that unseen types fall back
   to a calibrated "near-prototype" rather than a confident wrong type.

Training augments imaging style (sensor/season/illumination) via a **style-mixup hook** so that
type cues are not entangled with scene appearance. See the paper, §3, and the modules under
[`src/variantgen/models/`](src/variantgen/models/).

---

## 8. Model Zoo / 模型库

| Config | Dataset | Held-out types | mAP@super (unseen) | Variant-Gen | Weights |
|--------|---------|----------------|--------------------|-------------|---------|
| `variant_baseline/oriented_rcnn_fair1m` | FAIR1M | — | _TBD_ | _TBD_ | [ckpt]() |
| `variant_dg/variant_dg_fair1m_leave_one_out` | FAIR1M | 5 types | _TBD_ | _TBD_ | [ckpt]() |
| `variant_dg/variant_dg_mar20` | MAR20 | 4 models | _TBD_ | _TBD_ | [ckpt]() |

Full leaderboard in [`docs/model_zoo.md`](docs/model_zoo.md).

---

## 9. Citation / 引用

```bibtex
@article{yang2026variantgen,
  title   = {Fine-Grained Variant Generalization for Remote Sensing Object Detection},
  author  = {Yang, Wenjie and others},
  journal = {arXiv preprint arXiv:xxxx.xxxxx},
  year    = {2026}
}
```

## 10. License / 许可

Released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
For commercial use, contact the corresponding author (wenjiey012@gmail.com).

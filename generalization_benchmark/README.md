# GenBench-RS: A Multi-Dimensional Generalization Benchmark for Remote Sensing Object Detection

> 面向遥感目标检测的**泛化能力多维度评测基准（Multi-Dimensional Generalization Benchmark）**官方源码

[![arXiv](https://img.shields.io/badge/arXiv-xxxx.xxxxx-b31b1b.svg)](https://arxiv.org/abs/xxxx.xxxxx)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

This repository is a sub-project of [**GrokOOD**](../README.md), the open-source toolbox for
Out-of-Distribution (OOD) generalization in remote sensing target detection and recognition.

---

## 1. Overview / 简介

Most remote sensing detectors are reported with a single in-distribution `mAP`, which hides *how* and
*where* a model fails under distribution shift. **GenBench-RS** is a **multi-dimensional benchmark** that
measures a detector's generalization along **independent, controllable axes of shift**, then aggregates
them into an interpretable generalization profile.

Instead of one number, a model is described by a **radar profile** across shift dimensions
(sensor, resolution, geography, season/weather, scale/density, corruption), each reported with both
*absolute* performance and a *robustness gap* relative to its in-distribution score.

GenBench-RS provides:

- A **unified data layer** spanning multiple RS detection datasets (DOTA, DIOR, FAIR1M, NWPU VHR-10, RSOD …).
- A **shift engine** that constructs held-out evaluation slices along each generalization dimension,
  including both *natural* shifts (cross-dataset/region) and *synthetic* shifts (controlled corruptions).
- A **metric suite** beyond mAP: robustness gap, effective robustness, calibration under shift.
- **Standardized protocols** and a **leaderboard** so methods are compared fairly and reproducibly.

---

## 2. Generalization Dimensions / 泛化维度

The benchmark decomposes generalization into orthogonal, separately-evaluable dimensions:

| Dimension | 维度 | Shift source | Example held-out slice |
|-----------|------|--------------|------------------------|
| **Sensor** | 传感器 | optical ↔ SAR / multispectral, platform/satellite change | train optical, test SAR |
| **Resolution / GSD** | 分辨率 | ground sample distance change, up/down-sampling | train 0.5 m, test 2 m |
| **Geographic** | 地理区域 | region / continent / land-cover shift | train Asia, test Europe |
| **Seasonal & Weather** | 季节与天气 | season, cloud, haze, illumination | train clear, test haze/cloud |
| **Scale & Density** | 尺度与密度 | object size distribution, crowding | train sparse, test dense small objects |
| **Corruption** | 退化扰动 | sensor noise, blur, compression, occlusion (synthetic) | 15 corruption types × 5 severities |

Each dimension is a first-class module under [`src/genbench/shifts/`](src/genbench/shifts/) and is
declaratively configured in [`benchmark_suite/dimensions/dimensions.yaml`](benchmark_suite/dimensions/dimensions.yaml).

---

## 3. Repository Structure / 目录结构

```
generalization_benchmark/
├── configs/
│   ├── _base_/                      # runtime defaults
│   └── protocols/                   # one YAML per evaluation protocol
│       ├── protocol_sensor.yaml
│       ├── protocol_geographic.yaml
│       ├── protocol_resolution.yaml
│       └── protocol_full_multidim.yaml
├── src/genbench/                    # core Python package
│   ├── datasets/                    # base RS dataset, multi-source loader, builder
│   ├── shifts/                      # one module per generalization dimension
│   │   ├── sensor_shift.py
│   │   ├── resolution_shift.py
│   │   ├── geographic_shift.py
│   │   ├── seasonal_weather_shift.py
│   │   ├── scale_density_shift.py
│   │   └── corruption_shift.py
│   ├── metrics/                     # mAP, robustness gap, effective robustness, calibration
│   ├── evaluators/                  # per-protocol + cross-dimension evaluators
│   ├── registry/                    # model & dataset registries
│   └── utils/                       # distribution-distance, IO
├── tools/
│   ├── build_benchmark/             # build splits, synthesize corruptions
│   ├── evaluate/                    # run a protocol, evaluate a single model
│   ├── leaderboard/                 # update leaderboard.json
│   └── visualize/                   # radar charts, shift galleries
├── benchmark_suite/                 # the released benchmark artifact
│   ├── dimensions/dimensions.yaml   # declarative dimension definitions
│   ├── splits/                      # generated eval splits (ID file lists)
│   ├── annotations/                 # standardized annotations
│   └── leaderboard.json
├── data/                            # symlinked source datasets (not committed)
├── docs/                            # dimensions / protocols / submission guide
├── requirements.txt
└── setup.py
```

---

## 4. Source Datasets / 源数据集

GenBench-RS does **not** redistribute imagery — it builds shift slices on top of public datasets that
you download separately, then standardizes them through a common loader.

| Dataset | Modality | Used for dimension(s) |
|---------|----------|-----------------------|
| **DOTA-v2.0** | optical | geographic, scale/density, corruption |
| **DIOR** | optical | geographic, resolution |
| **FAIR1M** | optical | scale/density, fine-grained |
| **NWPU VHR-10 / RSOD** | optical | resolution, corruption |
| **SAR-Aircraft / SSDD** | SAR | sensor (optical→SAR) |

See [`docs/dimensions.md`](docs/dimensions.md) for the exact source-to-dimension mapping and the
expected `data/` layout.

---

## 5. Installation / 安装

```bash
conda create -n genbench python=3.9 -y && conda activate genbench
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -U openmim && mim install mmengine "mmcv>=2.0.0" "mmdet>=3.0.0"
pip install -r requirements.txt
pip install -e .
```

---

## 6. Getting Started / 快速开始

### Step 1 — Build the benchmark splits

```bash
# generate held-out evaluation slices for all dimensions
python tools/build_benchmark/build_splits.py \
    --dimensions configs/../benchmark_suite/dimensions/dimensions.yaml \
    --out benchmark_suite/splits

# synthesize controlled corruptions (15 types × 5 severities)
python tools/build_benchmark/synthesize_corruptions.py \
    --src data/dota --out benchmark_suite/splits/corruption
```

### Step 2 — Evaluate your model on a protocol

Register your detector (any MMDetection-compatible model), then:

```bash
# evaluate along a single dimension
python tools/evaluate/run_protocol.py \
    --protocol configs/protocols/protocol_sensor.yaml \
    --model my_detector --checkpoint path/to/weights.pth

# full multi-dimensional sweep
python tools/evaluate/run_protocol.py \
    --protocol configs/protocols/protocol_full_multidim.yaml \
    --model my_detector --checkpoint path/to/weights.pth \
    --out results/my_detector.json
```

### Step 3 — Visualize & submit

```bash
# radar chart of the generalization profile
python tools/visualize/radar_chart.py results/my_detector.json

# add to the leaderboard
python tools/leaderboard/update_leaderboard.py results/my_detector.json
```

---

## 7. Metrics / 评测指标

Each dimension reports more than raw accuracy:

| Metric | 指标 | Definition |
|--------|------|------------|
| **mAP (ID / OOD)** | 域内/域外精度 | standard COCO/oriented mAP on in- vs. out-of-distribution slices |
| **Robustness Gap** | 鲁棒性差距 | `mAP_ID − mAP_OOD` per dimension (lower = more generalizable) |
| **Effective Robustness** | 有效鲁棒性 | OOD gain beyond what ID accuracy alone predicts |
| **mCE** | 平均退化误差 | corruption-averaged error vs. a reference model |
| **Calibration (ECE under shift)** | 偏移下的校准 | confidence reliability on OOD slices |
| **GenScore** | 综合泛化分 | normalized aggregate across all dimensions (see `multidim_aggregator.py`) |

Definitions and aggregation are in [`docs/protocols.md`](docs/protocols.md) and implemented under
[`src/genbench/metrics/`](src/genbench/metrics/).

---

## 8. Leaderboard / 排行榜

The live leaderboard is maintained in
[`benchmark_suite/leaderboard.json`](benchmark_suite/leaderboard.json) and rendered as a per-dimension
table + GenScore ranking. To submit, follow [`docs/submission_guide.md`](docs/submission_guide.md).

| Method | GenScore | Sensor | Resolution | Geographic | Season/Weather | Scale/Density | Corruption |
|--------|----------|--------|------------|------------|----------------|---------------|------------|
| _baseline (Oriented R-CNN)_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

---

## 9. Citation / 引用

```bibtex
@article{yang2026genbenchrs,
  title   = {GenBench-RS: A Multi-Dimensional Generalization Benchmark for Remote Sensing Object Detection},
  author  = {Yang, Wenjie and others},
  journal = {arXiv preprint arXiv:xxxx.xxxxx},
  year    = {2026}
}
```

## 10. License / 许可

Released under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
For commercial use, contact the corresponding author (wenjiey012@gmail.com).

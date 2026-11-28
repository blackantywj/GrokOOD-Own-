<div align="center">
  <p><img src="assets/soar-logo.png" width="950" alt="SOAR — Subclass-Generalizable Object Detection, from seen to unseen vehicle, ship, and aircraft subclasses"></p>
  <h3>Separation and Orthogonal Axis Regularization</h3>
  <p><strong>Towards Subclass-Generalizable Object Detection in Remote Sensing</strong></p>
  <p>
    <a href="#news"><img src="https://img.shields.io/badge/%F0%9F%94%A5-News-orange" alt="Latest news"></a>
    <a href="#method"><img src="https://img.shields.io/badge/Method-SOAR-2f80ed" alt="SOAR method"></a>
    <a href="#results"><img src="https://img.shields.io/badge/Results-SGOD-2ea44f" alt="SGOD results"></a>
    <a href="#training"><img src="https://img.shields.io/badge/Python-3.10-blue?logo=python&amp;logoColor=white" alt="Python 3.10"></a>
    <a href="#installation"><img src="https://img.shields.io/badge/PyTorch-2.9.1-ee4c2c?logo=pytorch&amp;logoColor=white" alt="PyTorch 2.9.1"></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue" alt="Apache 2.0 license"></a>
  </p>
</div>

**SOAR** addresses subclass-generalizable object detection (SGOD): a detector must recognize an unseen subclass under a known superclass label, such as detecting an unseen bus as a *vehicle*. The output label space stays fixed. SOAR adds two complementary training objectives to a SLIP-RS-based detector without adding inference-time computation.

<p align="center">
  <img src="assets/soar-overview.png" width="950" alt="SOAR framework showing InterSep and IntraOrth applied to a shared detector">
</p>
<p align="center"><em>SOAR framework (Figure 3 of the manuscript).</em></p>

<a id="news"></a>

## 🔥 News

- **[2026/11/18]** Added the [dataset download](#data-and-checkpoints) via Baidu Netdisk.
- **[2026/11/18]** Added [benchmark results](#results), a radar overview, and qualitative detection comparisons.
- **[2026/11/18]** Released the SOAR training and evaluation code, reference configuration, and [archived experiments](experiments/manifest.json).

<a id="method"></a>

## 🧠 Method

| Component | What it does |
| --- | --- |
| **InterSep** · Inter-superclass Separation | Samples RoIs by subclass and balances the contrastive loss across superclasses. It separates superclasses without treating every sibling subclass as a positive pair. |
| **IntraOrth** · Intra-superclass Orthogonality | Matches RoIs from different subclasses of the same superclass and penalizes the component of their feature difference along the superclass-specific foreground–background axis. It does not penalize differences in directions orthogonal to that axis. |

The detector objective is `L = L_det + λ_InterSep L_InterSep + λ_IntraOrth L_IntraOrth`. The code uses `SOAR` for the detector registry and `intersep` / `intraorth` in module names, configuration keys and training logs.

<a id="results"></a>

## 🏆 Results

<p align="center">
  <a href="assets/soar-results-radar.pdf">
    <img src="assets/soar-results-radar.png" width="780" alt="Radar chart comparing ten detectors on overall and per-superclass AP, AP50, and AR: seen subclasses on the blue left half, unseen subclasses on the orange right half, and SOAR highlighted in red">
  </a>
</p>
<p align="center">
  <em>Overall and per-superclass performance on seen (left) and unseen (right) subclasses.<br>SOAR is highlighted in red; larger values indicate better performance.</em><br>
  <a href="assets/soar-results-radar.pdf">View vector PDF</a> · <a href="assets/soar-results-radar.png">Full-resolution image</a>
</p>

### 📈 Overall Detection Performance

Overall results from Table 1 of the manuscript on the SGOD benchmark. All values are percentages; **Overall** is the unweighted mean across vehicle, ship, and aircraft. AP averages IoU thresholds from 0.50 to 0.95, AP50 uses IoU 0.50, and AR uses `maxDets=1500`. Seen and unseen subclasses are evaluated separately on the matched test subsets. Bold indicates the best result in each column.

| Method ↗ Code | Venue ↗ Paper | Seen AP | Seen AP50 | Seen AR | Unseen AP | Unseen AP50 | Unseen AR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [YOLO-World](https://github.com/AILab-CVC/YOLO-World) | [CVPR’24](https://arxiv.org/abs/2401.17270) | 15.57 | 25.96 | 41.36 | 22.53 | 35.00 | 50.15 |
| [LAE-DINO](https://github.com/jaychempan/LAE-DINO) | [AAAI’25](https://arxiv.org/abs/2408.09110) | 47.67 | 77.83 | 65.75 | 51.97 | 72.78 | 71.69 |
| [OpenRSD](https://github.com/floatingstarZ/OpenRSD) | [ICCV’25](https://openaccess.thecvf.com/content/ICCV2025/html/Huang_OpenRSD_Towards_Open-prompts_for_Object_Detection_in_Remote_Sensing_Images_ICCV_2025_paper.html) | 35.28 | 66.98 | 63.24 | 30.69 | 52.77 | 65.64 |
| [RemoteSAM](https://github.com/1e12Leon/RemoteSAM) | [ACM MM’25](https://arxiv.org/abs/2505.18022) | 36.51 | 70.94 | 55.80 | 28.92 | 45.78 | 45.00 |
| [SLIP-RS](https://github.com/facias914/SLIP-RS) | [ICML’26](https://arxiv.org/abs/2605.23144) | 45.46 | 69.69 | 63.90 | 42.90 | 67.01 | 63.60 |
| [WeDetect](https://github.com/WeChatCV/WeDetect) | [CVPR’26](https://arxiv.org/abs/2512.12309) | 34.56 | 56.49 | 59.12 | 36.86 | 51.35 | 68.93 |
| [OTA-Det](https://github.com/GT-Wei/OTA-Det) | [ICML’26](https://arxiv.org/abs/2602.07827) | 48.68 | 74.58 | 62.86 | 41.08 | 59.97 | 70.46 |
| [AFSNet](https://github.com/Xidian-AIGroup190726/AFSNet) | [TGRS’24](https://doi.org/10.1109/TGRS.2024.3454355) | 41.32 | 69.36 | 61.34 | 22.99 | 44.37 | 38.94 |
| [MGAM](https://github.com/cszzshi/MGAM) | [TGRS’25](https://doi.org/10.1109/TGRS.2025.3591260) | 60.65 | 88.26 | 73.89 | 46.05 | 63.74 | 65.86 |
| [Strip R-CNN](https://github.com/YXB-NKU/Strip-R-CNN) | [AAAI’26](https://arxiv.org/abs/2501.03775) | 56.33 | 83.30 | 70.46 | 38.13 | 57.21 | 59.69 |
| [VLM4RSDet](https://github.com/cszzshi/VLM4RSDet) | [CVPR’26](https://openaccess.thecvf.com/content/CVPR2026/html/Shi_VLM4RSDet_Collaborative_Optimization_with_Vision-Language_Model_for_Enhancing_Remote_Sensing_CVPR_2026_paper.html) | 64.83 | 90.20 | 75.57 | 46.52 | 66.10 | 65.37 |
| [LEVIRDet](https://github.com/QinzheYang/LEVIRDet-release) | [arXiv’26](https://arxiv.org/abs/2606.25312) | 71.30 | 91.65 | **83.14** | 62.06 | 75.27 | 80.98 |
| **[SOAR (Ours)](https://github.com/blackantywj/SOAR)** | This work | **75.06** | **95.15** | 82.96 | **65.59** | **87.90** | **82.29** |

SOAR improves overall AP over LEVIRDet by **3.76 points on seen subclasses** and **3.53 points on unseen subclasses**. The SLIP-RS row reports the original model; the retrained detector without either regularizer is reported separately as Base in the manuscript's ablation study.

### 🖼️ Qualitative Results

<p align="center">
  <a href="assets/soar-qualitative.png"><img src="assets/soar-qualitative.png" width="950" alt="Detection comparisons for seen and unseen vehicle, ship, and aircraft subclasses, with columns for Ground Truth, VLM4RSDet, SLIP-RS, LEVIRDet, and SOAR"></a>
</p>
<p align="center"><em>Qualitative comparisons cropped from Figure 6 of the manuscript. Top: seen subclasses; bottom: unseen subclasses. “Ours” denotes SOAR. Click the image for full resolution.</em></p>

The examples include small targets, objects near image boundaries, and variation in subclass appearance. In the unseen vehicle example, SOAR detects the tractor missed by the compared detectors; in the unseen ship example, it detects the lower-left vessel without the duplicate predictions and false positive shown for VLM4RSDet.

<a id="installation"></a>

## 🔧 Installation

Use Python 3.10, PyTorch 2.9.1, torchvision 0.24.1, and MMCV-full 1.7.2. Install an MMCV-full build that matches your PyTorch/CUDA environment, or build it against that environment. The repository uses its bundled detector code rather than an installed MMDetection 3.x package.

```bash
conda create -n soar python=3.10
conda activate soar
# Install matching PyTorch, torchvision and MMCV-full builds first.
pip install -r source_snapshot/requirements/runtime.txt ftfy regex tqdm
```

<a id="data-and-checkpoints"></a>

## 📦 Data and Checkpoints

The paper's SGOD benchmark has **117 subclasses** (**25 unseen**) under three detection labels: vehicle, ship, and aircraft. The matched evaluation uses 7,615 images: 4,583 seen and 3,032 unseen.

| Resource | Download | Extraction code |
| --- | --- | :---: |
| `transport_open_set.tar.gz` | [Baidu Netdisk / 百度网盘](https://pan.baidu.com/s/1lnLDYTeOEuggA64l1TtVAg?pwd=t6jd) | `t6jd` |
| Baseline checkpoint (`checkpoint.pth`) | [Baidu Netdisk / 百度网盘](https://pan.baidu.com/s/1RPco5zSRgdbM68Lu0SHMWQ?pwd=xq5a) | `xq5a` |
| SOAR checkpoint (`checkpoint.pth`) | [Baidu Netdisk / 百度网盘](https://pan.baidu.com/s/1pSFT8imSTZwo35JYsOcJBg?pwd=zf7p) | `zf7p` |

After extracting the dataset, update the image and annotation paths in your local configuration. To evaluate a checkpoint, pass its path to `--checkpoint` and use the configuration for that model (see [Evaluation](#evaluation)). Training requires the original SLIP-RS initialization and text-encoder weights, the SGOD annotations and images, and the axis/cache artifacts specified in the configuration. See [reproduction notes](docs/reproduction.md) for the path checklist.

<a id="training"></a>

## 🚀 Training

Copy [the reference config](config.py) to `config.local.py` and set the external paths for your machine. Then run:

```bash
CUDA_VISIBLE_DEVICES=0,1 CONFIG="$PWD/config.local.py" \
  WORK_DIR="$PWD/work_dirs/soar" bash train.sh
```

The reference config is a single-head SOAR run with 16 InterSep RoIs per image, loss weights 0.4 and 0.05, and 1,000 IntraOrth warmup steps. It is an archived run configuration, not a claim that this specific configuration reproduces every result in the paper. The [experiment manifest](experiments/manifest.json) indexes the archived variants.

<a id="evaluation"></a>

## 📊 Evaluation

Run matched inference once, then score the predictions separately on seen and unseen subclasses:

```bash
export PYTHONPATH="$PWD/source_snapshot:$PWD/source_snapshot/CLIP:$PWD/source_snapshot/tools:$PWD/code"

python code/evaluate_matched.py \
  --config "$PWD/config.local.py" --checkpoint /path/to/checkpoint.pth \
  --annotation /path/to/matched_union.json --images-root /path/to/test/images \
  --output-dir work_dirs/matched

python code/score_matched.py work_dirs/matched \
  --union-annotation /path/to/matched_union.json \
  --seen-annotation /path/to/seen.json --unseen-annotation /path/to/unseen.json
```

Add `--device cpu --smoke` to the inference command for a single-image check. Do not run full scoring on smoke predictions. See [reproduction notes](docs/reproduction.md) for details.

<a id="code-map"></a>

## 🗂️ Code Map

| Path | Purpose |
| --- | --- |
| [`code/soar.py`](code/soar.py) | Shared-head SOAR detector and loss integration |
| [`code/intersep_ablation.py`](code/intersep_ablation.py), [`source_snapshot/transport_migration/roi_contrastive.py`](source_snapshot/transport_migration/roi_contrastive.py) | Grouped RoI sampling and InterSep loss |
| [`code/allfine_withinmajor.py`](code/allfine_withinmajor.py), [`code/singlehead_class_axis_hook.py`](code/singlehead_class_axis_hook.py) | IntraOrth pairing, balanced aggregation, and class-axis refresh |
| [`source_snapshot/mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py`](source_snapshot/mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py) | RoI box head and IntraOrth objective |
| [`config.py`](config.py), [`experiments/manifest.json`](experiments/manifest.json) | Reference configuration and archived ablations |

<a id="acknowledgements"></a>

## 🙏 Acknowledgements

The detector implementation builds on [SLIP-RS](reference/SLIP-RS.md), MMDetection and CLIP. See [LICENSE](LICENSE) and the [CLIP license](source_snapshot/CLIP/LICENSE).

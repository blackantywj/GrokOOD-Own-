# Out-of-Distribution Object Detection in Remote Sensing Imagery: A Comprehensive Survey
## Official Open-Source Repository

[![arXiv](https://img.shields.io/badge/arXiv-xxxx.xxxxx-b31b1b.svg)](https://arxiv.org/abs/xxxx.xxxxx)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![GitHub Stars](https://img.shields.io/github/stars/your-username/RS-OOD-Detection-Survey?style=social)](https://github.com/your-username/RS-OOD-Detection-Survey/stargazers)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

---

## Overview
This repository hosts the official open-source materials for our survey paper *Out-of-Distribution Object Detection in Remote Sensing Imagery: A Comprehensive Survey*.

To our knowledge, this is the first systematic survey focused exclusively on OOD object detection tailored to the unique challenges of remote sensing data. Unlike general computer vision (CV) surveys on OOD detection, our work and this repository center on the specific constraints of remote sensing imagery—including extreme scale variations, multi-sensor inputs, complex geographic and environmental distribution shifts, and the needs of real-world deployment in critical domains like disaster response, land use monitoring, and national security.

This repository is designed to serve as a centralized, living resource for researchers and engineers working on robust remote sensing object detection. We maintain a curated bibliography, standardized benchmarking tools, reproducible baseline implementations, and supporting utilities to lower the barrier to entry for the field and enable fair, consistent comparison across methods.

---

## Background and Motivation
Modern object detection models for remote sensing imagery almost universally rely on the closed-set, independent and identically distributed (IID) assumption: that training and test data come from the same underlying distribution, and all classes of interest are known and annotated upfront.

In real-world deployment, this assumption rarely holds. Models frequently encounter distribution shifts from changes in sensor type, imaging altitude, geographic region, season, weather, or illumination, as well as entirely unseen object classes. These out-of-distribution inputs routinely cause catastrophic drops in detection performance, unreliable predictions, and safety risks in high-stakes applications.

While OOD detection has been widely studied in general CV, remote sensing imagery presents fundamental, domain-specific challenges that are not addressed by standard natural image methods:
| Aspect                  | Natural Image OOD Detection | Remote Sensing OOD Detection |
|-------------------------|-------------------------------|--------------------------------|
| Imaging Characteristics | Ground-level, RGB-dominant, moderate scale variation | Overhead/off-nadir, multi-modal (multi/hyperspectral, SAR, thermal), extreme scale variation, high density of small objects |
| Sources of Shift        | Primarily style, lighting, or class distribution changes | Complex, compound shifts from altitude, sensor, geography, season, resolution, cloud cover, and electromagnetic interference |
| Deployment Constraints  | General-purpose compute, static single-frame inference | Onboard edge compute limits, large-format wide-swath imagery, real-time processing needs, few-shot/zero-shot scenarios, long-term time-series monitoring |
| Core Technical Hurdles  | Unseen class detection, single-distribution shift robustness | Small object OOD miss detection, compound shift disentanglement, multi-modal OOD generalization, performance retention under extreme conditions, model interpretability |

Existing surveys either focus on OOD detection for natural images (largely ignoring remote sensing-specific constraints) or cover closed-set remote sensing object detection (with only superficial treatment of OOD robustness). This gap has led to fragmented research, inconsistent evaluation protocols, and limited reproducibility across the field.

### Key Contributions of the Survey
1.  Formalized the task definition, taxonomy, and evaluation metrics for OOD object detection in remote sensing, clarifying its boundaries and relationships to related tasks like domain adaptation, open-world detection, and anomaly detection.
2.  Systematically categorized and reviewed existing methods into a 5-axis framework: data-driven, architecture-based, training strategy-focused, post-hoc calibration, and multi-modal fusion approaches, with analysis of their domain-specific tradeoffs.
3.  Established a unified benchmarking protocol for remote sensing OOD detection, with a comprehensive summary of existing datasets and standardized performance comparisons across mainstream baselines.
4.  Identified core unresolved challenges in the field and outlined high-impact future research directions.
5.  Built this living open-source repository to centralize resources and keep the community updated on the latest advances.

---

## Survey Paper Structure
The full survey paper is organized as follows, with corresponding supporting materials hosted in this repository:
| Chapter | Title | Core Content |
|---------|-------|--------------|
| 1 | Introduction | Research background, real-world applications, core scientific questions, and scope of the survey |
| 2 | Core Concepts & Task Definition | Formal mathematical formulation of remote sensing OOD detection, taxonomy of distribution shifts, standardized evaluation metrics, and delineation from related tasks |
| 3 | Methodological Review & State of the Art | Systematic breakdown of existing methods by our 5-axis framework, with detailed analysis of core innovations, remote sensing-specific adaptations, performance, and limitations |
| 4 | Datasets & Evaluation Protocols | Comprehensive summary of existing datasets, standardized benchmarking setups, and head-to-head performance comparisons of mainstream baselines |
| 5 | Open Challenges | In-depth analysis of unresolved technical and practical bottlenecks in the field |
| 6 | Future Research Directions | Highlighted high-potential research directions to advance the field |
| 7 | Conclusion | Summary of key takeaways and long-term outlook for remote sensing OOD detection |

---

## Repository Contents
All resources in this repository are organized to support both new and experienced researchers in the field:
1.  **Curated Bibliography**
    - A complete, categorized list of core papers in the field, sorted by methodology, publication year, and venue
    - BibTeX file for all cited works, compatible with common reference managers
    - A curated "getting started" reading list for newcomers to the field
    - Location: `docs/bibliography/`

2.  **Benchmark Suite & Datasets**
    - A comprehensive summary of remote sensing OOD detection datasets, with download links, sensor details, shift types, and use cases
    - Unified data loading and preprocessing pipelines compatible with mainstream remote sensing datasets (DOTA, DIOR, NWPU VHR-10, RSOD, and dedicated OOD benchmarks)
    - Standardized evaluation code to generate consistent, comparable performance metrics
    - Location: `datasets/` and `benchmark/`

3.  **Reproducible Baseline Implementations**
    - Unified PyTorch implementations of mainstream remote sensing OOD detection methods, with compatibility for MMDetection and YOLO family frameworks
    - Pre-trained model weights and one-click training/inference scripts
    - Detailed reproduction guides with fixed hyperparameters to ensure consistent results
    - Location: `models/` and `configs/`

4.  **Visualization & Utility Tools**
    - Code to reproduce all figures and visualizations from the survey paper
    - A lightweight tool for batch inference and visualization of OOD detection results on large-format remote sensing imagery
    - Utilities for quantifying distribution shift between datasets
    - Location: `tools/`

5.  **Supplementary Materials**
    - Presentation slides and poster templates for the survey
    - A living FAQ document addressing common questions in the field
    - Step-by-step tutorials for setting up experiments and reproducing baseline results
    - Location: `docs/supplementary/`

---

## Getting Started
### Prerequisites
- Python 3.8+
- PyTorch 1.12+
- CUDA 11.3+ (for GPU acceleration)

### Installation
```bash
# Clone the repository
git clone https://github.com/your-username/RS-OOD-Detection-Survey.git
cd RS-OOD-Detection-Survey

# Install dependencies
pip install -r requirements.txt
```

### Quick Start Guides
- **New to the field?** Start with the [Getting Started Guide](docs/getting_started.md) and Chapters 1-2 of the survey paper.
- **Dataset setup:** Follow the [Dataset Documentation](datasets/README.md) to download and configure datasets.
- **Run benchmark evaluation:** Use the one-click script:
  ```bash
  python benchmark/run_evaluation.py --config configs/benchmark_default.yaml
  ```
- **Reproduce baselines:** See the [Reproduction Guide](docs/reproduction_guide.md) for step-by-step instructions.
- **Contribute to the repository:** Read the [Contributing Guidelines](CONTRIBUTING.md) before submitting a pull request.

---

## Citation
If you use this survey, code, or resources in your work, please cite our paper:
```bibtex
@article{yourname2026rsoodsurvey,
  title={Out-of-Distribution Object Detection in Remote Sensing Imagery: A Comprehensive Survey},
  author={},
  journal={arXiv preprint arXiv:xxxx.xxxxx},
  year={2026}
}
```

---

## Contributing & Acknowledgments
We welcome contributions from the community, including additions of new papers, bug fixes, improvements to the benchmark suite, and updates to documentation. Please review our [Contributing Guidelines](CONTRIBUTING.md) before submitting a pull request.

We thank all researchers working in remote sensing OOD detection, as well as the authors of the open datasets and codebases referenced in this work.

---

## License
This work is licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/). For commercial use, please contact the corresponding author.

---

## Contact
- Corresponding Author: [Wenjie Yang] | Email: [wenjiey012@gmail.com]
- Issues & Feedback: Please submit via [GitHub Issues](https://github.com/blackantywj/GrokOOD/issues)

---

## Changelog
- v1.0.0 (May 5, 2026): Initial release, aligned with the survey preprint. Includes full bibliography, benchmark suite, baseline implementations, and supporting documentation.
- This repository will be updated regularly to track the latest advances in the field.
# GrokOOD

**Out-of-distribution generalization for remote sensing object detection and recognition.** A detector trained on clear aerial imagery may miss familiar objects when the image resolution changes. It may also miss an unfamiliar type of vehicle even when the sensor stays the same. GrokOOD brings together research on both questions: what changes in the **imagery**, and what changes in the **objects** a detector must recognize.

## Explore the projects

| Project | Research question | Available here |
| --- | --- | --- |
| [GenBench-RS](generalization_benchmark/README.md) | How does detection performance change with sensor, resolution, geography, weather, object scale and density, or image corruption? | Benchmark design, proposed metrics, and a code scaffold. |
| [VariantGen](variant_generalization/README.md) | When one object variant is held out during training, can an oriented detector still localize it and distinguish among the variants it has seen? | Leave-one-variant-out protocol description and a code scaffold. |
| [SOAR](SOAR/README.md) | Can a detector recognize an unseen subclass under a familiar label, such as a previously unseen bus as a *vehicle*? | Training and evaluation code, dataset and checkpoint links, and reported results. |
| [Survey](review/README.md) | How do distribution shifts in remote sensing differ, and how are they evaluated? | Overview of the field, its terminology, and the survey outline. |

## Run an experiment with SOAR

SOAR (*Separation and Orthogonal Axis Regularization*) builds on SLIP-RS. Its two training objectives, InterSep and IntraOrth, separate superclasses while limiting how much subclass differences affect foreground–background discrimination. The detector keeps the same output labels and adds no inference-time computation.

1. Follow the [SOAR installation guide](SOAR/README.md#installation) from the `SOAR/` directory. It uses the bundled detector code and MMCV-full 1.7.2.
2. Download the [dataset and matching checkpoint](SOAR/README.md#data-and-checkpoints). The [reproduction notes](SOAR/docs/reproduction.md) list the paths and assets needed for a local configuration.
3. Follow the [matched evaluation procedure](SOAR/README.md#evaluation) to score seen and unseen subclasses separately, or use the [training guide](SOAR/README.md#training) to train a model.

On the SGOD benchmark, SOAR reports **75.06% overall AP on seen subclasses** and **65.59% on unseen subclasses**, averaged across vehicle, ship, and aircraft. The [results table and detection examples](SOAR/README.md#results) show how those scores compare with other detectors.

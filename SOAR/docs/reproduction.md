# Reproducing SOAR Experiments

## Local paths

Copy `config.py` to a new file and configure:

- `text_encoder_checkpoint` and `model.text_encoder.checkpoint`: initial text-encoder weights.
- `load_from`: the original SLIP-RS checkpoint or the intended initialization.
- `data.train`, `data.val`, and `data.test`: image roots and annotation files; `transport_subset_audit`: the corresponding validation split audit.
- `model.domain_mapping_path`: the fine-class mapping. The reference `domain_mapping.json` is included.
- `model.roi_head.bbox_head.dosl_visual_axis_path` and `class_axis_path`: precomputed axis tensors used by the box head.
- `SingleHeadClassAxisRefreshHook`: set `cache`, `hard_cache`, `axis_path`, and `config` for your run. Point `config` at the configuration you are actually training with.

Use `WORK_DIR` or `--work-dir` to choose a new output directory for each run. The source and configurations retain external paths to archived SLIP-RS inputs for provenance; the referenced inputs are not mirrored here. Old serialized checkpoint keys for the two objectives are mapped to the new names when loaded. Use the SOAR config and Python module names for new runs.

## Archived ablations

List the available runs and reconstruct one in a new directory:

```bash
python scripts/materialize_experiment.py --list
python scripts/materialize_experiment.py <experiment> work_dirs/replay

EXPERIMENT_ROOT="$PWD/work_dirs/replay" CONFIG=/path/to/replay_config.py \
  WORK_DIR="$PWD/work_dirs/replay_training" bash train.sh
```

The included archive starts with the single-head baseline at `20261109_093239` (November 9, 2026, 09:32:39). Historical directories store source-file differences from the reference and the matched evaluation results. The manifest records the original SLIP-RS source paths separately from the renamed run IDs. Historical launchers under `reference/` still assume their original asset and directory layout.

Archived runs reached at least two full training epochs in the original logs. In addition to the baseline and runs that exceeded it on both Seen and Unseen macro AP with 500 warmup steps for each enabled auxiliary loss, the archive includes four IntraOrth-only fixed-three-class-mean weight variants with no IntraOrth warmup. Optimizer learning-rate warmup is separate. The root configuration remains available as a code reference.

## Matched evaluation

Each archived run includes `matched_best/metrics_seen.json` and `matched_best/metrics_unseen.json` from its best Polyak checkpoint, selected by test5 all AP. The archive does not include training logs, predictions, or checkpoints.

The union annotations determine inference order. Seen and unseen scores are calculated by splitting the union predictions by image ID. Non-target fine labels are treated as ignored GT at ordinary IoU; predictions are not filtered using GT labels. Both partitions have 1,926 vehicle, 594 ship, and 3,676 aircraft targets. AR is reported at `maxDets=1500`.

The class groups are supplied in `reference/evaluation_groups.json`. Set `SOAR_EVAL_GROUPS` to use a different grouping file. The historical protocol is documented in `reference/EVALUATION_7615.md`.

## Results and figure provenance

`assets/soar-results-radar.pdf` is an unchanged copy of the supplied `radar_left_panel.pdf`. The README displays `assets/soar-results-radar.png`, rendered from its single page at 2,400 pixels on the longest side, with the complete labels and legend retained. The chart compares ten selected detectors on overall and per-superclass AP, AP50, and AR, with seen subclasses on the left and unseen subclasses on the right. The original vector PDF is linked alongside the preview.

The README's overall detection table transcribes the Seen/Unseen Overall columns of Table 1 in the supplied manuscript, `7529_Towards_Subclass_Generali (3).pdf` (page 6). These are manuscript-reported results, not measurements from a new evaluation of the archived root configuration. Overall is the unweighted mean across the three superclasses; values are percentages. The original SLIP-RS model in Table 1 is distinct from the retrained Base detector in Table 2.

`assets/soar-overview.png` is a crop of Figure 3 from the same manuscript. `assets/soar-qualitative.png` crops Figure 6 on page 8, retaining all five method columns and all six seen/unseen superclass rows, including the original boxes, labels, and zoomed regions. It was rendered at 400 DPI and cropped to `(316, 70, 554, 349)` in PDF points measured from the page's top-left corner. Only the surrounding page content was removed. The PDF itself is not included.

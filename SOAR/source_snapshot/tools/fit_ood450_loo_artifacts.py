"""Fit fold-local TRAIN visual-axis and private-group artifacts.

This is the GPU-producing half of the OOD-450 leave-group-out artifact
boundary.  It reads only ``cfg.data.train`` from an explicitly fold-scoped
config, bootstraps the fixed detector in FP32/eval mode, and writes two
non-overwriting files:

* ``visual_axis.pth``: the frozen vehicle-versus-hard-background visual axis;
* ``private_group_basis.json``: source-group means, rank-2 private basis, and
  the four-dimensional detector task basis.

The historical hard-background procedure is reused verbatim from
``build_hard_negative_visual_axis``: RPN objectness top-16 proposals whose
IoU with every GT box is zero, equal image contribution for negative means,
and equal merged-group contribution for positive means.  No model update,
test annotation, held-out image, or checkpoint is produced by this tool.
"""

from __future__ import annotations

import argparse
import copy
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
from types import SimpleNamespace
from typing import Any, Mapping

import mmcv
import numpy as np
import torch
import torch.nn.functional as F
from mmcv import Config
from mmcv.runner import load_checkpoint

from mmdet.models import build_detector

# These imports deliberately reuse the reference extraction and hard-negative
# implementation.  The script is normally launched with ``tools`` on
# PYTHONPATH (as the training launchers do); the fallback keeps direct module
# execution from the repository root equally explicit.
try:
    from build_hard_negative_visual_axis import (
        load_coco_boxes,
        resize_norm_pad,
        roi_embeddings,
        select_hard_background,
    )
    from probe_training_subspace import private_group_basis
except ImportError:  # pragma: no cover - only for unusual direct imports
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_hard_negative_visual_axis import (
        load_coco_boxes,
        resize_norm_pad,
        roi_embeddings,
        select_hard_background,
    )
    from probe_training_subspace import private_group_basis


ROOT = Path(__file__).resolve().parents[1]
RAW_TO_GLOBAL_GROUP = (0, 0, 1, 2, 3)
GROUP_NAMES = ("car+suv", "van", "truck", "bus")
RAW_NAMES = ("car", "suv", "van", "truck", "bus")
FOLD_SPECS = {
    "van": {"heldout_group_id": 1, "source_group_ids": (0, 2, 3)},
    "truck": {"heldout_group_id": 2, "source_group_ids": (0, 1, 3)},
    "bus": {"heldout_group_id": 3, "source_group_ids": (0, 1, 2)},
}
DEFAULT_HARD_BACKGROUND_PER_IMAGE = 16
DEFAULT_BG_IOU_THR = 0.0
BOOTSTRAP_INTRAORTH_MODE = "matched_square"
SEED = 3407


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return _jsonable(value.detach().cpu().tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _strict_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float) and np.isfinite(value) and value.is_integer():
        return int(value)
    return None


def _normal_name(value: Any) -> str:
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def _resolve_config_path(config_path: Path, value: Any) -> Path:
    """Resolve a train annotation/image path without consulting val/test."""

    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path.resolve()
    candidates = (
        (config_path.parent / path).resolve(),
        (ROOT / path).resolve(),
        Path.cwd().joinpath(path).resolve(),
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _provenance_paths(
    config_path: Path,
    annotation_path: Path,
    checkpoint_path: Path,
    cfg: Config,
) -> dict[str, Path]:
    """Return every input/source file whose bytes affect this fit.

    These paths are deliberately assembled before detector construction.  A
    final hash-only audit would not prove that a source file or checkpoint was
    unchanged while the model was being built or the fold was being scanned.
    """

    paths = {
        "config": config_path,
        "annotation": annotation_path,
        "checkpoint": checkpoint_path,
        "axis_builder": Path(__file__).resolve().parent /
        "build_hard_negative_visual_axis.py",
        "private_basis_builder": Path(__file__).resolve().parent /
        "probe_training_subspace.py",
        "fit_tool": Path(__file__).resolve(),
        "detector_source": ROOT / "mmdet/models/SLIP_RS/slip_rs.py",
        "bbox_head_source": ROOT /
        "mmdet/models/SLIP_RS/slip_rs_fcbbox_head.py",
        "roi_head_source": ROOT /
        "mmdet/models/SLIP_RS/slip_rs_roi_head.py",
        "text_encoder_source": ROOT /
        "mmdet/models/SLIP_RS/clip_text_encoder.py",
        "backbone_source": ROOT / "mmdet/models/backbones/convnext.py",
        "rpn_head_source": ROOT / "mmdet/models/dense_heads/rpn_head.py",
        "slip_rs_registry_source": ROOT /
        "mmdet/models/SLIP_RS/__init__.py",
    }
    text_cfg = cfg.model.get("text_encoder", {})
    text_checkpoint = text_cfg.get("checkpoint") if text_cfg else None
    if text_checkpoint:
        paths["text_encoder_checkpoint"] = _resolve_config_path(
            config_path, text_checkpoint)
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "fit provenance input/source file(s) missing: " + ", ".join(missing))
    return {name: path.resolve() for name, path in paths.items()}


def _hash_paths(paths: Mapping[str, Path]) -> dict[str, str]:
    return {name: _sha256(path) for name, path in paths.items()}


def _assert_hashes_unchanged(
    paths: Mapping[str, Path], before: Mapping[str, str]
) -> None:
    """Fail closed if any fit input/source changed during the run."""

    changed = []
    for name, path in paths.items():
        if not path.is_file():
            changed.append(f"{name} missing ({path})")
            continue
        after = _sha256(path)
        if after != before.get(name):
            changed.append(f"{name} changed ({path})")
    if changed:
        raise RuntimeError(
            "fit provenance input/source changed during extraction: " +
            "; ".join(changed))


def _fold_spec(fold: str) -> dict[str, Any]:
    try:
        raw = FOLD_SPECS[str(fold).strip().lower()]
    except KeyError as exc:
        raise ValueError("fold must be one of van, truck, bus") from exc
    heldout = int(raw["heldout_group_id"])
    source = tuple(int(value) for value in raw["source_group_ids"])
    heldout_raw = [
        raw_id for raw_id, group_id in enumerate(RAW_TO_GLOBAL_GROUP)
        if group_id == heldout
    ]
    source_raw = [
        raw_id for raw_id, group_id in enumerate(RAW_TO_GLOBAL_GROUP)
        if group_id in source
    ]
    return dict(
        name=str(fold).strip().lower(),
        heldout_group_id=heldout,
        heldout_group=GROUP_NAMES[heldout],
        source_group_ids=list(source),
        heldout_raw_domain_ids=heldout_raw,
        source_raw_domain_ids=source_raw,
        raw_domain_names=list(RAW_NAMES),
        merge_map=list(RAW_TO_GLOBAL_GROUP),
        group_names=list(GROUP_NAMES),
    )


def _validate_train_scope(annotation_path: Path, fold: str) -> dict[str, Any]:
    """Validate the explicit fold annotation before any model/image read."""

    spec = _fold_spec(fold)
    try:
        payload = json.loads(annotation_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read fold annotation {annotation_path}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("fold annotation root must be a mapping")
    images = payload.get("images")
    annotations = payload.get("annotations")
    if not isinstance(images, list) or not isinstance(annotations, list):
        raise ValueError("fold annotation must contain images/annotations lists")

    image_ids: set[int] = set()
    image_names: set[str] = set()
    for image in images:
        if not isinstance(image, Mapping):
            raise ValueError("fold image records must be mappings")
        image_id = _strict_int(image.get("id"))
        if image_id is None or image_id in image_ids:
            raise ValueError("fold image IDs must be unique integers")
        image_ids.add(image_id)
        file_name = image.get("file_name", image.get("filename", ""))
        if isinstance(file_name, str):
            image_names.add(file_name)

    category_names = {}
    for category in payload.get("categories", []):
        if not isinstance(category, Mapping):
            continue
        category_id = _strict_int(category.get("id"))
        name = category.get("name")
        if category_id is not None and isinstance(name, str):
            category_names[category_id] = name

    raw_counts = Counter()
    group_counts = Counter()
    group_images: dict[int, set[int]] = defaultdict(set)
    invalid_rows = []
    heldout_rows = []
    unknown_image_rows = []
    freight_rows = []
    for index, annotation in enumerate(annotations):
        if not isinstance(annotation, Mapping):
            raise ValueError("fold annotation records must be mappings")
        image_id = _strict_int(annotation.get("image_id"))
        if image_id not in image_ids:
            unknown_image_rows.append(index)
        domain_id = _strict_int(annotation.get("domain_id"))
        if domain_id is None or not 0 <= domain_id < len(RAW_TO_GLOBAL_GROUP):
            invalid_rows.append(index)
            continue
        group_id = RAW_TO_GLOBAL_GROUP[domain_id]
        raw_counts[RAW_NAMES[domain_id]] += 1
        group_counts[GROUP_NAMES[group_id]] += 1
        if image_id is not None:
            group_images[group_id].add(image_id)
        if group_id == spec["heldout_group_id"]:
            heldout_rows.append(index)
        label_values = [
            category_names.get(_strict_int(annotation.get("category_id")), ""),
            annotation.get("domain_name", ""),
            annotation.get("source_class", ""),
            annotation.get("orig_class", ""),
            annotation.get("class_name", ""),
        ]
        if any(_normal_name(value) == "freight_car" for value in label_values):
            freight_rows.append(index)

    checks = {
        "heldout_group_absent_from_train": not heldout_rows,
        "freight_labels_absent_from_train": not freight_rows,
        "no_invalid_domain_rows": not invalid_rows,
        "no_unknown_image_references": not unknown_image_rows,
        "exact_source_groups_present": sorted(group_images) == sorted(
            spec["source_group_ids"]),
    }
    if not all(checks.values()):
        failed = [name for name, passed in checks.items() if not passed]
        raise ValueError(
            f"fold annotation failed source-only checks: {', '.join(failed)}")
    return dict(
        path=str(annotation_path.resolve()),
        sha256=_sha256(annotation_path),
        image_count=len(image_ids),
        annotation_count=len(annotations),
        image_ids=sorted(image_ids),
        image_filenames=sorted(image_names),
        group_image_counts={
            GROUP_NAMES[group_id]: len(group_images[group_id])
            for group_id in range(len(GROUP_NAMES))
        },
        group_gt_counts={name: int(group_counts[name]) for name in GROUP_NAMES},
        raw_domain_gt_counts={name: int(raw_counts[name]) for name in RAW_NAMES},
        heldout_row_count=len(heldout_rows),
        freight_row_count=len(freight_rows),
        checks=checks,
    )


def _bootstrap_model_config(cfg: Config):
    """Build a base FP32 detector config without source-only artifacts."""

    model_cfg = copy.deepcopy(cfg.model)
    model_cfg["type"] = "SLIP_RS"
    # The source-group detector obtains global IDs from the head artifact;
    # the bootstrap detector does not accept a detector-level source-ID kwarg.
    model_cfg.pop("source_group_ids", None)
    if "pretrained" in model_cfg:
        model_cfg["pretrained"] = None
    backbone = model_cfg.get("backbone")
    if backbone is not None:
        if "pretrained" in backbone:
            backbone["pretrained"] = None
        if "pretrain" in backbone:
            backbone["pretrain"] = None
    roi_head = model_cfg.get("roi_head")
    if roi_head is None or roi_head.get("bbox_head") is None:
        raise ValueError("config model must define roi_head.bbox_head")
    bbox_head = roi_head["bbox_head"]
    bbox_head["type"] = "SLIP_RS_FCBBoxHead"
    bbox_head.pop("private_group_basis_path", None)
    bbox_head["use_dosl"] = False
    bbox_head["dosl_visual_axis_path"] = None
    # DoSL is disabled for fitting; retain the fixed mode only so the
    # bootstrap head cannot accidentally enter a legacy/default dispatch if a
    # caller later enables it while debugging this tool.
    bbox_head["dosl_intraorth_mode"] = BOOTSTRAP_INTRAORTH_MODE
    return model_cfg


def _set_deterministic(seed: int) -> str:
    cublas = os.environ.get("CUBLAS_WORKSPACE_CONFIG", "")
    if not cublas:
        raise RuntimeError(
            "CUBLAS_WORKSPACE_CONFIG must be supplied by the launcher "
            "(expected :4096:8 or :16:8)")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    return cublas


def _write_json_nonoverwriting(path: Path, payload: Mapping[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(_jsonable(payload), stream, indent=2,
                  ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _fit(args: argparse.Namespace) -> dict[str, Any]:
    config_path = Path(args.config).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(
            f"refusing to overwrite existing output directory: {output_dir}")
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not torch.cuda.is_available():
        raise RuntimeError("visual-axis/private-bank fitting requires CUDA")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("--device must name a CUDA device")

    spec = _fold_spec(args.fold)
    cfg = Config.fromfile(str(config_path))
    train_cfg = cfg.data.train
    if "ann_file" not in train_cfg or "img_prefix" not in train_cfg:
        raise ValueError("cfg.data.train must define ann_file and img_prefix")
    annotation_path = _resolve_config_path(config_path, train_cfg.ann_file)
    image_prefix = _resolve_config_path(config_path, train_cfg.img_prefix)
    if not annotation_path.is_file():
        raise FileNotFoundError(annotation_path)
    if not image_prefix.is_dir():
        raise FileNotFoundError(image_prefix)
    annotation_audit = _validate_train_scope(annotation_path, args.fold)

    # Verify the fixed global map in the incoming fold config, but do not read
    # cfg.data.val or cfg.data.test at any point.
    configured_head = cfg.model.roi_head.bbox_head
    configured_map = configured_head.get(
        "dosl_domain_group_map", list(RAW_TO_GLOBAL_GROUP))
    if list(configured_map) != list(RAW_TO_GLOBAL_GROUP):
        raise ValueError("fold config must preserve raw-to-global group map")

    # Freeze all bytes consumed by the fit before constructing the detector.
    # In particular this captures the fixed detector/text initialization and
    # the helper/model implementations used by the extraction path.
    provenance_paths = _provenance_paths(
        config_path, annotation_path, checkpoint_path, cfg)
    hashes = _hash_paths(provenance_paths)

    cublas = _set_deterministic(SEED)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir()

    model_cfg = _bootstrap_model_config(cfg)
    model = build_detector(
        model_cfg,
        train_cfg=cfg.get("train_cfg"),
        test_cfg=cfg.get("test_cfg"),
    )
    model.init_weights()
    load_checkpoint(model, str(checkpoint_path), map_location="cpu")
    torch.cuda.set_device(device)
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    if int(model.roi_head.bbox_head.fc_cls.out_features) != 512:
        raise ValueError("fold artifact extraction requires embed_dim=512")

    # Extract only generic vehicle/background text.  Group prompts are neither
    # needed nor tokenized while fitting the visual artifacts.
    with torch.inference_mode():
        text = model.extract_text_embedding(
            ["vehicle"], device=device, train_mode=False).float()
    text = F.normalize(text, dim=-1, eps=1e-6).detach().cpu()
    if tuple(text.shape) != (2, 512):
        raise ValueError("vehicle/background text basis must have shape (2, 512)")

    images, anns_by_image = load_coco_boxes(str(annotation_path))
    hard_args = SimpleNamespace(
        score_mode="rpn-objectness",
        hard_background_per_image=DEFAULT_HARD_BACKGROUND_PER_IMAGE,
        bg_iou_thr=DEFAULT_BG_IOU_THR,
    )
    source_ids = tuple(spec["source_group_ids"])
    pos_group_sum = {
        group_id: torch.zeros(512, dtype=torch.float32)
        for group_id in source_ids
    }
    pos_group_count = Counter()
    pos_group_images: dict[int, set[int]] = {
        group_id: set() for group_id in source_ids
    }
    hard_bg_image_sum = torch.zeros(512, dtype=torch.float32)
    hard_bg_image_count = 0
    hard_bg_total = 0
    hard_bg_score_sum = 0.0
    feature_chunks = []
    feature_groups = []
    feature_image_ids = []

    # The loop intentionally mirrors the reference builder: one deterministic
    # resize/feature pass per image, GT RoIs for source means, and the same
    # feature map reused for RPN-objectness hard negatives.
    with torch.inference_mode():
        for image_index, info in enumerate(images, 1):
            image_id = int(info["id"])
            anns = anns_by_image.get(image_id, [])
            if not anns:
                continue
            image_name = info.get("file_name", info.get("filename", ""))
            image_path = image_prefix / str(image_name)
            image = mmcv.imread(str(image_path))
            if image is None:
                raise FileNotFoundError(image_path)
            image_tensor, scale, (valid_h, valid_w), (pad_h, pad_w) = (
                resize_norm_pad(image, cfg))
            image_tensor = image_tensor.to(device)
            boxes = torch.tensor(
                [[x1 * scale, y1 * scale, x2 * scale, y2 * scale]
                 for x1, y1, x2, y2, _ in anns],
                dtype=torch.float32,
                device=device,
            )
            domains = [int(row[4]) for row in anns]
            groups = [RAW_TO_GLOBAL_GROUP[domain] for domain in domains]
            if any(group not in source_ids for group in groups):
                raise ValueError(
                    f"image {image_id} contains a held-out group after scope audit")
            img_meta = dict(
                ori_shape=image.shape,
                img_shape=(valid_h, valid_w, 3),
                pad_shape=(pad_h, pad_w, 3),
                scale_factor=np.array([scale, scale, scale, scale],
                                      dtype=np.float32),
                flip=False,
            )
            feats = model.extract_feat(image_tensor)

            gt_embeddings = roi_embeddings(model, feats, boxes, device)
            if gt_embeddings is None or int(gt_embeddings.size(0)) != len(groups):
                raise RuntimeError(f"GT RoI extraction failed for image {image_id}")
            gt_cpu = gt_embeddings.detach().cpu().float()
            feature_chunks.append(gt_cpu)
            feature_groups.extend(groups)
            feature_image_ids.extend([image_id] * len(groups))
            for row_index, group_id in enumerate(groups):
                pos_group_sum[group_id] += gt_cpu[row_index]
                pos_group_count[group_id] += 1
                pos_group_images[group_id].add(image_id)

            hard_boxes, hard_scores = select_hard_background(
                model, feats, img_meta, boxes, None, hard_args, device)
            hard_embeddings = roi_embeddings(model, feats, hard_boxes, device)
            if hard_embeddings is not None and hard_embeddings.numel() > 0:
                # Per-image normalization is the reference's image-balanced
                # negative aggregation; do not average every proposal globally.
                image_mean = F.normalize(
                    hard_embeddings.mean(dim=0), dim=0, eps=1e-6)
                hard_bg_image_sum += image_mean.detach().cpu().float()
                hard_bg_image_count += 1
                hard_count = int(hard_embeddings.size(0))
                hard_bg_total += hard_count
                hard_bg_score_sum += float(hard_scores.detach().sum().cpu())

            if image_index % 250 == 0 or image_index == len(images):
                print(
                    f"processed {image_index}/{len(images)} images, "
                    f"gt={len(feature_groups)}, hard_bg={hard_bg_total}",
                    flush=True,
                )

    if any(pos_group_count[group_id] <= 0 for group_id in source_ids):
        raise RuntimeError("every source group must have at least one usable GT RoI")
    if hard_bg_image_count <= 0:
        raise RuntimeError("no IoU-zero RPN hard-background RoIs were collected")

    group_means_normalized = []
    for group_id in source_ids:
        mean = pos_group_sum[group_id] / float(pos_group_count[group_id])
        group_means_normalized.append(F.normalize(mean, dim=0, eps=1e-6))
    pos_proto = F.normalize(
        torch.stack(group_means_normalized).mean(dim=0), dim=0, eps=1e-6)
    neg_proto = F.normalize(
        hard_bg_image_sum / float(hard_bg_image_count), dim=0, eps=1e-6)
    raw_axis = pos_proto - neg_proto
    if float(raw_axis.norm()) <= 1e-8:
        raise RuntimeError("positive and negative visual prototypes are identical")
    axis = F.normalize(raw_axis, dim=0, eps=1e-6)

    task_matrix = torch.stack((
        axis.double(),
        (pos_proto + neg_proto).double(),
        text[0].double(),
        text[1].double(),
    ), dim=1)
    task_rank = int(torch.linalg.matrix_rank(task_matrix))
    if task_rank != 4:
        raise RuntimeError(
            f"visual task basis has rank {task_rank}, expected rank four")
    task_basis = torch.linalg.qr(task_matrix, mode="reduced").Q

    features = torch.cat(feature_chunks, dim=0).float()
    private_payload = private_group_basis(
        features, feature_groups, task_basis)
    if list(private_payload["group_ids"]) != list(source_ids):
        raise RuntimeError(
            "private basis group IDs differ from the approved source fold")
    if int(private_payload["rank"]) != len(source_ids) - 1:
        raise RuntimeError(
            "source-group private contrast did not have the expected rank two")

    # The fit must be reproducible from one frozen source snapshot.  Check
    # immediately before serialization so no artifact can be emitted after a
    # concurrent edit to an input, helper, model implementation, or init.
    _assert_hashes_unchanged(provenance_paths, hashes)

    metadata = dict(
        schema="ood450_loo_fitted_artifacts_v1",
        generated_at=datetime.now().astimezone().isoformat(),
        command=" ".join(os.sys.argv),
        tool=str(Path(__file__).resolve()),
        fold=spec,
        source_global_group_ids=list(source_ids),
        heldout_global_group_id=spec["heldout_group_id"],
        raw_to_global_group_map=list(RAW_TO_GLOBAL_GROUP),
        annotation_path=str(annotation_path),
        annotation_sha256=annotation_audit["sha256"],
        image_prefix=str(image_prefix),
        checkpoint_path=str(checkpoint_path),
        checkpoint_sha256=hashes["checkpoint"],
        config_path=str(config_path),
        config_sha256=hashes["config"],
        source_files={name: str(path)
                      for name, path in provenance_paths.items()},
        hashes=hashes,
        provenance_hashes_computed_before_model_build=True,
        provenance_hashes_unchanged_at_write=True,
        text_encoder_checkpoint_path=(
            str(provenance_paths["text_encoder_checkpoint"])
            if "text_encoder_checkpoint" in provenance_paths else None),
        text_encoder_checkpoint_sha256=hashes.get("text_encoder_checkpoint"),
        seed=SEED,
        deterministic=True,
        cublas_workspace_config=cublas,
        device=str(device),
        representation=(
            "Frozen initialization, FP32, deterministic resize/normalize/pad, "
            "GT bbox RoIAlign and RPN-objectness hard negatives; no updates"
        ),
        hard_background_selection=dict(
            score_mode="rpn-objectness",
            per_image=DEFAULT_HARD_BACKGROUND_PER_IMAGE,
            iou_threshold=DEFAULT_BG_IOU_THR,
            image_balanced_negative_mean=True,
            image_count=int(hard_bg_image_count),
            roi_count=int(hard_bg_total),
            average_selected_objectness=(
                hard_bg_score_sum / max(float(hard_bg_total), 1.0)),
        ),
        positive_aggregation=dict(
            equal_merged_group_weight=True,
            group_ids=list(source_ids),
            gt_counts={str(group): int(pos_group_count[group])
                       for group in source_ids},
            image_counts={str(group): len(pos_group_images[group])
                          for group in source_ids},
        ),
        annotation_audit=annotation_audit,
        model_bootstrap=dict(
            type="SLIP_RS",
            head_type="SLIP_RS_FCBBoxHead",
            use_dosl=False,
            dosl_visual_axis_path=None,
            dosl_intraorth_mode=BOOTSTRAP_INTRAORTH_MODE,
            all_parameters_frozen=True,
            eval_mode=True,
        ),
        task_basis=dict(
            construction="QR[axis, pos_proto+neg_proto, vehicle_text, background_text]",
            shape=[512, 4],
            rank=task_rank,
            vehicle_background_text_only=True,
        ),
        private_basis=dict(
            construction="probe_training_subspace.private_group_basis",
            source_only=True,
            rank=int(private_payload["rank"]),
            centered_contrast_rank_max=2,
        ),
        heldout_labels_seen=False,
        freight_labels_seen=False,
        test_data_used_for_fitting=False,
        checkpoint_saved=False,
    )

    axis_payload = dict(
        axis=axis.float().cpu(),
        pos_proto=pos_proto.float().cpu(),
        neg_proto=neg_proto.float().cpu(),
        raw_axis=raw_axis.float().cpu(),
        metadata=metadata,
    )
    bank_payload = dict(
        group_ids=list(source_ids),
        group_map=list(RAW_TO_GLOBAL_GROUP),
        group_means=private_payload["group_means"],
        basis=private_payload["basis"],
        task_basis=task_basis.tolist(),
        rank=int(private_payload["rank"]),
        singular_values=private_payload["singular_values"],
        metadata=metadata,
    )
    axis_path = output_dir / "visual_axis.pth"
    bank_path = output_dir / "private_group_basis.json"
    torch.save(axis_payload, axis_path)
    _write_json_nonoverwriting(bank_path, bank_payload)
    return dict(
        output_dir=str(output_dir),
        axis_path=str(axis_path),
        private_group_basis_path=str(bank_path),
        axis_sha256=_sha256(axis_path),
        private_group_basis_sha256=_sha256(bank_path),
        fold=spec,
        source_group_ids=list(source_ids),
        heldout_group_id=spec["heldout_group_id"],
        train_images=annotation_audit["image_count"],
        train_gt=len(feature_groups),
        private_rank=int(private_payload["rank"]),
        hard_background_images=int(hard_bg_image_count),
        hard_background_rois=int(hard_bg_total),
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path,
                        help="Resolved fold-TRAIN config")
    parser.add_argument("--fold", required=True, choices=tuple(FOLD_SPECS))
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="New, non-existing output directory")
    parser.add_argument("--checkpoint", required=True, type=Path,
                        help="Fixed original initialization checkpoint")
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args(argv)


def main(argv=None):
    result = _fit(parse_args(argv))
    print(json.dumps(_jsonable(result), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


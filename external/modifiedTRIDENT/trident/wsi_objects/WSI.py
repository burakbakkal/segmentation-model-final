from __future__ import annotations
from pathlib import Path  # CHANGE for SEG Pipeline: manage target-positive PNG paths relative to job_dir.
import h5py  # CHANGE for SEG Pipeline: create variable-length UTF-8 HDF5 datasets.
from PIL import Image  # CHANGE for SEG Pipeline: write original-value target-positive mask PNG crops.
import json  # CHANGE for SEG Pipeline: validate reusable ground-truth mapping metadata.
import numpy as np
import os 
import shutil  # CHANGE for SEG Pipeline: preserve PNG reuse across filesystems when hard links are unavailable.
import warnings
import multiprocessing as mp
import torch 
from typing import List, Tuple, Optional, Literal, Union
from torch.utils.data import DataLoader
from tqdm import tqdm

from trident.segmentation_models.load import SegmentationModel
from trident.wsi_objects.WSIPatcher import *
from trident.wsi_objects.WSIPatcherDataset import WSIPatcherDataset
from trident.IO import (
    save_h5, read_coords,
    mask_to_gdf, overlay_gdf_on_thumbnail, get_num_workers, coords_to_h5,
    splitext
)

ReadMode = Literal['pil', 'numpy']


_WARNED_CTX_FALLBACKS: set[str] = set()
_SPAWN_PICKLING_MSGS = (
    'ctypes objects containing pointers cannot be pickled',
    "Can't pickle",
    "PicklingError",
)


# CHANGE for SEG Pipeline: these are the coordinate-aligned CONCH outputs that
# can be copied exactly from an earlier feature file without repeating image
# inference. Prompt evidence and mask-derived datasets are intentionally rebuilt.
_SEG_REUSABLE_FEATURE_DATASETS = (
    "features",
    "features_projected_to_text_space",
    "attention_maps",
    "cls_attention_weights",
)


# CHANGE for SEG Pipeline: create HDF5-compatible UTF-8 arrays for class names and patch paths.
def _seg_utf8_array(values) -> np.ndarray:
    return np.asarray(list(values), dtype=h5py.string_dtype(encoding="utf-8"))


# CHANGE for SEG Pipeline: calculate a numerically stable class-only softmax
# directly from stored cosine similarities without another CONCH image pass.
def _seg_softmax_probabilities(
    cosine_similarities: np.ndarray,
    logit_scale: float,
) -> np.ndarray:
    values = np.asarray(cosine_similarities, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("SEG softmax requires a non-empty class dimension")
    if values.shape[0] == 0:
        return np.empty_like(values, dtype=np.float32)
    logits = values * np.float32(logit_scale)
    logits -= logits.max(axis=1, keepdims=True)
    exponentials = np.exp(logits)
    return (exponentials / exponentials.sum(axis=1, keepdims=True)).astype(
        np.float32,
        copy=False,
    )


# CHANGE for SEG Pipeline: normalize each class-set entropy by ln(class count)
# so target and auxiliary uncertainty share a stable zero-to-one scale.
def _seg_softmax_entropy(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] < 1:
        raise ValueError("SEG softmax entropy requires a non-empty class dimension")
    class_count = values.shape[1]
    if class_count == 1:
        return np.zeros(values.shape[0], dtype=np.float32)
    safe_values = np.where(values > 0, values, np.float32(1.0))
    entropy = -(values * np.log(safe_values)).sum(axis=1, dtype=np.float32)
    normalized = entropy / np.float32(np.log(class_count))
    return np.clip(normalized, 0.0, 1.0).astype(np.float32, copy=False)


# CHANGE for SEG Pipeline: obtain the same frozen CONCH temperature scale used
# by the official zero-shot classifier, with a lightweight test override.
def _seg_conch_logit_scale(patch_encoder: torch.nn.Module) -> float:
    override = getattr(patch_encoder, "seg_conch_logit_scale", None)
    if override is not None:
        scale = float(override)
    else:
        model = getattr(patch_encoder, "model", None)
        parameter = getattr(model, "logit_scale", None)
        if parameter is None:
            raise ValueError("SEG class probabilities require CONCH logit_scale")
        scale = float(parameter.detach().float().exp().cpu().item())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"CONCH logit scale must be positive and finite, got {scale}")
    return scale


# CHANGE for SEG Pipeline: resolve an optional per-slide prior feature file.
def _seg_reuse_feature_path(
    patch_encoder: torch.nn.Module,
    slide_name: str,
) -> Path | None:
    reuse_dir = str(
        getattr(patch_encoder, "seg_reuse_patch_features_dir", "") or ""
    ).strip()
    if not reuse_dir:
        return None
    return Path(reuse_dir).expanduser() / f"{slide_name}.h5"


# CHANGE for SEG Pipeline: match new HDF5 rows to prior rows by exact level-0
# (x, y) coordinates. A missing slide file means ordinary from-scratch encoding;
# a present but incompatible file is treated as an error instead of silently
# mixing unrelated encoder outputs.
def _seg_plan_feature_reuse(
    patch_encoder: torch.nn.Module,
    slide_name: str,
    coords: np.ndarray,
) -> tuple[Path | None, np.ndarray]:
    source_path = _seg_reuse_feature_path(patch_encoder, slide_name)
    source_rows = np.full(len(coords), -1, dtype=np.int64)
    if source_path is None or not source_path.is_file():
        return source_path, source_rows

    with h5py.File(source_path, "r") as source:
        missing = [
            name
            for name in ("coords", *_SEG_REUSABLE_FEATURE_DATASETS)
            if name not in source
        ]
        if missing:
            raise ValueError(
                f"Reusable feature file {source_path} is missing datasets: {missing}"
            )
        source_encoder = source["features"].attrs.get("encoder", None)
        if isinstance(source_encoder, bytes):
            source_encoder = source_encoder.decode("utf-8")
        expected_encoder = getattr(patch_encoder, "enc_name", None)
        if source_encoder not in (None, "", expected_encoder):
            raise ValueError(
                f"Reusable feature file {source_path} uses encoder "
                f"{source_encoder!r}, expected {expected_encoder!r}"
            )
        prior_coords = np.asarray(source["coords"], dtype=np.int64)
        prior_row_count = len(prior_coords)
        misaligned = [
            name
            for name in _SEG_REUSABLE_FEATURE_DATASETS
            if source[name].shape[0] != prior_row_count
        ]
        if misaligned:
            raise ValueError(
                f"Reusable feature file {source_path} has datasets not aligned "
                f"with coords: {misaligned}"
            )

    prior_lookup: dict[tuple[int, int], int] = {}
    for row_index, coordinate in enumerate(prior_coords):
        key = tuple(map(int, coordinate))
        if key in prior_lookup:
            raise ValueError(
                f"Reusable feature file {source_path} contains duplicate coordinate {key}"
            )
        prior_lookup[key] = row_index

    seen_new: set[tuple[int, int]] = set()
    for row_index, coordinate in enumerate(np.asarray(coords, dtype=np.int64)):
        key = tuple(map(int, coordinate))
        if key in seen_new:
            raise ValueError(f"New coordinate file contains duplicate coordinate {key}")
        seen_new.add(key)
        source_rows[row_index] = prior_lookup.get(key, -1)
    return source_path, source_rows


# CHANGE for SEG Pipeline: merge prior and newly inferred CONCH arrays into the
# exact row order of the new coordinate file.
def _seg_merge_reused_feature_assets(
    source_path: Path | None,
    source_rows: np.ndarray,
    missing_rows: np.ndarray,
    newly_encoded: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    if source_path is None or not source_path.is_file():
        return newly_encoded

    reused_rows = np.flatnonzero(source_rows >= 0)
    merged: dict[str, np.ndarray] = {}
    with h5py.File(source_path, "r") as source:
        for name in _SEG_REUSABLE_FEATURE_DATASETS:
            source_dataset = source[name]
            output = np.empty(
                (len(source_rows), *source_dataset.shape[1:]),
                dtype=source_dataset.dtype,
            )
            if reused_rows.size:
                # h5py fancy indexing has ordering restrictions, so use a
                # NumPy view for the modest per-WSI files and preserve arbitrary
                # new coordinate order correctly.
                source_values = np.asarray(source_dataset)
                output[reused_rows] = source_values[source_rows[reused_rows]]
            if missing_rows.size:
                if name not in newly_encoded:
                    raise ValueError(
                        f"New CONCH pass did not produce required dataset {name!r}"
                    )
                new_values = np.asarray(newly_encoded[name])
                expected = (len(missing_rows), *source_dataset.shape[1:])
                if new_values.shape != expected:
                    raise ValueError(
                        f"New {name} shape mismatch: expected {expected}, "
                        f"got {new_values.shape}"
                    )
                output[missing_rows] = new_values.astype(
                    source_dataset.dtype,
                    copy=False,
                )
            merged[name] = output
    return merged


# CHANGE for SEG Pipeline: reuse sparse tumor attribution by coordinate and
# return which new attribution rows still require a gradient-enabled pass.
def _seg_reuse_attribution_maps(
    patch_encoder: torch.nn.Module,
    slide_name: str,
    coords: np.ndarray,
    attribution_rows: list[int],
    attention_side: int,
) -> tuple[np.ndarray, np.ndarray]:
    output = np.empty(
        (len(attribution_rows), attention_side, attention_side),
        dtype=np.float32,
    )
    needs_encoding = np.ones(len(attribution_rows), dtype=np.bool_)
    source_path = _seg_reuse_feature_path(patch_encoder, slide_name)
    if source_path is None or not source_path.is_file() or not attribution_rows:
        return output, needs_encoding

    with h5py.File(source_path, "r") as source:
        required = {
            "coords",
            "tumor_attribution_maps",
            "tumor_attribution_h5_indices",
        }
        if not required.issubset(source):
            return output, needs_encoding
        source_target = source["tumor_attribution_maps"].attrs.get(
            "target_class", ""
        )
        if isinstance(source_target, bytes):
            source_target = source_target.decode("utf-8")
        expected_target = str(
            getattr(patch_encoder, "seg_attribution_target_class", "") or ""
        ).strip()
        if source_target and source_target != expected_target:
            return output, needs_encoding
        source_coords = np.asarray(source["coords"], dtype=np.int64)
        source_h5_indices = np.asarray(
            source["tumor_attribution_h5_indices"],
            dtype=np.int64,
        )
        source_maps = np.asarray(
            source["tumor_attribution_maps"],
            dtype=np.float32,
        )
    if len(source_h5_indices) != len(source_maps):
        raise ValueError(
            f"Reusable attribution rows are misaligned in {source_path}"
        )
    valid = (source_h5_indices >= 0) & (source_h5_indices < len(source_coords))
    if not np.all(valid):
        raise ValueError(
            f"Reusable attribution indices are out of bounds in {source_path}"
        )
    if source_maps.shape[1:] != (attention_side, attention_side):
        return output, needs_encoding

    map_by_coord = {
        tuple(map(int, source_coords[h5_index])): source_maps[map_index]
        for map_index, h5_index in enumerate(source_h5_indices)
    }
    for position, h5_index in enumerate(attribution_rows):
        reused = map_by_coord.get(tuple(map(int, coords[h5_index])))
        if reused is not None:
            output[position] = reused
            needs_encoding[position] = False
    return output, needs_encoding


# CHANGE for SEG Pipeline: assemble class evidence and row-aligned annotation provenance without re-encoding images.
def _segmentation_h5_assets(
    wsi,
    patch_encoder: torch.nn.Module,
    feature_assets: dict[str, np.ndarray],
    coords: np.ndarray,
    coords_attrs: dict,
    coords_path: str,
    slide_name: str,
    reuse_source_path: Path | None = None,
    reuse_source_rows: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    if not hasattr(patch_encoder, "prepare_segmentation_class_evidence"):
        return {}, {}

    (
        histoselect_text_tensor,
        histoselect_class_names,
        target_text_tensor,
        target_class_names,
    ) = (
        patch_encoder.prepare_segmentation_class_evidence()
    )
    histoselect_text_embeddings = (
        histoselect_text_tensor.detach().float().cpu().numpy()
    )
    target_text_embeddings = target_text_tensor.detach().float().cpu().numpy()
    projected = np.asarray(
        feature_assets["features_projected_to_text_space"], dtype=np.float32
    )
    attribution_target_class = str(
        getattr(patch_encoder, "seg_attribution_target_class", "") or ""
    ).strip()
    # CHANGE for SEG Pipeline: never mix HistoSelect and target cosine columns.
    histoselect_cosine_similarities = projected @ histoselect_text_embeddings.T
    target_cosine_similarities = projected @ target_text_embeddings.T
    # CHANGE for SEG Pipeline: apply two independent softmax denominators at
    # preprocessing time and persist both probability sets immediately.
    conch_logit_scale = _seg_conch_logit_scale(patch_encoder)
    histoselect_softmax_probabilities = _seg_softmax_probabilities(
        histoselect_cosine_similarities,
        conch_logit_scale,
    )
    target_softmax_probabilities = _seg_softmax_probabilities(
        target_cosine_similarities,
        conch_logit_scale,
    )
    # CHANGE for SEG Pipeline: summarize uncertainty independently for each class-set softmax.
    histoselect_softmax_entropy = _seg_softmax_entropy(
        histoselect_softmax_probabilities
    )
    target_softmax_entropy = _seg_softmax_entropy(target_softmax_probabilities)

    row_count = int(coords.shape[0])
    target_count = len(target_class_names)
    image_file_paths = ["" for _ in range(row_count)]
    mask_file_paths = ["" for _ in range(row_count)]
    ratios = np.full((row_count, target_count), np.nan, dtype=np.float32)
    # CHANGE for SEG Pipeline: collect HDF5 indices containing the configured attribution target.
    attribution_rows: list[int] = []
    annotation_reused_count = 0
    annotation_precomputed_count = 0
    annotation_scanned_count = 0
    precomputed_mask_png_count = 0
    png_hardlink_count = 0

    mask_dir = getattr(patch_encoder, "seg_ground_truth_mask_dir", None)
    value_mapping = getattr(
        patch_encoder, "seg_mask_value_to_target_class", {}
    )
    # CHANGE for SEG Pipeline: let a subset of mapped values trigger PNGs while
    # all mapped values continue contributing ground-truth class ratios.
    export_mask_values = getattr(
        patch_encoder,
        "seg_png_export_mask_values",
        None,
    )
    if export_mask_values is None:
        export_mask_values = frozenset(value_mapping)
    else:
        export_mask_values = frozenset(export_mask_values)
    unknown_export_values = export_mask_values - value_mapping.keys()
    if unknown_export_values:
        raise ValueError(
            "PNG export mask values lack target-class mappings: "
            f"{sorted(unknown_export_values)}"
        )
    if bool(mask_dir) != bool(value_mapping):
        raise ValueError(
            "Target-positive PNG export requires both seg_ground_truth_mask_dir "
            "and at least one seg_mask_value_to_target_class mapping"
        )

    if mask_dir and value_mapping:
        if target_count > 254:
            raise ValueError("Indexed PNG masks support at most 254 target classes")
        target_lookup = {name: index for index, name in enumerate(target_class_names)}
        mapped_target_indices = {
            target_lookup[class_name] for class_name in value_mapping.values()
        }
        ratios[:, sorted(mapped_target_indices)] = 0.0

        # CHANGE for SEG Pipeline: mask-first coordinate files may already
        # contain exact level-0 target ratios. Validate their complete
        # provenance before using them so ordinary/legacy coordinate files
        # continue through the existing mask-scan fallback.
        precomputed_ratios = None
        coordinate_precomputed_mask_paths = None
        with h5py.File(coords_path, "r") as coordinate_file:
            required_precomputed = {
                "target_classes_names",
                "ratios_of_target_classes_per_patch",
            }
            if required_precomputed.issubset(coordinate_file):
                coordinate_target_names = [
                    value.decode("utf-8")
                    if isinstance(value, bytes)
                    else str(value)
                    for value in coordinate_file["target_classes_names"][:]
                ]
                coordinate_ratio_dataset = coordinate_file[
                    "ratios_of_target_classes_per_patch"
                ]
                coordinate_mask_values = [
                    int(value)
                    for value in np.atleast_1d(
                        coordinate_ratio_dataset.attrs.get("mask_values", ())
                    )
                ]
                coordinate_mapping = dict(
                    zip(coordinate_mask_values, coordinate_target_names)
                )
                coordinate_mask_level = int(
                    coordinate_ratio_dataset.attrs.get("mask_level", -1)
                )
                compatible = (
                    coordinate_target_names == list(target_class_names)
                    and coordinate_mapping == dict(value_mapping)
                    and coordinate_mask_level == 0
                    and coordinate_ratio_dataset.shape
                    == (row_count, target_count)
                )
                if not compatible:
                    raise ValueError(
                        "Coordinate HDF5 contains target ratios, but their "
                        "class order, mask-value mapping, level, or row shape "
                        f"is incompatible with feature extraction: {coords_path}"
                    )
                candidate_ratios = np.asarray(
                    coordinate_ratio_dataset, dtype=np.float32
                )
                if not np.all(np.isfinite(candidate_ratios)):
                    raise ValueError(
                        f"Coordinate target ratios contain non-finite values: {coords_path}"
                    )
                if np.any(candidate_ratios < 0) or np.any(candidate_ratios > 1):
                    raise ValueError(
                        f"Coordinate target ratios fall outside [0, 1]: {coords_path}"
                    )
                precomputed_ratios = candidate_ratios
                ratios[:] = precomputed_ratios
                annotation_precomputed_count = row_count
                if "precomputed_mask_file_paths" in coordinate_file:
                    coordinate_mask_path_dataset = coordinate_file[
                        "precomputed_mask_file_paths"
                    ]
                    coordinate_export_values = frozenset(
                        int(value)
                        for value in np.atleast_1d(
                            coordinate_mask_path_dataset.attrs.get(
                                "png_export_mask_values", ()
                            )
                        )
                    )
                    coordinate_png_mask_level = int(
                        coordinate_mask_path_dataset.attrs.get(
                            "mask_level", -1
                        )
                    )
                    if (
                        coordinate_mask_path_dataset.shape == (row_count,)
                        and export_mask_values.issubset(
                            coordinate_export_values
                        )
                        and coordinate_png_mask_level == 0
                    ):
                        coordinate_precomputed_mask_paths = [
                            value.decode("utf-8")
                            if isinstance(value, bytes)
                            else str(value)
                            for value in coordinate_mask_path_dataset[:]
                        ]

        mask_suffix = getattr(
            patch_encoder, "seg_ground_truth_mask_suffix", "_mask.tif"
        )
        source_mask_path = Path(mask_dir) / f"{slide_name}{mask_suffix}"
        if not source_mask_path.is_file():
            raise FileNotFoundError(
                f"Ground-truth mask not found for {slide_name}: {source_mask_path}"
            )

        try:
            import openslide
        except ImportError as error:
            raise ImportError(
                "OpenSlide is required for aligned WSI ground-truth masks"
            ) from error

        patch_size = int(coords_attrs["patch_size"])
        level0_magnification = float(coords_attrs["level0_magnification"])
        target_magnification = float(coords_attrs["target_magnification"])
        target_downsample = level0_magnification / target_magnification
        # CHANGE for SEG Pipeline: preserve the exact integer level-0 mask footprint instead of resizing it to patch_size.
        level0_patch_size_float = float(
            coords_attrs.get(
                "patch_size_level0",
                patch_size * target_downsample,
            )
        )
        level0_patch_size = int(round(level0_patch_size_float))
        if not np.isclose(level0_patch_size_float, level0_patch_size, atol=1e-6):
            raise ValueError(
                "Target-positive ground-truth export requires an integer level-0 "
                f"patch footprint, got {level0_patch_size_float}"
            )
        level0_width = int(coords_attrs["level0_width"])
        level0_height = int(coords_attrs["level0_height"])

        coords_root = Path(coords_path).parent.parent
        job_root = coords_root.parent
        # These are target-selected RGB patches paired with target_patch_masks.
        image_output_dir = coords_root / "target_patch_images" / slide_name
        mask_output_dir = coords_root / "target_patch_masks" / slide_name
        image_output_dir.mkdir(parents=True, exist_ok=True)
        mask_output_dir.mkdir(parents=True, exist_ok=True)

        positive_rows: list[int] = []

        # CHANGE for SEG Pipeline: reuse mask-derived ratios and paired PNGs for
        # exact coordinate matches. New output paths receive hard links so the
        # revised job remains independently usable without duplicating PNG data.
        if precomputed_ratios is None:
            rows_needing_mask = np.ones(row_count, dtype=np.bool_)
        else:
            # Ratios and attribution membership no longer require mask reads.
            # Only rows that need exported mask/image PNGs still touch the mask.
            rows_needing_mask = np.zeros(row_count, dtype=np.bool_)
            for mask_value in export_mask_values:
                target_index = target_lookup[value_mapping[mask_value]]
                rows_needing_mask |= ratios[:, target_index] > 0
        if (
            reuse_source_path is not None
            and reuse_source_path.is_file()
            and reuse_source_rows is not None
            and len(reuse_source_rows) == row_count
        ):
            with h5py.File(reuse_source_path, "r") as source:
                reusable_annotation_datasets = {
                    "coords",
                    "target_classes_names",
                    "ratios_of_target_classes_per_patch",
                    "has_png_files",
                    "image_file_paths",
                    "mask_file_paths",
                }
                annotation_compatible = reusable_annotation_datasets.issubset(
                    source
                )
                if annotation_compatible:
                    source_target_names = [
                        value.decode("utf-8")
                        if isinstance(value, bytes)
                        else str(value)
                        for value in source["target_classes_names"][:]
                    ]
                    annotation_compatible = (
                        source_target_names == list(target_class_names)
                    )

                if annotation_compatible:
                    raw_mapping = source["mask_file_paths"].attrs.get(
                        "mask_value_to_target_class", ""
                    )
                    if isinstance(raw_mapping, bytes):
                        raw_mapping = raw_mapping.decode("utf-8")
                    try:
                        source_mapping = {
                            int(key): str(value)
                            for key, value in json.loads(str(raw_mapping)).items()
                        }
                    except (TypeError, ValueError, json.JSONDecodeError):
                        annotation_compatible = False
                    else:
                        annotation_compatible = source_mapping == dict(
                            value_mapping
                        )

                if annotation_compatible:
                    source_export_values = source[
                        "has_png_files"
                    ].attrs.get("png_export_mask_values", ())
                    source_export_values = frozenset(
                        int(value)
                        for value in np.atleast_1d(source_export_values)
                    )
                    annotation_compatible = (
                        source_export_values == export_mask_values
                    )

                if annotation_compatible:
                    source_row_count = source["coords"].shape[0]
                    annotation_compatible = (
                        source["ratios_of_target_classes_per_patch"].shape
                        == (source_row_count, target_count)
                        and source["has_png_files"].shape == (source_row_count,)
                        and source["image_file_paths"].shape
                        == (source_row_count,)
                        and source["mask_file_paths"].shape
                        == (source_row_count,)
                    )

                if annotation_compatible:
                    source_ratios = np.asarray(
                        source["ratios_of_target_classes_per_patch"],
                        dtype=np.float32,
                    )
                    source_has_png = np.asarray(
                        source["has_png_files"], dtype=np.bool_
                    )
                    source_image_paths = [
                        value.decode("utf-8")
                        if isinstance(value, bytes)
                        else str(value)
                        for value in source["image_file_paths"][:]
                    ]
                    source_mask_paths = [
                        value.decode("utf-8")
                        if isinstance(value, bytes)
                        else str(value)
                        for value in source["mask_file_paths"][:]
                    ]

            if annotation_compatible:
                source_job_root = reuse_source_path.parent.parent.parent
                same_job_root = (
                    source_job_root.resolve() == job_root.resolve()
                )

                def link_reused_png(source_file: Path, output_file: Path) -> None:
                    nonlocal png_hardlink_count
                    output_file.parent.mkdir(parents=True, exist_ok=True)
                    if output_file.exists():
                        try:
                            if os.path.samefile(source_file, output_file):
                                return
                        except OSError:
                            pass
                        raise FileExistsError(
                            "Refusing to replace an existing reused PNG with "
                            f"different provenance: {output_file}"
                        )
                    try:
                        os.link(source_file, output_file)
                    except OSError:
                        # A copy is the safe fallback if source and destination
                        # unexpectedly reside on different filesystems.
                        shutil.copy2(source_file, output_file)
                    else:
                        png_hardlink_count += 1

                for row_index in np.flatnonzero(reuse_source_rows >= 0):
                    source_row = int(reuse_source_rows[row_index])
                    has_png = bool(source_has_png[source_row])
                    source_image = None
                    source_mask = None
                    if has_png:
                        source_image_relative = source_image_paths[source_row]
                        source_mask_relative = source_mask_paths[source_row]
                        if source_image_relative and source_mask_relative:
                            source_image = source_job_root / source_image_relative
                            source_mask = source_job_root / source_mask_relative
                        if not (
                            source_image is not None
                            and source_mask is not None
                            and source_image.is_file()
                            and source_mask.is_file()
                        ):
                            # Fall back to an exact mask/WSI read when reusable
                            # provenance claims PNGs that are no longer present.
                            continue

                    ratios[row_index] = source_ratios[source_row]
                    rows_needing_mask[row_index] = False
                    annotation_reused_count += 1
                    if not has_png:
                        continue

                    # An augmentation staged below the same TRIDENT job root
                    # can reference the original paired PNGs directly.  This
                    # avoids creating tens of thousands of redundant links
                    # (or cross-filesystem copies) merely to add a handful of
                    # coordinates to an existing feature file.
                    if same_job_root:
                        image_file_paths[row_index] = source_image_paths[
                            source_row
                        ]
                        mask_file_paths[row_index] = source_mask_paths[
                            source_row
                        ]
                        continue

                    x, y = map(int, coords[row_index])
                    filename_stem = f"{row_index:06d}_x{x}_y{y}"
                    image_output_path = image_output_dir / f"{filename_stem}.png"
                    mask_output_path = (
                        mask_output_dir / f"{filename_stem}_mask.png"
                    )
                    link_reused_png(source_image, image_output_path)
                    link_reused_png(source_mask, mask_output_path)
                    image_file_paths[row_index] = str(
                        image_output_path.relative_to(job_root)
                    )
                    mask_file_paths[row_index] = str(
                        mask_output_path.relative_to(job_root)
                    )

        # CHANGE for SEG Pipeline: reuse original-value level-0 mask PNGs
        # emitted by mask-first coordinate generation. Existing feature-file
        # reuse above takes precedence when both sources are available.
        if coordinate_precomputed_mask_paths is not None:
            resolved_job_root = job_root.resolve()
            for row_index in np.flatnonzero(rows_needing_mask):
                relative_path = coordinate_precomputed_mask_paths[row_index]
                if not relative_path:
                    continue
                relative = Path(relative_path)
                if relative.is_absolute():
                    raise ValueError(
                        "Precomputed coordinate mask path must be relative to "
                        f"the TRIDENT job directory: {relative_path}"
                    )
                source_path = (job_root / relative).resolve()
                if not source_path.is_relative_to(resolved_job_root):
                    raise ValueError(
                        f"Precomputed coordinate mask path escapes job directory: {relative_path}"
                    )
                if not source_path.is_file():
                    continue
                mask_file_paths[row_index] = relative_path
                rows_needing_mask[row_index] = False
                positive_rows.append(int(row_index))
                precomputed_mask_png_count += 1

        # CHANGE for SEG Pipeline: centralize exact-value ratio calculation for pyramid and flat masks.
        def record_mask_region(row_index: int, x: int, y: int, mask_region: Image.Image) -> None:
            # CHANGE for SEG Pipeline: target detection and ratios use untouched level-0 ground-truth pixels.
            if mask_region.size != (level0_patch_size, level0_patch_size):
                raise ValueError(
                    f"Expected an unresized {(level0_patch_size, level0_patch_size)} "
                    f"ground-truth mask patch, got {mask_region.size}"
                )
            mask_values = np.asarray(mask_region.convert("L"))
            target_present = False
            for mask_value, class_name in value_mapping.items():
                target_index = target_lookup[class_name]
                selected = mask_values == int(mask_value)
                if precomputed_ratios is None:
                    ratios[row_index, target_index] += float(selected.mean())
                # CHANGE for SEG Pipeline: mapped pixels always affect ratios,
                # but only explicitly allowed source values trigger PNG export.
                if mask_value in export_mask_values and np.any(selected):
                    target_present = True
            if not target_present:
                return
            positive_rows.append(row_index)
            filename_stem = f"{row_index:06d}_x{int(x)}_y{int(y)}"
            mask_output_path = mask_output_dir / f"{filename_stem}_mask.png"
            # CHANGE for SEG Pipeline: retain the original full-resolution mask pixel values in the PNG crop.
            Image.fromarray(mask_values).save(mask_output_path)
            mask_file_paths[row_index] = str(mask_output_path.relative_to(job_root))

        # CHANGE for SEG Pipeline: do not even open the source ground-truth
        # mask when coordinate-stage ratios and requested mask PNGs cover every
        # row. The fallback remains exact level-0 scanning for missing rows.
        if np.any(rows_needing_mask):
            try:
                mask_slide = openslide.OpenSlide(str(source_mask_path))
            except openslide.OpenSlideUnsupportedFormatError:
                mask_slide = None

            if mask_slide is not None:
                # CHANGE for SEG Pipeline: read the full-resolution WSI mask at level 0 with no resampling.
                with mask_slide:
                    if tuple(map(int, mask_slide.dimensions)) != (
                        level0_width,
                        level0_height,
                    ):
                        raise ValueError(
                            f"Mask dimensions {mask_slide.dimensions} do not match WSI level-0 "
                            f"dimensions {(level0_width, level0_height)} for {slide_name}"
                        )
                    for row_index in np.flatnonzero(rows_needing_mask):
                        x, y = coords[row_index]
                        mask_region = mask_slide.read_region(
                            (int(x), int(y)),
                            0,
                            (level0_patch_size, level0_patch_size),
                        )
                        record_mask_region(row_index, int(x), int(y), mask_region)
                        annotation_scanned_count += 1
            else:
                # CHANGE for SEG Pipeline: support aligned non-pyramidal PNG/TIFF masks used by smaller datasets and tests.
                with Image.open(source_mask_path) as flat_mask:
                    if flat_mask.size != (level0_width, level0_height):
                        raise ValueError(
                            f"Mask dimensions {flat_mask.size} do not match WSI level-0 "
                            f"dimensions {(level0_width, level0_height)} for {slide_name}"
                        )
                    for row_index in np.flatnonzero(rows_needing_mask):
                        x, y = coords[row_index]
                        mask_region = flat_mask.crop(
                            (
                                int(x),
                                int(y),
                                int(x) + level0_patch_size,
                                int(y) + level0_patch_size,
                            )
                        )
                        record_mask_region(row_index, int(x), int(y), mask_region)
                        annotation_scanned_count += 1

        # CHANGE for SEG Pipeline: derive sparse attribution membership from
        # the completed ratios so reused and newly scanned rows share the same
        # deterministic HDF5 order.
        if attribution_target_class in target_lookup:
            attribution_target_index = target_lookup[
                attribution_target_class
            ]
            attribution_rows = np.flatnonzero(
                np.nan_to_num(
                    ratios[:, attribution_target_index], nan=0.0
                ) > 0
            ).astype(np.int64).tolist()

        if positive_rows:
            positive_coords = np.asarray(coords[positive_rows], dtype=np.int64)
            positive_patcher = wsi.create_patcher(
                patch_size=patch_size,
                src_mag=level0_magnification,
                dst_mag=target_magnification,
                custom_coords=positive_coords,
                coords_only=False,
                pil=True,
            )
            row_by_coord = {
                tuple(map(int, coords[row_index])): row_index
                for row_index in positive_rows
            }
            for tile, x, y in positive_patcher:
                row_index = row_by_coord[(int(x), int(y))]
                filename_stem = f"{row_index:06d}_x{int(x)}_y{int(y)}"
                image_output_path = image_output_dir / f"{filename_stem}.png"
                tile.save(image_output_path, format="PNG")
                image_file_paths[row_index] = str(
                    image_output_path.relative_to(job_root)
                )

        # CHANGE for SEG Pipeline: reread only ground-truth target-positive
        # coordinates for the gradient-enabled CONCH attribution pass.
        positive_gradient_maps = None
        if attribution_target_class and attribution_rows:
            attention_side = int(
                getattr(patch_encoder, "target_img_size", 224)
            ) // 16
            positive_gradient_maps, attribution_needs_encoding = (
                _seg_reuse_attribution_maps(
                    patch_encoder,
                    slide_name,
                    coords,
                    attribution_rows,
                    attention_side,
                )
            )
            missing_attribution_positions = np.flatnonzero(
                attribution_needs_encoding
            )
            missing_attribution_rows = [
                attribution_rows[position]
                for position in missing_attribution_positions
            ]
            attribution_coords = np.asarray(
                coords[missing_attribution_rows],
                dtype=np.int64,
            )
            attribution_patcher = wsi.create_patcher(
                patch_size=patch_size,
                src_mag=level0_magnification,
                dst_mag=target_magnification,
                custom_coords=attribution_coords,
                coords_only=False,
                pil=True,
            )
            batch_size = int(
                getattr(patch_encoder, "seg_attribution_batch_size", 32)
            )
            # CHANGE for SEG Pipeline: use the model device, with CPU support
            # for parameter-free lightweight regression encoders.
            first_parameter = next(patch_encoder.parameters(), None)
            device = (
                first_parameter.device
                if first_parameter is not None
                else torch.device("cpu")
            )
            transformed_batch = []
            positive_batches = []

            # CHANGE for SEG Pipeline: keep attribution batching local and
            # deterministic so sparse output order matches attribution_rows.
            def flush_attribution_batch() -> None:
                if not transformed_batch:
                    return
                # CHANGE for SEG Pipeline: keep both attribution input creation and its CONCH forward inside an autograd-compatible context.
                with torch.inference_mode(False):
                    image_batch = torch.stack(
                        [tensor.detach().clone() for tensor in transformed_batch]
                    ).to(device)
                    positive = patch_encoder.forward_target_gradient_attribution(
                        image_batch
                    )
                positive_batches.append(
                    positive.float().cpu().numpy().astype(np.float32, copy=False)
                )
                transformed_batch.clear()

            for tile, _x, _y in attribution_patcher:
                transformed_batch.append(patch_encoder.eval_transforms(tile))
                if len(transformed_batch) == batch_size:
                    flush_attribution_batch()
            flush_attribution_batch()
            if positive_batches:
                newly_attributed = np.concatenate(positive_batches, axis=0)
                expected_new_shape = (
                    len(missing_attribution_positions),
                    attention_side,
                    attention_side,
                )
                if newly_attributed.shape != expected_new_shape:
                    raise ValueError(
                        "New tumor attribution shape mismatch: expected "
                        f"{expected_new_shape}, got {newly_attributed.shape}"
                    )
                positive_gradient_maps[missing_attribution_positions] = (
                    newly_attributed
                )
            elif len(missing_attribution_positions):
                raise ValueError(
                    "Tumor attribution patch reader returned no patches for "
                    f"{len(missing_attribution_positions)} required coordinates"
                )
            reused_attribution_count = int(
                len(attribution_rows) - len(missing_attribution_positions)
            )
            if reused_attribution_count:
                print(
                    f"[WSI] {slide_name}: reused {reused_attribution_count}/"
                    f"{len(attribution_rows)} tumor attribution maps; encoded "
                    f"{len(missing_attribution_positions)} new maps."
                )

        if annotation_precomputed_count:
            print(
                f"[WSI] {slide_name}: loaded level-0 target ratios for "
                f"{annotation_precomputed_count}/{row_count} coordinates from "
                f"{coords_path}; reused {precomputed_mask_png_count} "
                "coordinate-stage mask PNGs; scanned "
                f"{annotation_scanned_count} mask regions."
            )
        elif annotation_reused_count:
            print(
                f"[WSI] {slide_name}: reused ground-truth annotation rows "
                f"for {annotation_reused_count}/{row_count} coordinates; "
                f"scanned {annotation_scanned_count} mask regions; created "
                f"{png_hardlink_count} PNG hard links."
            )

    has_png_files = np.asarray(
        [bool(image) and bool(mask) for image, mask in zip(image_file_paths, mask_file_paths)],
        dtype=np.bool_,
    )

    assets = {
        # Canonical target and auxiliary class evidence.
        "all_class_names": _seg_utf8_array(target_class_names),
        "target_classes_names": _seg_utf8_array(target_class_names),
        "auxiliary_histoselect_classes_text_embeddings": histoselect_text_embeddings.astype(
            np.float32, copy=False
        ),
        "auxiliary_histoselect_classes_names": _seg_utf8_array(
            histoselect_class_names
        ),
        "auxiliary_histoselect_classes_cosine_similarities": histoselect_cosine_similarities.astype(
            np.float32, copy=False
        ),
        "auxiliary_histoselect_classes_softmax_probabilities": histoselect_softmax_probabilities,
        "auxiliary_histoselect_classes_softmax_entropy": histoselect_softmax_entropy,
        "target_classes_text_embeddings": target_text_embeddings.astype(
            np.float32, copy=False
        ),
        "target_classes_cosine_similarities": target_cosine_similarities.astype(
            np.float32, copy=False
        ),
        "target_classes_softmax_probabilities": target_softmax_probabilities,
        "target_classes_softmax_entropy": target_softmax_entropy,
        # CHANGE for SEG Pipeline: NaN means ground-truth class coverage was not supplied, not zero coverage.
        "ratios_of_target_classes_per_patch": ratios,
        "has_png_files": has_png_files,
        "image_file_paths": _seg_utf8_array(image_file_paths),
        # CHANGE for SEG Pipeline: only target-positive rows receive paired relative PNG paths.
        "mask_file_paths": _seg_utf8_array(mask_file_paths),
    }
    # CHANGE for SEG Pipeline: persist the same six spatial summaries for the
    # dense CONCH attention map attached to every patch.  Keep the original
    # attention_maps dataset unchanged; summarize_attention_batch performs the
    # validated nonnegative unit-mass normalization used by downstream models.
    if "attention_maps" in feature_assets:
        from SegmentationModel.common.models.attention import (
            SPATIAL_SUMMARY_NAMES,
            summarize_attention_batch,
        )

        dense_attention_maps = np.asarray(
            feature_assets["attention_maps"], dtype=np.float32
        )
        if dense_attention_maps.shape != (row_count, 14, 14):
            raise ValueError(
                "Dense CONCH attention shape mismatch: expected "
                f"{(row_count, 14, 14)}, got {dense_attention_maps.shape}"
            )
        if row_count:
            (
                _normalized_attention_maps,
                attention_summaries,
                attention_summary_available,
            ) = summarize_attention_batch(dense_attention_maps)
        else:
            attention_summaries = np.empty(
                (0, len(SPATIAL_SUMMARY_NAMES)), dtype=np.float32
            )
            attention_summary_available = np.empty((0,), dtype=np.float32)
        assets["attention_summaries"] = attention_summaries
        assets["attention_summary_names"] = _seg_utf8_array(
            SPATIAL_SUMMARY_NAMES
        )
        attention_summary_unavailable_count = int(
            np.count_nonzero(attention_summary_available == 0)
        )
    else:
        attention_summary_unavailable_count = 0
    # CHANGE for SEG Pipeline: save positive gradient evidence sparsely with an exact HDF5-row join key.
    if attribution_target_class:
        attention_side = int(getattr(patch_encoder, "target_img_size", 224)) // 16
        if not attribution_rows:
            positive_gradient_maps = np.empty(
                (0, attention_side, attention_side),
                dtype=np.float32,
            )
        expected_shape = (len(attribution_rows), attention_side, attention_side)
        if positive_gradient_maps.shape != expected_shape:
            raise ValueError(
                "Positive SEG gradient attribution shape mismatch: expected "
                f"{expected_shape}, got {positive_gradient_maps.shape}"
            )
        # CHANGE for SEG Pipeline: compute the agreed six summaries directly
        # from the already-positive tumor-supporting attribution maps.
        from SegmentationModel.common.models.attention import (
            SPATIAL_SUMMARY_NAMES,
            summarize_positive_attribution_batch,
        )
        (
            _positive_normalized_maps,
            positive_attribution_summaries,
            _positive_attribution_available,
        ) = summarize_positive_attribution_batch(positive_gradient_maps)
        # CHANGE for SEG Pipeline: use the concise CAMELYON-facing tumor attribution dataset name.
        assets["tumor_attribution_maps"] = positive_gradient_maps
        # CHANGE for SEG Pipeline: use concise tumor-specific names for attribution summaries.
        assets["tumor_attribution_summaries"] = (
            positive_attribution_summaries
        )
        assets["tumor_attribution_summary_names"] = _seg_utf8_array(
            SPATIAL_SUMMARY_NAMES
        )
        # CHANGE for SEG Pipeline: retain only the sparse tumor-to-HDF5 row join key; no summary availability dataset.
        assets["tumor_attribution_h5_indices"] = np.asarray(
            attribution_rows,
            dtype=np.int64,
        )
    attributes = {
        "all_class_names": {
            "definition": "backward-compatible alias of target_classes_names"
        },
        "target_classes_names": {
            "definition": "ordered classes from the paired dataset prompt JSON"
        },
        "auxiliary_histoselect_classes_text_embeddings": {
            "encoder": getattr(patch_encoder, "enc_name", None),
            "row_alignment": "auxiliary_histoselect_classes_names",
            "prompt_source": "hardcoded HistoSelect classes and templates",
            "normalized": True,
        },
        "auxiliary_histoselect_classes_names": {
            "definition": "hardcoded HistoSelect auxiliary class order"
        },
        "auxiliary_histoselect_classes_cosine_similarities": {
            "row_alignment": "coords",
            "column_alignment": "auxiliary_histoselect_classes_names",
            "definition": "features_projected_to_text_space @ auxiliary_histoselect_classes_text_embeddings.T",
        },
        "auxiliary_histoselect_classes_softmax_probabilities": {
            "row_alignment": "coords",
            "column_alignment": "auxiliary_histoselect_classes_names",
            "definition": "softmax(CONCH_logit_scale * auxiliary_histoselect_classes_cosine_similarities)",
            "conch_logit_scale": conch_logit_scale,
            "normalization_scope": "HistoSelect auxiliary classes only",
        },
        "auxiliary_histoselect_classes_softmax_entropy": {
            "row_alignment": "coords",
            "source": "auxiliary_histoselect_classes_softmax_probabilities",
            "definition": "-sum(p * ln(p)) / ln(number of HistoSelect auxiliary classes)",
            "logarithm_base": "e",
            "range": "[0, 1]",
        },
        "target_classes_text_embeddings": {
            "encoder": getattr(patch_encoder, "enc_name", None),
            "row_alignment": "target_classes_names",
            "prompt_set_path": str(getattr(patch_encoder, "seg_prompt_config_path", "")),
            "normalized": True,
        },
        "target_classes_cosine_similarities": {
            "row_alignment": "coords",
            "column_alignment": "target_classes_names",
            "definition": "features_projected_to_text_space @ target_classes_text_embeddings.T",
        },
        "target_classes_softmax_probabilities": {
            "row_alignment": "coords",
            "column_alignment": "target_classes_names",
            "definition": "softmax(CONCH_logit_scale * target_classes_cosine_similarities)",
            "conch_logit_scale": conch_logit_scale,
            "normalization_scope": "dataset target classes only",
        },
        "target_classes_softmax_entropy": {
            "row_alignment": "coords",
            "source": "target_classes_softmax_probabilities",
            "definition": "-sum(p * ln(p)) / ln(number of dataset target classes)",
            "logarithm_base": "e",
            "range": "[0, 1]",
        },
        "ratios_of_target_classes_per_patch": {
            "row_alignment": "coords",
            "column_alignment": "target_classes_names",
            "pixel_space": "WSI mask level 0; no resizing",
            "unavailable_value": "NaN",
            "reused_annotation_row_count": annotation_reused_count,
            "precomputed_coordinate_ratio_row_count": annotation_precomputed_count,
            "precomputed_coordinate_mask_png_count": precomputed_mask_png_count,
            "newly_scanned_mask_row_count": annotation_scanned_count,
        },
        "has_png_files": {
            "row_alignment": "coords",
            "definition": "true only when both allowlisted-value image and mask PNGs exist",
            "png_export_mask_values": sorted(export_mask_values),
            "reused_png_hardlink_count": png_hardlink_count,
        },
        "image_file_paths": {
            "row_alignment": "coords",
            "relative_to": "TRIDENT job_dir",
            "unavailable_value": "empty string",
        },
        "mask_file_paths": {
            "row_alignment": "coords",
            "relative_to": "TRIDENT job_dir",
            "mask_encoding": "original WSI mask pixel values",
            "mask_value_to_target_class": value_mapping,
            "png_export_mask_values": sorted(export_mask_values),
            "pixel_space": "WSI mask level 0; no resizing",
            "unavailable_value": "empty string",
        },
    }
    if "attention_summaries" in assets:
        attributes["attention_summaries"] = {
            "row_alignment": "coords",
            "column_alignment": "attention_summary_names",
            "source": "attention_maps",
            "transform": "nonnegative unit-mass normalization before summarization",
            "unavailable_rows": "summary values are zero-filled",
            "unavailable_row_count": attention_summary_unavailable_count,
        }
        attributes["attention_summary_names"] = {
            "definition": "ordered columns of attention_summaries"
        }
    # CHANGE for SEG Pipeline: make the sparse positive gradient-attribution method explicit in HDF5 metadata.
    if attribution_target_class:
        attributes["tumor_attribution_maps"] = {
            "row_alignment": "tumor_attribution_h5_indices",
            "target_class": attribution_target_class,
            "method": "maximum(sum(last_visual_tokens * d(target cosine similarity)/d(last_visual_tokens), token channels), 0)",
            "gradient_based": True,
            "normalization": "sum(map) = 1 when nonzero positive mass exists",
            "values": "nonnegative evidence increasing the configured target cosine similarity",
            "visual_encoder_passes_for_selected_patch": 2,
            "storage_dtype": "float32",
        }
        # CHANGE for SEG Pipeline: document that summaries use the stored positive attribution map.
        attributes["tumor_attribution_summaries"] = {
            "row_alignment": "tumor_attribution_h5_indices",
            "column_alignment": "tumor_attribution_summary_names",
            "source": "tumor_attribution_maps",
            "transform": "already nonnegative and sum-normalized when positive mass exists",
            "zero_positive_mass_rows": "summary values are zero-filled",
        }
        attributes["tumor_attribution_summary_names"] = {
            "definition": "ordered columns of tumor_attribution_summaries"
        }
        attributes["tumor_attribution_h5_indices"] = {
            "definition": "indices into coords and all other per-patch HDF5 datasets",
            "selection": "ground-truth mask contains a value mapped to the configured attribution target class",
            "target_class": attribution_target_class,
        }
    return assets, attributes


def _warn_ctx_fallback_once(key: str, message: str) -> None:
    if key not in _WARNED_CTX_FALLBACKS:
        warnings.warn(message)
        _WARNED_CTX_FALLBACKS.add(key)


def _dataloader_context_candidates(num_workers: int):
    if not num_workers or num_workers <= 0:
        return [None]

    candidates = []
    # Prefer fork on POSIX to avoid spawn pickling issues with complex objects.
    for method in ('fork', 'spawn'):
        try:
            if method in mp.get_all_start_methods():
                ctx = mp.get_context(method)
                if ctx not in candidates:
                    candidates.append(ctx)
        except (ValueError, AttributeError):
            continue

    candidates.append(None)
    return candidates


def _run_with_dataloader_ctx_fallback(run_fn, num_workers: int, warn_key: str, warn_msg: str, fail_label: str):
    """
    Try `run_fn(ctx)` for each candidate multiprocessing context. Only
    pickling-related errors are swallowed (so we can fall back to the next
    candidate, e.g. 'fork' or single-process). Any other error propagates.
    """
    last_err = None
    for ctx in _dataloader_context_candidates(num_workers):
        try:
            return run_fn(ctx)
        except Exception as err:
            is_pickling_issue = any(msg in str(err) for msg in _SPAWN_PICKLING_MSGS)
            # `ctx is None` is the single-process fallback: nothing left to try.
            if ctx is None or not is_pickling_issue:
                raise
            last_err = err
            _warn_ctx_fallback_once(warn_key, warn_msg)

    raise last_err if last_err is not None else RuntimeError(f'Failed to build {fail_label}')


class WSI:
    """
    The `WSI` class provides an interface to work with Whole Slide Images (WSIs). 
    It supports lazy initialization, metadata extraction, tissue segmentation,
    patching, and feature extraction. The class handles various WSI file formats and 
    offers utilities for integration with AI models.

    Attributes:
        slide_path (str):
            Path to the WSI file.
        name (str):
            Name of the WSI (inferred from the file path if not provided).
        custom_mpp_keys (dict):
            Custom keys for extracting microns per pixel (MPP) and magnification metadata.
        lazy_init (bool):
            User preference indicating whether initialization should be deferred.
        _initialized (bool):
            Internal runtime flag indicating whether the backend has been initialized.
        tissue_seg_path (str):
            Path to a tissue segmentation mask (if available).
        width (int):
            Width of the WSI in pixels (set during lazy initialization).
        height (int):
            Height of the WSI in pixels (set during lazy initialization).
        dimensions (Tuple[int, int]):
            (width, height) tuple of the WSI (set during lazy initialization).
        mpp (float):
            Microns per pixel (set during lazy initialization or inferred).
        mag (float):
            Estimated magnification level (set during lazy initialization or inferred).
        level_count (int):
            Number of resolution levels in the WSI (set during lazy initialization).
        level_downsamples (List[float]):
            Downsampling factors for each pyramid level (set during lazy initialization).
        level_dimensions (List[Tuple[int, int]]):
            Dimensions of the WSI at each pyramid level (set during lazy initialization).
        properties (dict):
            Metadata properties extracted from the image backend (set during lazy initialization).
        img (Any):
            Backend-specific image object used for reading regions (set during lazy initialization).
        gdf_contours (geopandas.GeoDataFrame):
            Tissue segmentation mask as a GeoDataFrame, if available (set during lazy initialization).
    """

    def __init__(
        self,
        slide_path: str,
        name: Optional[str] = None,
        tissue_seg_path: Optional[str] = None,
        custom_mpp_keys: Optional[List[str]] = None,
        lazy_init: bool = True,
        mpp: Optional[float] = None,
        max_workers: Optional[int] = None,
    ):
        """
        Initialize the `WSI` object for working with a Whole Slide Image (WSI).

        Parameters:
            slide_path (str):
                Path to the WSI file.
            name (str, optional):
                Optional name for the WSI. Defaults to the filename (without extension).
            tissue_seg_path (str, optional):
                Path to the tissue segmentation mask file. Defaults to None.
            custom_mpp_keys (Optional[List[str]]):
                Custom keys for extracting MPP and magnification metadata. Defaults to None.
            lazy_init (bool, optional):
                If True, defer loading the WSI until required. Defaults to True.
            mpp (float, optional):
                If not None, will be the reference micron per pixel (mpp). Handy when mpp is not provided in the WSI.
            max_workers (Optional[int]):
                Maximum number of workers for data loading.

        """
        self.slide_path = slide_path
        if name is None:
            self.name, self.ext = splitext(os.path.basename(slide_path)) 
        else:
            self.name, self.ext = splitext(name)
        self.tissue_seg_path = tissue_seg_path
        self.custom_mpp_keys = custom_mpp_keys

        self.width, self.height = None, None  # Placeholder dimensions
        self.mpp = mpp  # Placeholder microns per pixel. Defaults will be None unless specified in constructor. 
        self.mag = None  # Placeholder magnification
        # Public configuration flag (do not mutate at runtime).
        self.lazy_init = lazy_init
        # Internal runtime state flag.
        self._initialized = False
        self.max_workers = max_workers

        if not self.lazy_init:
            self._lazy_initialize()

    def __repr__(self) -> str:
        if self._initialized:
            return f"<width={self.width}, height={self.height}, backend={self.__class__.__name__}, mpp={self.mpp}, mag={self.mag}>"
        else:
            return f"<name={self.name}>"

    def __enter__(self) -> "WSI":
        """Enable use as a context manager (`with ... as wsi`)."""
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        """Always release resources when leaving a context."""
        self.release()
        return False
    
    def _lazy_initialize(self) -> None:
        """
        Perform lazy initialization of internal attributes for the WSI interface.

        This method is intended to be called by subclasses of `WSI`, and should not be used directly.
        It sets default values for key image attributes and optionally loads a tissue segmentation mask
        if a path is provided. Subclasses must override this method to implement backend-specific behavior.

        Raises:
            FileNotFoundError:
                If the tissue segmentation mask file is provided but cannot be found.

        Notes:
        This method sets the following attributes:
        - `img`, `dimensions`, `width`, `height`: placeholder image properties (set to None).
        - `level_count`, `level_downsamples`, `level_dimensions`: multiresolution placeholders (None).
        - `properties`, `mag`: metadata and magnification (None).
        - `gdf_contours`: loaded from `tissue_seg_path` if available.
        """

        if not self._initialized:
            self.img = None
            self.dimensions = None
            self.width, self.height = None, None
            self.level_count = None
            self.level_downsamples = None
            self.level_dimensions = None
            self.properties = None
            self.mag = None
            if self.tissue_seg_path is not None:
                import geopandas as gpd
                try:
                    self.gdf_contours = gpd.read_file(self.tissue_seg_path)
                except FileNotFoundError:
                    raise FileNotFoundError(f"Tissue segmentation file not found: {self.tissue_seg_path}")

    def create_patcher(
        self, 
        patch_size: int, 
        src_pixel_size: Optional[float] = None, 
        dst_pixel_size: Optional[float] = None, 
        src_mag: Optional[int] = None, 
        dst_mag: Optional[int] = None, 
        overlap: int = 0, 
        mask: Optional[gpd.GeoDataFrame] = None,
        coords_only: bool = False, 
        custom_coords:  Optional[np.ndarray] = None,
        threshold: float = 0.15,
        pil: bool = False,
    ) -> WSIPatcher:
        """
        Create a patcher object for extracting patches from the WSI.

        Parameters:
            patch_size (int):
                Size of each patch in pixels.
            src_pixel_size (float, optional):
                Source pixel size. Defaults to None.
            dst_pixel_size (float, optional):
                Destination pixel size. Defaults to None.
            src_mag (int, optional):
                Source magnification. Defaults to None.
            dst_mag (int, optional):
                Destination magnification. Defaults to None.
            overlap (int, optional):
                Overlap between patches in pixels. Defaults to 0.
            mask (Optional[gpd.GeoDataFrame]):
                Mask for patching. Defaults to None.
            coords_only (bool, optional):
                Whether to only return coordinates. Defaults to False.
            custom_coords (Optional[np.ndarray]):
                Custom coordinates to use. Defaults to None.
            threshold (float, optional):
                Threshold for tissue detection. Defaults to 0.15.
            pil (bool, optional):
                Whether to use PIL for image reading. Defaults to False.

        Returns:
            WSIPatcher: An object for extracting patches.

        Example
        -------
        >>> patcher = wsi.create_patcher(patch_size=512, src_pixel_size=0.25, dst_pixel_size=0.5)
        >>> for patch in patcher:
        ...     process(patch)
        """
        return WSIPatcher(
            self, patch_size, src_pixel_size, dst_pixel_size, src_mag, dst_mag,
            overlap, mask, coords_only, custom_coords, threshold, pil
        )
    
    def _fetch_magnification(self, custom_mpp_keys: Optional[List[str]] = None) -> int:
        """
        Calculate the magnification level of the WSI based on the microns per pixel (MPP) value or other metadata.
        The magnification levels are 
        approximated to commonly used values such as 80x, 40x, 20x, etc. If the MPP is unavailable or insufficient 
        for calculation, it attempts to fallback to metadata-based values.

        Parameters:
            custom_mpp_keys (Optional[List[str]], optional):
                Custom keys to search for MPP values in the WSI properties. Defaults to None.

        Returns:
            Optional[int]: The approximated magnification level, or None if the magnification could not be determined.

        Raises:
            ValueError:
                If the identified MPP is too low for valid magnification values.

        Example
        -------
        >>> mag = wsi._fetch_magnification()
        >>> print(mag)
        40
        """
        if self.mpp is None:
            mpp_x = self._fetch_mpp(custom_mpp_keys)
        else:
            mpp_x = self.mpp

        if mpp_x is not None:
            if mpp_x < 0.16:
                return 80
            elif mpp_x < 0.2:
                return 60
            elif mpp_x < 0.3:
                return 40
            elif mpp_x < 0.6:
                return 20
            elif mpp_x < 1.2:
                return 10
            elif mpp_x < 2.4:
                return 5
            else:
                raise ValueError(f"Identified mpp is very low: mpp={mpp_x}. Most WSIs are at 20x, 40x magnification.")

    def _segment_semantic(
        self, 
        segmentation_model: SegmentationModel,
        target_mag: int, 
        verbose: bool,
        device: str,
        batch_size: int,
        collate_fn,
        num_workers: Optional[int],
        inference_fn
    ):
        """
        Segment semantic regions in the WSI using a specified segmentation model.

        Parameters:
            segmentation_model (SegmentationModel):
                Model to use for segmentation.
            target_mag (int):
                Perform segmentation at this magnification.
            verbose (bool, optional):
                Whether to print segmentation progress. Defaults to False.
            device (str):
                The computation device to use (e.g., 'cuda:0' for GPU or 'cpu' for CPU).
            batch_size (int, optional):
                Batch size for processing patches. Defaults to 16.
            collate_fn (optional):
                Custom collate function used in the dataloader. It must return a dictionary containing at least
                `xcoords` and `ycoords` (level-0 coordinates), and `img` if `inference_fn` is not provided.
            num_workers (Optional[int], optional):
                Number of workers to use for the tile dataloader. If None, the number of workers is automatically
                inferred. Defaults to None.
            inference_fn (optional):
                Function used during inference. Called as `inference_fn(model, batch, device)` where `batch` is the
                batch returned by `collate_fn` (if provided) or `(img, (xcoords, ycoords))` otherwise. Must return a
                tensor with shape `(B, H, W)` and dtype `uint8`.

        Returns:
            Tuple[np.ndarray, float]: A downscaled H x W np.ndarray containing class predictions and its downscale factor.
        """
        # Get patch iterator
        destination_mpp = 10 / target_mag
        patcher = self.create_patcher(
            patch_size = segmentation_model.input_size,
            src_pixel_size = self.mpp,
            dst_pixel_size = destination_mpp,
            mask=self.gdf_contours if hasattr(self, "gdf_contours") else None
        )
        patcher.interpolation = getattr(segmentation_model, "interpolation", None)
        precision = segmentation_model.precision
        eval_transforms = segmentation_model.eval_transforms
        dataset = WSIPatcherDataset(patcher, eval_transforms)
        inferred_workers = get_num_workers(batch_size, max_workers=self.max_workers) if num_workers is None else num_workers

        dataloader_kwargs = dict(
            dataset=dataset,
            batch_size=batch_size,
            collate_fn=collate_fn,
            num_workers=inferred_workers,
            pin_memory=False,
        )

        mpp_reduction_factor = self.mpp / destination_mpp
        width, height = self.get_dimensions()
        width, height = int(round(width * mpp_reduction_factor)), int(round(height * mpp_reduction_factor))

        def _process_batches(ctx):
            dl_kwargs = dict(dataloader_kwargs)
            if ctx is not None:
                dl_kwargs['multiprocessing_context'] = ctx
            dataloader = DataLoader(**dl_kwargs)
            iterator = tqdm(dataloader) if verbose else dataloader
            local_mask = np.zeros((height, width), dtype=np.uint8)

            for batch in iterator:

                with torch.autocast(device_type=device.split(":")[0], dtype=precision, enabled=(precision != torch.float32)):
                    if collate_fn is not None:
                        if 'xcoords' not in batch or 'ycoords' not in batch:
                            raise ValueError(f"collate_fn must return level 0 patch coordinates in 'xcoords' and 'ycoords'")
                        xcoords, ycoords = torch.tensor(batch['xcoords']), torch.tensor(batch['ycoords'])
                        if inference_fn is None:
                            if 'img' not in batch:
                                raise ValueError(f"collate_fn must return the raw tile in 'img' if inference_fn is not provided.")
                            imgs = batch['img']
                    else:
                        imgs, (xcoords, ycoords) = batch

                    if inference_fn is not None:
                        preds = inference_fn(segmentation_model, batch, device).cpu().numpy()
                    else:
                        imgs = imgs.to(device, dtype=precision)  # Move to device and match dtype
                        preds = segmentation_model(imgs).cpu().numpy()

                x_starts = np.clip(np.round(xcoords.numpy() * mpp_reduction_factor).astype(int), 0, width - 1) # clip for starts
                y_starts = np.clip(np.round(ycoords.numpy() * mpp_reduction_factor).astype(int), 0, height - 1)
                x_ends = np.clip(x_starts + segmentation_model.input_size, 0, width)
                y_ends = np.clip(y_starts + segmentation_model.input_size, 0, height)
                
                for i in range(len(preds)):
                    x_start, x_end = x_starts[i], x_ends[i]
                    y_start, y_end = y_starts[i], y_ends[i]
                    if x_start >= x_end or y_start >= y_end: # invalid patch
                        continue
                    patch_pred = preds[i][:y_end - y_start, :x_end - x_start]
                    local_mask[y_start:y_end, x_start:x_end] += patch_pred
            return local_mask

        predicted_mask = _run_with_dataloader_ctx_fallback(
            _process_batches,
            inferred_workers,
            'segmentation_spawn_fallback',
            "[WSI] Falling back to a fork-based DataLoader context for segmentation due to pickling limits.",
            'segmentation dataloader',
        )
        return predicted_mask, mpp_reduction_factor

    @torch.inference_mode()
    def segment_tissue(
        self,
        segmentation_model: SegmentationModel,
        target_mag: int = 10,
        holes_are_tissue: bool = True,
        job_dir: Optional[str] = None,
        batch_size: int = 16,
        device: str = 'cuda:0',
        verbose=False,
        num_workers=None,
        visualization_max_dimension: int = 1000,
    ) -> Union[str, gpd.GeoDataFrame]:
        """
        Segment tissue regions in the WSI using a specified segmentation model.
        It processes the WSI at a target magnification level, optionally 
        treating holes in the mask as tissue. The segmented regions are saved as thumbnails and GeoJSON contours.

        Parameters:
            segmentation_model (SegmentationModel):
                The model used for tissue segmentation.
            target_mag (int, optional):
                Target magnification level for segmentation. Defaults to 10.
            holes_are_tissue (bool, optional):
                Whether to treat holes in the mask as tissue. Defaults to True.
            job_dir (Optional[str], optional):
                Directory to save the segmentation results. If None, this method directly returns the contours as a
                GeoDataFrame without saving files. Defaults to None.
            batch_size (int, optional):
                Batch size for processing patches. Defaults to 16.
            device (str):
                The computation device to use (e.g., 'cuda:0' for GPU or 'cpu' for CPU).
            verbose (bool, optional):
                Whether to print segmentation progress. Defaults to False.
            num_workers (Optional[int], optional):
                Number of workers to use for the tile dataloader. If None, the number of workers is automatically
                inferred. Defaults to None.
            visualization_max_dimension (int, optional):
                Maximum pixel dimension of the saved thumbnail and contour
                visualization. Defaults to 1000. Very large values increase
                visualization memory use, rendering time, and output size.

        Returns:
            Union[str, gpd.GeoDataFrame]: The absolute path to the GeoJSON if `job_dir` is not None; otherwise a GeoDataFrame.

        Example
        -------
        >>> wsi.segment_tissue(segmentation_model, target_mag=10, job_dir="output_dir")
        >>> # Results saved in "output_dir"
        """

        self._lazy_initialize()
        segmentation_model.to(device)
        max_dimension = int(visualization_max_dimension)
        if max_dimension < 1:
            raise ValueError("visualization_max_dimension must be positive")
        if self.width > self.height:
            thumbnail_width = max_dimension
            thumbnail_height = max(
                1, int(thumbnail_width * self.height / self.width)
            )
        else:
            thumbnail_height = max_dimension
            thumbnail_width = max(
                1, int(thumbnail_height * self.width / self.height)
            )
        thumbnail = self.get_thumbnail((thumbnail_width, thumbnail_height))

        # dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=0, pin_memory=True)

        predicted_mask, mpp_reduction_factor = self._segment_semantic(
            segmentation_model,
            target_mag,
            verbose,
            device,
            batch_size,
            None,
            num_workers,
            None
        )
        
        # Post-process the mask
        predicted_mask = (predicted_mask > 0).astype(np.uint8) * 255

        # # Fill holes if desired
        # if not holes_are_tissue:
        #     holes, _ = cv2.findContours(predicted_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        #     for hole in holes:
        #         cv2.drawContours(predicted_mask, [hole], 0, 255, -1)

        gdf_contours = mask_to_gdf(
            mask=predicted_mask,
            max_nb_holes=0 if holes_are_tissue else 20,
            min_contour_area=1000,
            pixel_size=self.mpp,
            contour_scale=1/mpp_reduction_factor
        )
        if job_dir is not None:

            # Save thumbnail image
            thumbnail_saveto = os.path.join(job_dir, 'thumbnails', f'{self.name}.jpg')
            os.makedirs(os.path.dirname(thumbnail_saveto), exist_ok=True)
            thumbnail.save(thumbnail_saveto)

            # Save geopandas contours
            gdf_saveto = os.path.join(job_dir, 'contours_geojson', f'{self.name}.geojson')
            os.makedirs(os.path.dirname(gdf_saveto), exist_ok=True)
            gdf_contours.set_crs("EPSG:3857", inplace=True)  # used to silent warning // Web Mercator
            gdf_contours.to_file(gdf_saveto, driver="GeoJSON")
            self.gdf_contours = gdf_contours
            self.tissue_seg_path = gdf_saveto

            # Draw the contours on the thumbnail image
            contours_saveto = os.path.join(job_dir, 'contours', f'{self.name}.jpg')
            annotated = np.array(thumbnail)
            overlay_gdf_on_thumbnail(gdf_contours, annotated, contours_saveto, thumbnail_width / self.width)

            return gdf_saveto
        else:
            return gdf_contours

    @torch.inference_mode()
    def segment_semantic(
        self,
        segmentation_model: SegmentationModel,
        target_mag: int = 10,
        batch_size: int = 16,
        device: str = 'cuda:0',
        verbose=False,
        num_workers=None,
        collate_fn=None,
        inference_fn=None,
        return_contours=False
    ) -> Union[Tuple[np.ndarray, float], Tuple[np.ndarray, float, gpd.GeoDataFrame]]:
        """
        Segment semantic regions in the WSI using a specified segmentation model.

        Parameters:
            segmentation_model (SegmentationModel):
                The model used for tissue segmentation.
            target_mag (int, optional):
                Target magnification level for segmentation. Defaults to 10.
            batch_size (int, optional):
                Batch size for processing patches. Defaults to 16.
            device (str):
                The computation device to use (e.g., 'cuda:0' for GPU or 'cpu' for CPU).
            verbose (bool, optional):
                Whether to print segmentation progress. Defaults to False.
            num_workers (Optional[int], optional):
                Number of workers to use for the tile dataloader. If None, the number of workers is automatically
                inferred. Defaults to None.
            collate_fn (optional):
                Custom collate function used in the dataloader. It must return a dictionary containing at least
                `xcoords` and `ycoords` (level-0 coordinates), and `img` if `inference_fn` is not provided.
            inference_fn (optional):
                Function used during inference. Called as `inference_fn(model, batch, device)` where `batch` is the
                batch returned by `collate_fn` (if provided) or `(img, (xcoords, ycoords))` otherwise. Must return a
                tensor with shape `(B, H, W)` and dtype `uint8`.
            return_contours (bool, optional):
                Whether to return the contours of each class in a GeoDataFrame. Defaults to False.

        Returns:
            Union[Tuple[np.ndarray, float], Tuple[np.ndarray, float, gpd.GeoDataFrame]]:
                A downscaled H x W np.ndarray containing class predictions and its downscale factor. If
                `return_contours` is True, also returns the contours of each class in a GeoDataFrame.

        Example
        -------
        >>> wsi.segment_tissue(segmentation_model, target_mag=10, job_dir="output_dir")
        >>> # Results saved in "output_dir"
        """
        import pandas as pd
        import geopandas as gpd

        self._lazy_initialize()
        segmentation_model.to(device)

        predicted_mask, mpp_reduction_factor = self._segment_semantic(
            segmentation_model,
            target_mag,
            verbose,
            device,
            batch_size,
            collate_fn,
            num_workers,
            inference_fn
        )

        if not return_contours:
            return predicted_mask, mpp_reduction_factor

        gdfs = []
        unique_labels = np.unique(predicted_mask)
        for unique_label in unique_labels:
            if unique_label == 0:
                continue

            gdf_contours = mask_to_gdf(
                mask=(predicted_mask == unique_label).astype(np.uint8),
                max_nb_holes=20,
                min_contour_area=1000,
                pixel_size=self.mpp,
                contour_scale=1/mpp_reduction_factor
            )
            gdfs.append(gdf_contours)
        
        if len(gdfs) > 0:
            gdf = pd.concat(gdfs)
        else:
            gdf = gpd.GeoDataFrame()

        return predicted_mask, mpp_reduction_factor, gdf
        

    def get_best_level_and_custom_downsample(
        self,
        downsample: float,
        tolerance: float = 0.01
    ) -> Tuple[int, float]:
        """
        Determine the best level and custom downsample factor to approximate a desired downsample value.

        Parameters:
            downsample (float):
                The desired downsample factor.
            tolerance (float, optional):
                Tolerance for rounding differences. Defaults to 0.01.

        Returns:
            Tuple[int, float]: The closest resolution level and the custom downsample factor.

        Raises:
            ValueError:
                If no suitable resolution level is found for the specified downsample factor.

        Example
        -------
        >>> level, custom_downsample = wsi.get_best_level_and_custom_downsample(2.5)
        >>> print(level, custom_downsample)
        2, 1.1
        """
        level_downsamples = self.level_downsamples

        # First, check for an exact match within tolerance
        for level, level_downsample in enumerate(level_downsamples):
            if abs(level_downsample - downsample) <= tolerance:
                return level, 1.0  # Exact match, no custom downsampling needed

        if downsample >= level_downsamples[0]:
            # Downsampling: find the highest level_downsample less than or equal to the desired downsample
            closest_level = None
            closest_downsample = None
            for level, level_downsample in enumerate(level_downsamples):
                if level_downsample <= downsample:
                    closest_level = level
                    closest_downsample = level_downsample
                else:
                    break  # Since level_downsamples are sorted, no need to check further
            if closest_level is not None:
                custom_downsample = downsample / closest_downsample
                return closest_level, custom_downsample
        else:
            # Upsampling: find the smallest level_downsample greater than or equal to the desired downsample
            for level, level_downsample in enumerate(level_downsamples):
                if level_downsample >= downsample:
                    custom_downsample = level_downsample / downsample
                    return level, custom_downsample

        # If no suitable level is found, raise an error
        raise ValueError(f"No suitable level found for downsample {downsample}.")

    def extract_tissue_coords(
        self,
        target_mag: int,
        patch_size: int,
        save_coords: str,
        overlap: int = 0,
        min_tissue_proportion: float  = 0.,
    ) -> str:
        """
        Extract patch coordinates from tissue regions in the WSI.
        It generates coordinates of patches at the specified 
        magnification and saves the results in an HDF5 file.

        Parameters:
            target_mag (int):
                Target magnification level for the patches.
            patch_size (int):
                Size of each patch at the target magnification.
            save_coords (str):
                Directory path to save the extracted coordinates.
            overlap (int, optional):
                Overlap between patches in pixels. Defaults to 0.
            min_tissue_proportion (float, optional):
                Minimum proportion of the patch under tissue to be kept. Defaults to 0.

        Returns:
            str: The absolute file path to the saved HDF5 file containing the patch coordinates.

        Example
        -------
        >>> coords_path = wsi.extract_tissue_coords(20, 256, "output_coords", overlap=32)
        >>> print(coords_path)
        output_coords/patches/sample_name_patches.h5
        """

        self._lazy_initialize()

        patcher = self.create_patcher(
            patch_size=patch_size,
            src_mag=self.mag,
            dst_mag=target_mag,
            mask=self.gdf_contours if hasattr(self, "gdf_contours") else None,
            coords_only=True,
            overlap=overlap,
            threshold=min_tissue_proportion,
        )

        coords_to_keep = [(x, y) for x, y in patcher]

        os.makedirs(os.path.join(save_coords, 'patches'), exist_ok=True)
        out_fname = os.path.join(save_coords, 'patches', str(self.name) + '_patches.h5')
        coords_to_h5(coords_to_keep, out_fname, patch_size, self.mag, target_mag,
                     save_coords, self.width, self.height, self.name, overlap)
        return out_fname

    def visualize_coords(
        self,
        coords_path: str,
        save_patch_viz: str,
        visualization_max_dimension: int = 1000,
    ) -> str:
        """
        Overlay patch coordinates onto a scaled thumbnail of the WSI.
        
        Parameters:
            coords_path (str):
                Path to the file containing the patch coordinates.
            save_patch_viz (str):
                Directory path to save the visualization image.
            visualization_max_dimension (int, optional):
                Maximum pixel dimension of the retained-patch-grid
                visualization. Defaults to 1000. Very large values increase
                visualization memory use, rendering time, and output size.

        Returns:
            str: The file path to the saved visualization image.

        Example
        -------
        >>> viz_path = wsi.visualize_coords("output_coords/sample_name_patches.h5", "output_viz")
        >>> print(viz_path)
        output_viz/sample_name.png
        """

        self._lazy_initialize()

        try:
            coords_attrs, coords = read_coords(coords_path)  # Coords are ALWAYS wrt. level 0 of the slide.
            patch_size = coords_attrs.get('patch_size', None)
            level0_magnification = coords_attrs.get('level0_magnification', None)
            target_magnification = coords_attrs.get('target_magnification', None)
            overlap = coords_attrs.get('overlap', 'NA')
            
            if None in (patch_size, level0_magnification, target_magnification):
                raise KeyError('Missing essential attributes in coords_attrs.')

        except (KeyError, FileNotFoundError, ValueError) as e:
            warnings.warn(f"Cannot read using Trident coords format ({str(e)}). Trying with CLAM/Fishing-Rod.")
            patcher = WSIPatcher.from_legacy_coords_file(self, coords_path, coords_only=True)
        
        else:
            patcher = self.create_patcher(
                patch_size=patch_size,
                src_mag=level0_magnification,
                dst_mag=target_magnification,
                custom_coords=coords,
                coords_only=True
            )

        img = patcher.visualize(
            max_dimension=visualization_max_dimension
        )

        # Save visualization
        os.makedirs(save_patch_viz, exist_ok=True)
        viz_coords_path = os.path.join(save_patch_viz, f'{self.name}.jpg')
        img.save(viz_coords_path)
        return viz_coords_path

    def dump_patches(
        self,
        coords_path: str,
        save_patches_dir: str,
        max_patches: int = 0,
        image_format: str = "png",
        jpeg_quality: int = 90,
    ) -> str:
        """
        Dump patch images to disk for debugging/inspection.

        This reads a Trident coords H5 file (or legacy coords if needed), iterates the
        corresponding patches, and writes them under `save_patches_dir/<slide_name>/`.

        Parameters:
            coords_path (str):
                Path to a coords .h5 file produced by TRIDENT.
            save_patches_dir (str):
                Output directory to store patch images.
            max_patches (int, optional):
                If > 0, cap the number of patches written. Defaults to 0 (no cap).
            image_format ({"png", "jpg"}, optional):
                Image format to write. Defaults to "png".
            jpeg_quality (int, optional):
                JPEG quality (1-100). Only used when image_format="jpg". Defaults to 90.

        Returns:
            str: Directory where patches were written.
        """
        self._lazy_initialize()

        image_format = image_format.lower().strip()
        if image_format not in {"png", "jpg"}:
            raise ValueError(f"Unsupported image_format='{image_format}'. Expected 'png' or 'jpg'.")
        if not (1 <= int(jpeg_quality) <= 100):
            raise ValueError(f"jpeg_quality must be between 1 and 100, got {jpeg_quality}.")

        try:
            coords_attrs, coords = read_coords(coords_path)  # coords are level-0
            patch_size = coords_attrs.get("patch_size", None)
            level0_magnification = coords_attrs.get("level0_magnification", None)
            target_magnification = coords_attrs.get("target_magnification", None)
            overlap = coords_attrs.get("overlap", 0)
            if None in (patch_size, level0_magnification, target_magnification):
                raise KeyError("Missing essential attributes in coords_attrs.")
        except (KeyError, FileNotFoundError, ValueError) as e:
            warnings.warn(
                f"Cannot read using Trident coords format ({str(e)}). Trying with CLAM/Fishing-Rod."
            )
            patcher = WSIPatcher.from_legacy_coords_file(self, coords_path, coords_only=False, pil=True)
        else:
            patcher = self.create_patcher(
                patch_size=patch_size,
                src_mag=level0_magnification,
                dst_mag=target_magnification,
                custom_coords=coords,
                coords_only=False,
                overlap=int(overlap) if overlap is not None else 0,
                pil=True,
            )

        out_dir = os.path.join(save_patches_dir, self.name)
        os.makedirs(out_dir, exist_ok=True)

        written = 0
        for tile, x, y in patcher:
            # tile is a PIL Image when pil=True
            out_fp = os.path.join(out_dir, f"{written:06d}_x{x}_y{y}.{image_format}")
            if image_format == "jpg":
                tile.save(out_fp, format="JPEG", quality=int(jpeg_quality), optimize=True)
            else:
                tile.save(out_fp)
            written += 1
            if max_patches and written >= max_patches:
                break

        return out_dir

    # CHANGE for SEG Pipeline: do not inference-wrap the whole extraction method because sparse tumor attribution requires autograd.
    def extract_patch_features(
        self,
        patch_encoder: torch.nn.Module,
        coords_path: str,
        save_features: str,
        device: str = 'cuda:0',
        saveas: str = 'h5',
        batch_limit: int = 512,
        verbose: bool = False
    ) -> str:
        """
        Extract feature embeddings from the WSI using a specified patch encoder.

        Parameters:
            patch_encoder (torch.nn.Module):
                The model used for feature extraction.
            coords_path (str):
                Path to the file containing patch coordinates.
            save_features (str):
                Directory path to save the extracted features.
            device (str, optional):
                Device to run feature extraction on (e.g., 'cuda:0'). Defaults to 'cuda:0'.
            saveas (str, optional):
                Format to save the features ('h5' or 'pt'). Defaults to 'h5'.
            batch_limit (int, optional):
                Maximum batch size for feature extraction. Defaults to 512.
            verbose (bool, optional):
                Whether to print patch embedding progress. Defaults to False.

        Returns:
            str: The absolute file path to the saved feature file in the specified format.

        Example
        -------
        >>> features_path = wsi.extract_features(patch_encoder, "output_coords/sample_name_patches.h5", "output_features")
        >>> print(features_path)
        output_features/sample_name.h5
        """

        self._lazy_initialize()
        patch_encoder.to(device)
        patch_encoder.eval()
        precision = getattr(patch_encoder, 'precision', torch.float32)
        patch_transforms = patch_encoder.eval_transforms

        try:
            coords_attrs, coords = read_coords(coords_path)
            coords = np.asarray(coords, dtype=np.int64)
            patch_size = coords_attrs.get('patch_size', None)
            level0_magnification = coords_attrs.get('level0_magnification', None)
            target_magnification = coords_attrs.get('target_magnification', None)            
            if None in (patch_size, level0_magnification, target_magnification):
                raise KeyError('Missing attributes in coords_attrs.')         

        except (KeyError, FileNotFoundError, ValueError) as e:
            warnings.warn(f"Cannot read using Trident coords format ({str(e)}). Trying with CLAM/Fishing-Rod.")
            patcher = WSIPatcher.from_legacy_coords_file(self, coords_path, coords_only=True, pil=True)
            # Coordinate reuse requires the explicit TRIDENT coordinate schema.
            reuse_source_path = None
            reuse_source_rows = np.empty((0,), dtype=np.int64)
            missing_rows = np.empty((0,), dtype=np.int64)

        else:
            # CHANGE for SEG Pipeline: plan exact coordinate reuse before
            # constructing the patch reader, so only absent rows touch the WSI.
            # This remains outside the legacy-format fallback: incompatible
            # reusable HDF5 files must fail loudly.
            reuse_source_path, reuse_source_rows = _seg_plan_feature_reuse(
                patch_encoder,
                self.name,
                coords,
            )
            missing_rows = np.flatnonzero(reuse_source_rows < 0)
            inference_coords = coords[missing_rows]
            patcher = self.create_patcher(
                patch_size=patch_size,
                src_mag=level0_magnification,
                dst_mag=target_magnification,
                custom_coords=inference_coords,
                coords_only=False,
                pil=True,
            )  


        dataset = WSIPatcherDataset(patcher, patch_transforms)
        if len(coords) == 0:
            warnings.warn(
                f"No patch coordinates available for slide '{self.name}'. Saving empty features."
            )
            coords_attrs = coords_attrs if 'coords_attrs' in locals() else {}
            coords = np.empty((0, 2), dtype=np.int64)
            embedding_dim = getattr(patch_encoder, "embedding_dim", None)
            if embedding_dim is None:
                features = np.empty((0,), dtype=np.float32)
            else:
                features = np.empty((0, int(embedding_dim)), dtype=np.float32)
            # CHANGE for SEG Pipeline: keep the extended CONCH HDF5 schema valid even for an empty WSI.
            extra_empty_assets = {}
            if hasattr(patch_encoder, "forward_with_attention"):
                attention_side = int(getattr(patch_encoder, "target_img_size", 224)) // 16
                extra_empty_assets = {
                    # CHANGE for SEG Pipeline: store only the non-duplicated text-space CONCH projection.
                    "features_projected_to_text_space": np.empty(
                        (0, 512), dtype=np.float32
                    ),
                    "attention_maps": np.empty(
                        (0, attention_side, attention_side),
                        # CHANGE for SEG Pipeline: preserve CONCH attention maps at their computed float32 precision.
                        dtype=np.float32,
                    ),
                    "cls_attention_weights": np.empty((0,), dtype=np.float32),
                }
            # CHANGE for SEG Pipeline: preserve the complete requested class/provenance schema for empty WSIs.
            seg_empty_assets, seg_empty_attributes = _segmentation_h5_assets(
                self,
                patch_encoder,
                {"features": features, **extra_empty_assets},
                coords,
                coords_attrs,
                coords_path,
                self.name,
            )
            os.makedirs(save_features, exist_ok=True)
            if saveas == 'h5':
                model_name = patch_encoder.enc_name if hasattr(patch_encoder, 'enc_name') else None
                save_h5(
                    os.path.join(save_features, f'{self.name}.{saveas}'),
                    assets={
                        'features': features,
                        'coords': coords,
                        # CHANGE for SEG Pipeline: add empty SEG evidence without removing standard TRIDENT datasets.
                        **extra_empty_assets,
                        # CHANGE for SEG Pipeline: add empty class evidence and row-aligned annotation provenance.
                        **seg_empty_assets,
                    },
                    attributes={
                        'features': {'name': self.name, 'savetodir': save_features, 'encoder': model_name},
                        'coords': coords_attrs,
                        # CHANGE for SEG Pipeline: identify the semantics and precision of empty CONCH evidence datasets.
                        **({
                            # CHANGE for SEG Pipeline: describe the renamed text-aligned feature dataset.
                            "features_projected_to_text_space": {
                                "encoder": model_name,
                                "projection": "CONCH contrastive projection; L2 normalized",
                                "normalized": True,
                                "embedding_space": "CONCH text-aligned contrastive space",
                            },
                            "attention_maps": {
                                "encoder": model_name,
                                "attention_source": "CONCH contrastive attentional pooler",
                                "spatially_normalized": True,
                                # CHANGE for SEG Pipeline: record full-precision attention storage in HDF5 metadata.
                                "storage_dtype": "float32",
                            },
                            "cls_attention_weights": {
                                "encoder": model_name,
                                "attention_source": "CONCH contrastive attentional pooler CLS token",
                            },
                        } if extra_empty_assets else {}),
                        # CHANGE for SEG Pipeline: document empty class/provenance datasets with the same contract as non-empty files.
                        **seg_empty_attributes,
                    },
                    mode='w'
                )
            elif saveas == 'pt':
                torch.save(features, os.path.join(save_features, f'{self.name}.{saveas}'))
            else:
                raise ValueError(f'Invalid save_features_as: {saveas}. Only "h5" and "pt" are supported.')
            return os.path.join(save_features, f'{self.name}.{saveas}')

        inferred_workers = get_num_workers(batch_limit, max_workers=self.max_workers)
        dataloader_kwargs = dict(
            dataset=dataset,
            batch_size=batch_limit,
            num_workers=inferred_workers,
            pin_memory=False,
        )

        def _collect_features(ctx):
            dl_kwargs = dict(dataloader_kwargs)
            if ctx is not None:
                dl_kwargs['multiprocessing_context'] = ctx
            dataloader = DataLoader(**dl_kwargs)
            iterator = tqdm(dataloader) if verbose else dataloader
            # CHANGE for SEG Pipeline: collect named CONCH outputs while retaining tensor support for every other encoder.
            collected = {}
            for imgs, _ in iterator:
                imgs = imgs.to(device)
                # CHANGE for SEG Pipeline: retain inference-only execution for the ordinary embedding and attention pass.
                with torch.inference_mode():
                    with torch.autocast(
                        device_type=device.split(":")[0],
                        dtype=precision,
                        enabled=(precision != torch.float32),
                    ):
                        has_seg_outputs = hasattr(patch_encoder, "forward_with_attention")
                        if has_seg_outputs:
                            batch_outputs = patch_encoder.forward_with_attention(imgs)
                        else:
                            batch_outputs = {"features": patch_encoder(imgs)}
                for key, value in batch_outputs.items():
                    array = value.detach().cpu().numpy()
                    # CHANGE for SEG Pipeline: preserve attention maps at CONCH's computed float32 precision.
                    if key == "attention_maps":
                        array = array.astype(np.float32, copy=False)
                    # CHANGE for SEG Pipeline: use float32 for CONCH evidence but preserve other encoders' native dtype.
                    elif has_seg_outputs:
                        array = array.astype(np.float32, copy=False)
                    collected.setdefault(key, []).append(array)
            return collected

        if len(dataset):
            collected_batches = _run_with_dataloader_ctx_fallback(
                _collect_features,
                inferred_workers,
                'feature_spawn_fallback',
                "[WSI] Falling back to fork-based DataLoader workers for feature extraction due to pickling limits.",
                'feature extraction dataloader',
            )
            # CHANGE for SEG Pipeline: concatenate every named output in patch
            # order; these rows correspond only to missing_rows when reuse is active.
            newly_encoded_assets = {
                key: np.concatenate(value_batches, axis=0)
                for key, value_batches in collected_batches.items()
            }
        else:
            newly_encoded_assets = {}

        # CHANGE for SEG Pipeline: restore the complete new-coordinate order by
        # combining exact prior matches with the newly encoded subset.
        feature_assets = _seg_merge_reused_feature_assets(
            reuse_source_path,
            reuse_source_rows,
            missing_rows,
            newly_encoded_assets,
        )
        if reuse_source_path is not None and reuse_source_path.is_file():
            reused_count = int(np.count_nonzero(reuse_source_rows >= 0))
            print(
                f"[WSI] {self.name}: reused {reused_count}/{len(coords)} "
                f"CONCH rows from {reuse_source_path}; encoded {len(missing_rows)} new rows."
            )
        features = feature_assets["features"]

        # CHANGE for SEG Pipeline: derive class similarities from the saved text-space features and add annotation provenance.
        seg_assets, seg_attributes = _segmentation_h5_assets(
            self,
            patch_encoder,
            feature_assets,
            coords,
            coords_attrs,
            coords_path,
            self.name,
            reuse_source_path=reuse_source_path,
            reuse_source_rows=reuse_source_rows,
        )

        # Save the features to disk
        os.makedirs(save_features, exist_ok=True)
        if saveas == 'h5':
            model_name = patch_encoder.enc_name if hasattr(patch_encoder, 'enc_name') else None
            # CHANGE for SEG Pipeline: document each additional CONCH dataset directly in its HDF5 attributes.
            feature_attributes = {
                "features": {
                    "name": self.name,
                    "savetodir": save_features,
                    "encoder": model_name,
                    # CHANGE for SEG Pipeline: record coordinate-level reuse
                    # provenance directly on the primary feature dataset.
                    "reuse_source_path": (
                        str(reuse_source_path)
                        if reuse_source_path is not None
                        and reuse_source_path.is_file()
                        else ""
                    ),
                    "reused_row_count": int(
                        np.count_nonzero(reuse_source_rows >= 0)
                    ),
                    "newly_encoded_row_count": int(len(missing_rows)),
                },
                "coords": coords_attrs,
            }
            if "attention_maps" in feature_assets:
                feature_attributes.update({
                    # CHANGE for SEG Pipeline: describe the renamed text-aligned feature dataset.
                    "features_projected_to_text_space": {
                        "encoder": model_name,
                        "projection": "CONCH contrastive projection; L2 normalized",
                        "normalized": True,
                        "embedding_space": "CONCH text-aligned contrastive space",
                    },
                    "attention_maps": {
                        "encoder": model_name,
                        "attention_source": "CONCH contrastive attentional pooler",
                        "spatially_normalized": True,
                        # CHANGE for SEG Pipeline: record full-precision attention storage in HDF5 metadata.
                        "storage_dtype": "float32",
                    },
                    "cls_attention_weights": {
                        "encoder": model_name,
                        "attention_source": "CONCH contrastive attentional pooler CLS token",
                    },
                })
            # CHANGE for SEG Pipeline: attach explicit class/row semantics to every requested additional HDF5 dataset.
            feature_attributes.update(seg_attributes)
            save_h5(os.path.join(save_features, f'{self.name}.{saveas}'),
                    assets = {
                        # CHANGE for SEG Pipeline: save normal/projected embeddings and attention beside TRIDENT features.
                        **feature_assets,
                        'coords': coords,
                        # CHANGE for SEG Pipeline: save class evidence, target ratios, and optional patch/mask paths.
                        **seg_assets,
                    },
                    attributes=feature_attributes,
                    mode='w')
        elif saveas == 'pt':
            torch.save(features, os.path.join(save_features, f'{self.name}.{saveas}'))
        else:
            raise ValueError(f'Invalid save_features_as: {saveas}. Only "h5" and "pt" are supported.')

        return os.path.join(save_features, f'{self.name}.{saveas}')

    @torch.inference_mode()
    def extract_slide_features(
        self,
        patch_features_path: str,
        slide_encoder: torch.nn.Module,
        save_features: str,
        device: str = 'cuda',
    ) -> str:
        """
        Extract slide-level features by encoding patch-level features using a pretrained slide encoder.

        This function processes patch-level features extracted from a whole-slide image (WSI) and
        generates a single feature vector representing the entire slide. The extracted features are
        saved to a specified directory in HDF5 format.

        Parameters:
            patch_features_path (str):
                Path to the HDF5 file containing patch-level features and coordinates.
            slide_encoder (torch.nn.Module):
                Pretrained slide encoder model for generating slide-level features.
            save_features (str):
                Directory where the extracted slide features will be saved.
            device (str, optional):
                Device to run computations on (e.g., 'cuda', 'cpu'). Defaults to 'cuda'.

        Returns:
            str: The absolute path to the slide-level features.

        Workflow:
            1. Load the pretrained slide encoder model and set it to evaluation mode.
            2. Load patch-level features and corresponding coordinates from the provided HDF5 file.
            3. Convert patch-level features into a tensor and move it to the specified device.
            4. Generate slide-level features using the slide encoder, with automatic mixed precision if supported.
            5. Save the slide-level features and associated metadata (e.g., coordinates) in an HDF5 file.
            6. Return the path to the saved slide features.

        Raises:
            FileNotFoundError:
                If the `patch_features_path` does not exist.
            RuntimeError:
                If there is an issue with the slide encoder or tensor operations.

        Example
        -------
        >>> slide_features = extract_slide_features(
        ...     patch_features_path='path/to/patch_features.h5',
        ...     slide_encoder=pretrained_model,
        ...     save_features='output/slide_features',
        ...     device='cuda'
        ... )
        >>> print(slide_features.shape)  # Outputs the shape of the slide-level feature vector.
        """
        import h5py

        # Set the slide encoder model to device and eval
        slide_encoder.to(device)
        slide_encoder.eval()
        
        # Load patch-level features from h5 file
        with h5py.File(patch_features_path, 'r') as f:
            coords = f['coords'][:]
            patch_features = f['features'][:]
            coords_attrs = dict(f['coords'].attrs)

        if patch_features.size == 0 or (patch_features.ndim > 0 and patch_features.shape[0] == 0):
            warnings.warn(
                f"No patch features available for slide '{self.name}'. Saving empty slide features."
            )
            os.makedirs(save_features, exist_ok=True)
            save_path = os.path.join(save_features, f'{self.name}.h5')
            save_h5(
                save_path,
                assets={
                    'features': np.empty((0,), dtype=np.float32),
                    'coords': np.asarray(coords),
                },
                attributes={
                    'features': {'name': self.name, 'savetodir': save_features},
                    'coords': coords_attrs,
                },
                mode='w'
            )
            return save_path

        # Convert slide_features to tensor
        patch_features = torch.from_numpy(patch_features).float().to(device)
        patch_features = patch_features.unsqueeze(0)  # Add batch dimension

        coords = torch.from_numpy(coords).to(device)
        if torch.is_floating_point(coords):
            coords = torch.round(coords).to(torch.int64)
        else:
            coords = coords.to(torch.int64)
        coords = coords.unsqueeze(0)  # Add batch dimension

        try:
            if "patch_size_level0" in coords_attrs:
                coords_attrs["patch_size_level0"] = int(coords_attrs["patch_size_level0"])
        except Exception:
            pass

        # Prepare input batch dictionary
        batch = {
            'features': patch_features,
            'coords': coords,
            'attributes': coords_attrs
        }

        # Generate slide-level features
        precision = getattr(slide_encoder, "precision", torch.float32)
        with torch.autocast(
            device_type=device.split(":")[0],
            enabled=(precision != torch.float32),
        ):
            features = slide_encoder(batch, device)
        features = features.float().cpu().numpy().squeeze()

        # Save slide-level features if save path is provided
        os.makedirs(save_features, exist_ok=True)
        save_path = os.path.join(save_features, f'{self.name}.h5')

        save_h5(os.path.join(save_features, f'{self.name}.h5'),
                    assets = {
                        'features' : features,
                        'coords': coords.cpu().numpy().squeeze().astype(np.int64, copy=False),
                    },
                    attributes = {
                        'features': {'name': self.name, 'savetodir': save_features},
                        'coords': coords_attrs
                    },
                    mode='w')

        return save_path

    def release(self) -> None:
        """
        Release internal data (CPU/GPU/memory) and clear heavy references in the WSI instance.
        Call this method after you're done processing to avoid memory/GPU leaks.
        """
        # Clear backend image object
        if hasattr(self, "close"):
            self.close()

        if hasattr(self, "img"):
            try:
                if hasattr(self.img, "close"):
                    self.img.close()
            except Exception:
                pass
            self.img = None

        # The path is lightweight and needed for subsequent tasks
        if hasattr(self, "gdf_contours"):
            self.gdf_contours = None

        self._initialized = False

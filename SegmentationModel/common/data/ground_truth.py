"""Ground-truth helpers that preserve unknown/unannotated pixels."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from ..config import TissueClass
from ..errors import DataValidationError
from .records import PatchRecord, resolve_record_path


IGNORE_INDEX = -2
BACKGROUND_INDEX = -1


def dominant_target_index(record: PatchRecord, tissue_classes: Sequence[TissueClass]) -> int | None:
    """Return the configured dominant class index when supervision supports it."""
    name_to_index = {item.name: index for index, item in enumerate(tissue_classes)}
    available = {
        name: ratio for name, ratio in record.target_ratios.items() if name in name_to_index
    }
    if record.annotation_mode == "exhaustive_multiclass" and available:
        return name_to_index[max(available, key=available.get)]
    if record.coarse_target_name in name_to_index:
        return name_to_index[record.coarse_target_name]
    if available:
        return name_to_index[max(available, key=available.get)]
    return None


def binary_target_observations(
    record: PatchRecord,
    tissue_classes: Sequence[TissueClass],
    positive_ratio_threshold: float = 0.0,
) -> list[tuple[int, float]]:
    """Return configured one-vs-rest targets for a binary patch.

    Each mapped ratio contributes ``1`` when it is strictly above the configured
    threshold and ``0`` otherwise. A negative observation means "not this
    target"; it deliberately does not invent a specific alternative tissue.
    """
    if record.annotation_mode != "binary":
        return []
    name_to_index = {item.name: index for index, item in enumerate(tissue_classes)}
    return [
        (name_to_index[name], float(float(ratio) > positive_ratio_threshold))
        for name, ratio in record.target_ratios.items()
        if name in name_to_index
    ]


def mixed_patch_target(record: PatchRecord, dominant_threshold: float = 0.95) -> float | None:
    """Label an exhaustively annotated patch mixed when no class dominates it."""
    if record.annotation_mode != "exhaustive_multiclass" or not record.target_ratios:
        return None
    dominant = max(record.target_ratios.values())
    return float(dominant < dominant_threshold)


def compose_binary_masks(
    record: PatchRecord,
    dataset_root: str | Path,
    tissue_classes: Sequence[TissueClass],
    patch_size: int | None = None,
) -> np.ndarray:
    """Compose labels at the masks' native resolution unless explicitly sized."""
    root = Path(dataset_root)
    name_to_index = {item.name: index for index, item in enumerate(tissue_classes)}
    expected_shape = (patch_size, patch_size) if patch_size is not None else None
    label = (
        np.full(expected_shape, IGNORE_INDEX, dtype=np.int16)
        if expected_shape is not None
        else None
    )
    occupancy = (
        np.zeros(expected_shape, dtype=np.uint8)
        if expected_shape is not None
        else None
    )
    loaded_any = False
    for target_name, relative_paths in record.mask_paths.items():
        if target_name not in name_to_index:
            continue
        target_mask = None
        for relative_path in relative_paths:
            path = resolve_record_path(record, relative_path, root)
            if not path.exists():
                raise DataValidationError(f"Mask does not exist: {path}")
            mask = np.asarray(Image.open(path).convert("L")) > 0
            if expected_shape is None:
                expected_shape = mask.shape
                label = np.full(expected_shape, IGNORE_INDEX, dtype=np.int16)
                occupancy = np.zeros(expected_shape, dtype=np.uint8)
            if mask.shape != expected_shape:
                raise DataValidationError(
                    f"Mask {path} has shape {mask.shape}, expected {expected_shape}"
                )
            if target_mask is None:
                target_mask = np.zeros(expected_shape, dtype=bool)
            target_mask |= mask
        assert target_mask is not None and label is not None and occupancy is not None
        label[target_mask] = name_to_index[target_name]
        occupancy[target_mask] += 1
        loaded_any = True
    if not loaded_any:
        raise DataValidationError(f"No mapped binary masks are available for row {record.parquet_row_index}")
    assert label is not None and occupancy is not None
    label[occupancy > 1] = IGNORE_INDEX
    if record.annotation_mode in {"exhaustive_multiclass", "binary"}:
        label[occupancy == 0] = BACKGROUND_INDEX
    return label


def candidate_binary_ground_truth(
    record: PatchRecord,
    dataset_root: str | Path,
    candidate_names: Sequence[str],
    patch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return native-resolution [K,H,W] targets without inventing negatives."""
    root = Path(dataset_root)
    expected_shape = (patch_size, patch_size) if patch_size is not None else None
    loaded_masks: dict[str, np.ndarray] = {}
    target_mask_values = record.metadata.get("target_mask_values", {})
    for target_name, paths in record.mask_paths.items():
        combined = None
        for mask_path in paths:
            path = resolve_record_path(record, mask_path, root)
            raw = np.asarray(Image.open(path).convert("L"))
            mask_value = target_mask_values.get(target_name)
            current = raw == int(mask_value) if mask_value is not None else raw > 0
            if expected_shape is None:
                expected_shape = current.shape
            if current.shape != expected_shape:
                raise DataValidationError(
                    f"Mask {path} has shape {current.shape}, expected {expected_shape}"
                )
            if combined is None:
                combined = np.zeros(expected_shape, dtype=bool)
            combined |= current
        if combined is not None:
            loaded_masks[target_name] = combined
    if expected_shape is None:
        raise DataValidationError(
            f"No masks are available to determine native resolution for row "
            f"{record.parquet_row_index}"
        )
    targets = np.zeros((len(candidate_names), *expected_shape), dtype=np.float32)
    valid = np.zeros_like(targets)
    for index, target_name in enumerate(candidate_names):
        mask = loaded_masks.get(target_name)
        if mask is not None:
            targets[index] = mask.astype(np.float32)
            if record.annotation_mode in {"binary", "exhaustive_multiclass"}:
                valid[index] = 1.0
            else:
                valid[index, mask] = 1.0
        elif record.annotation_mode == "exhaustive_multiclass" and record.mask_paths:
            # Exhaustive annotation makes absence of a configured mapped class a valid negative.
            valid[index] = 1.0
    return targets, valid

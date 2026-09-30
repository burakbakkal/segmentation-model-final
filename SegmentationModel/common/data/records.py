"""Canonical in-memory patch records used by every model stage."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..config import CONCH_ATTENTION_SIDE, SPATIAL_SUMMARY_COUNT


@dataclass
class PatchRecord:
    """Normalized metadata for one 224x224 patch.

    Paths are retained relative to the prepared dataset whenever possible so
    archives remain portable between the local machine and RunPod.
    """

    dataset: str
    split: str
    parent_path: str
    parent_name: str
    parent_stem: str
    patch_x: int
    patch_y: int
    image_path: str | None
    grid_x: int | None = None
    grid_y: int | None = None
    level_x: int | None = None
    level_y: int | None = None
    mask_paths: dict[str, list[str]] = field(default_factory=dict)
    parquet_row_index: int = -1
    h5_row_index: int = -1
    parent_width: int | None = None
    parent_height: int | None = None
    annotation_mode: str = "partial"
    coarse_target_name: str | None = None
    target_ratios: dict[str, float] = field(default_factory=dict)
    valid_label_ratio: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def x_grid(self) -> int:
        """Return the explicit patch column, falling back to native stride 224."""
        return self.grid_x if self.grid_x is not None else self.patch_x // 224

    @property
    def y_grid(self) -> int:
        """Return the explicit patch row, falling back to native stride 224."""
        return self.grid_y if self.grid_y is not None else self.patch_y // 224

    @property
    def spatial_x(self) -> int:
        """Return the patch X coordinate in its read-level reconstruction plane."""
        return self.level_x if self.level_x is not None else self.x_grid * 224

    @property
    def spatial_y(self) -> int:
        """Return the patch Y coordinate in its read-level reconstruction plane."""
        return self.level_y if self.level_y is not None else self.y_grid * 224


@dataclass
class ParentPatchBatch:
    """All records and stored CONCH evidence belonging to one parent WSI."""

    parent_stem: str
    records: list[PatchRecord]
    image_embeddings: np.ndarray
    image_embeddings_projected: np.ndarray
    raw_cosine_similarities: np.ndarray | None = None
    raw_cosine_class_names: tuple[str, ...] = ()
    # CHANGE for SEG Pipeline: preserve independent stored auxiliary and target evidence.
    raw_auxiliary_histoselect_classes_cosine_similarities: np.ndarray | None = None
    raw_auxiliary_histoselect_classes_cosine_class_names: tuple[str, ...] = ()
    raw_target_classes_cosine_similarities: np.ndarray | None = None
    raw_target_classes_cosine_class_names: tuple[str, ...] = ()
    raw_target_classes_softmax_probabilities: np.ndarray | None = None
    attention_maps: np.ndarray | None = None
    cls_attention_weights: np.ndarray | None = None
    attention_available: np.ndarray | None = None
    # CHANGE for SEG Pipeline: expose sparse tumor-attribution summaries in normalized patch order.
    tumor_attribution_summaries: np.ndarray | None = None
    tiling_seconds: float | None = None
    tissue_detection_seconds: float | None = None
    encoding_seconds: float | None = None
    source_h5_path: str | None = None
    conch_evidence_available: bool = True

    def validate(self) -> None:
        """Validate row alignment and the fixed feature/map dimensions."""
        count = len(self.records)
        expected_embedding_shape = (
            (count, 512) if self.conch_evidence_available else (count, 0)
        )
        for name, value in (
            ("image_embeddings", self.image_embeddings),
            ("image_embeddings_projected", self.image_embeddings_projected),
        ):
            if value.shape != expected_embedding_shape:
                raise ValueError(
                    f"{name} must have shape {expected_embedding_shape}, got {value.shape}"
                )
        if not self.conch_evidence_available and any(
            value is not None
            for value in (
                self.raw_cosine_similarities,
                self.raw_auxiliary_histoselect_classes_cosine_similarities,
                self.raw_target_classes_cosine_similarities,
                self.raw_target_classes_softmax_probabilities,
                self.attention_maps,
                self.cls_attention_weights,
            )
        ):
            raise ValueError(
                "CONCH-derived arrays must be absent when conch_evidence_available is false"
            )
        if self.raw_cosine_similarities is not None and self.raw_cosine_similarities.shape[0] != count:
            raise ValueError("raw cosine rows do not match patch records")
        if (
            self.raw_cosine_similarities is not None
            and self.raw_cosine_class_names
            and self.raw_cosine_similarities.shape[1]
            != len(self.raw_cosine_class_names)
        ):
            raise ValueError("raw cosine columns do not match stored class names")
        for set_name, values, names in (
            (
                "HistoSelect",
                self.raw_auxiliary_histoselect_classes_cosine_similarities,
                self.raw_auxiliary_histoselect_classes_cosine_class_names,
            ),
            (
                "target",
                self.raw_target_classes_cosine_similarities,
                self.raw_target_classes_cosine_class_names,
            ),
        ):
            if values is not None and values.shape[0] != count:
                raise ValueError(f"raw {set_name} cosine rows do not match patch records")
            if values is not None and names and values.shape[1] != len(names):
                raise ValueError(f"raw {set_name} cosine columns do not match class names")
        if self.raw_target_classes_softmax_probabilities is not None:
            probability_class_names = (
                self.target_classes_names
                if self.target_classes_names
                else self.raw_target_classes_cosine_class_names
            )
            if self.raw_target_classes_softmax_probabilities.shape != (
                count,
                len(probability_class_names),
            ):
                raise ValueError(
                    "raw target softmax probabilities must be [patches,target classes]"
                )
        expected_attention_shape = (
            count,
            CONCH_ATTENTION_SIDE,
            CONCH_ATTENTION_SIDE,
        )
        if (
            self.attention_maps is not None
            and self.attention_maps.shape != expected_attention_shape
        ):
            raise ValueError(
                "attention_maps must have shape "
                f"[patches, {CONCH_ATTENTION_SIDE}, {CONCH_ATTENTION_SIDE}]"
            )
        if (
            self.cls_attention_weights is not None
            and self.cls_attention_weights.shape != (count,)
        ):
            raise ValueError(
                f"cls_attention_weights must have shape ({count},), "
                f"got {self.cls_attention_weights.shape}"
            )
        # CHANGE for SEG Pipeline: validate row-aligned tumor-attribution summaries.
        if (
            self.tumor_attribution_summaries is not None
            and self.tumor_attribution_summaries.shape
            != (count, SPATIAL_SUMMARY_COUNT)
        ):
            raise ValueError(
                "tumor_attribution_summaries must have shape "
                f"({count}, {SPATIAL_SUMMARY_COUNT}), got "
                f"{self.tumor_attribution_summaries.shape}"
            )

    def coordinates(self) -> np.ndarray:
        """Return original level-0 ``(x, y)`` coordinates for provenance/HDF5."""
        return np.asarray([(record.patch_x, record.patch_y) for record in self.records], dtype=np.int64)

    def grid_coordinates(self) -> np.ndarray:
        """Return exact integer patch-grid coordinates used for adjacency."""
        return np.asarray(
            [(record.x_grid, record.y_grid) for record in self.records], dtype=np.int64
        )

    def spatial_coordinates(self) -> np.ndarray:
        """Return read-level patch starts used for layout and mask reconstruction."""
        return np.asarray(
            [(record.spatial_x, record.spatial_y) for record in self.records],
            dtype=np.int64,
        )

    def neighbor_group_ids(self) -> list[str]:
        """Return identities that prevent adjacency across unrelated images."""
        values = []
        for index, record in enumerate(self.records):
            if record.metadata.get("spatial_neighbors_available", True):
                values.append(f"{record.dataset}:{record.parent_stem}")
            else:
                values.append(
                    f"{record.dataset}:{record.parent_stem}:independent:{index}"
                )
        return values

    def image_paths(self, root: str | Path | None = None) -> list[Path | None]:
        """Resolve available patch-image paths against an optional dataset root."""
        values: list[Path | None] = []
        for record in self.records:
            if not record.image_path:
                values.append(None)
                continue
            values.append(resolve_record_path(record, record.image_path, root))
        return values


def resolve_record_path(
    record: PatchRecord,
    value: str | Path,
    dataset_root: str | Path | None = None,
) -> Path:
    """Resolve a packaged path using safe dataset-specific fallbacks.

    Processors disagree about whether paths are relative to the extraction
    root or to the directory containing the Parquet manifest. Try both
    locations and return the first existing path. Absolute paths are retained.
    """
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    candidates: list[Path] = []
    if dataset_root is not None:
        candidates.append(Path(dataset_root).expanduser() / path)
    source_parquet = record.metadata.get("source_parquet")
    if source_parquet:
        candidates.append(Path(str(source_parquet)).expanduser().parent / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if candidates:
        return candidates[0]
    return path

"""Canonical in-memory patch records used by every model stage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config import CONCH_ATTENTION_SIDE


@dataclass
class PatchRecord:
    """Normalized spatial and source metadata for one retained WSI patch.

    Current inference constructs records directly from raw WSIs through
    modified TRIDENT and rereads routed image regions from the source slide.
    """

    dataset: str
    parent_path: str
    parent_name: str
    parent_stem: str
    patch_x: int
    patch_y: int
    grid_x: int | None = None
    grid_y: int | None = None
    level_x: int | None = None
    level_y: int | None = None
    parent_width: int | None = None
    parent_height: int | None = None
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
    raw_target_classes_cosine_similarities: np.ndarray | None = None
    raw_target_classes_cosine_class_names: tuple[str, ...] = ()
    raw_target_classes_softmax_probabilities: np.ndarray | None = None
    attention_maps: np.ndarray | None = None
    cls_attention_weights: np.ndarray | None = None
    attention_available: np.ndarray | None = None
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
                self.raw_target_classes_cosine_similarities,
                self.raw_target_classes_softmax_probabilities,
                self.attention_maps,
                self.cls_attention_weights,
            )
        ):
            raise ValueError(
                "CONCH-derived arrays must be absent when conch_evidence_available is false"
            )
        target_cosines = self.raw_target_classes_cosine_similarities
        target_names = self.raw_target_classes_cosine_class_names
        if target_cosines is not None and target_cosines.shape[0] != count:
            raise ValueError("raw target cosine rows do not match patch records")
        if (
            target_cosines is not None
            and target_names
            and target_cosines.shape[1] != len(target_names)
        ):
            raise ValueError("raw target cosine columns do not match class names")
        if self.raw_target_classes_softmax_probabilities is not None:
            if self.raw_target_classes_softmax_probabilities.shape != (
                count,
                len(self.raw_target_classes_cosine_class_names),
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

"""Serialize a complete parent inference result."""

from __future__ import annotations

from pathlib import Path
import json
import os
import time

import numpy as np

from ..common.config import TissueClass, target_names, tissue_output_values
from ..common.data.records import ParentPatchBatch
from ..common.models.attention import SPATIAL_SUMMARY_NAMES
from ..common.models.vistapath import (
    VISTAPATH_FINE_OUTPUT_SIZE_20X,
    VISTAPATH_SOURCE_CROP_SIZE_20X,
)
from .pipeline import ParentInferenceResult
from .reconstruction import (
    reconstruct_label_map,
    save_fine_segmented_patch_image,
    save_overview_visualizations,
    write_full_ram_label_png,
    write_tiled_label_tiff,
)
from .writers import write_parent_h5


FINE_SEGMENTATION_STATUS_TO_CODE = {
    "coarse_only": 0,
    "coarse": 1,
    "coarse_no_eligible_candidate": 2,
    "coarse_fallback": 3,
    "fine": 4,
    "fine_failure_background": 5,
}

H5_SCHEMA_EXPLANATION = """# Per-WSI segmentation HDF5 schema

Each `<wsi>.h5` file in this directory contains the complete row-aligned
segmentation evidence and result for one WSI.

In `fine_segmentation_only` mode CONCH is not loaded or executed. Consequently,
CONCH embeddings/scores/attention, coarse-segmentation and manual-
routing datasets documented below are intentionally absent. Coordinates,
target names, all-patch fine selection, VISTA-Path probabilities/masks and
status datasets remain present.

## Shape notation

- `N`: number of tissue patches retained by TRIDENT for this WSI.
- `C`: number of user-configured target classes.
- `F`: number of patches successfully fine segmented.
- `Kmax`: largest number of classes fine segmented for any one of the `F` patches.
- `Hp, Wp`: stored probability-map size; selective inference retains the full
  centered 1024 x 1024 VISTA-Path context.
- `Hm, Wm`: stored multiclass-mask size, normally 1024 x 1024 in hybrid mode.

## Coordinates and CONCH evidence

| Dataset | Shape | Meaning |
|---|---:|---|
| `coords` | `[N, 2]` | Patch `(x, y)` origins in level-0 source-WSI pixels. |
| `level_coords` | `[N, 2]` | Patch origins in the standardized 20x reconstruction plane. |
| `grid_coords` | `[N, 2]` | Zero-based `(grid_x, grid_y)` positions used for eight-neighbor lookup. |
| `features` | `[N, 512]` | Original CONCH visual embeddings before contrastive projection. |
| `features_projected_to_text_space` | `[N, 512]` | Normalized CONCH embeddings in the text-aligned contrastive space. |
| `target_classes_names` | `[C]` | Target classes in the column order used by every `[N, C]` target array. |
| `target_classes_cosine_similarities` | `[N, C]` | Raw frozen-CONCH patch-to-class cosine similarities. |
| `target_classes_softmax_probabilities` | `[N, C]` | Raw target-class softmax probabilities. |
| `attention_maps` | `[N, 14, 14]` | Spatially normalized CONCH attention maps. |
| `cls_attention_weights` | `[N]` | Attention mass assigned to CONCH's non-spatial CLS token before spatial renormalization. |
| `attention_summaries_values` | `[N, 6]` | Six scalar summaries of each attention map. |
| `attention_summaries_names` | `[6]` | Column names for `attention_summaries_values`: normalized entropy, center x/y, sigma x/y and spatial spread. |


## Coarse segmentation and routing

| Dataset | Shape | Meaning |
|---|---:|---|
| `coarse_segmentation_label` | `[N]` | Configured integer top-1 label of each individual retained patch, before spatial overlap averaging. |
| `highest_raw_softmax_probability` | `[N]` | Highest raw target-class probability for each patch. |
| `attention_entropy` | `[N]` | Normalized entropy of each CONCH attention map. |
| `number_of_disagreeing_neighbors` | `[N]` | Available eight-neighbors whose raw top-1 class differs from the center patch. |
| `softmax_entropy` | `[N]` | Normalized entropy across raw target-class probabilities. |
| `flag_low_softmax_probability` | `[N]` | Whether the enabled low-confidence general rule matched. |
| `flag_narrow_attention` | `[N]` | Whether the enabled focused-attention general rule matched. |
| `flag_neighbor_disagreement` | `[N]` | Whether the enabled neighbor-disagreement general rule matched. |
| `flag_high_softmax_entropy` | `[N]` | Whether the enabled high-class-entropy general rule matched. |
| `strength_low_softmax_probability` | `[N]` | Low-confidence strength, `1 - highest_raw_softmax_probability`, when that rule is enabled. |
| `strength_attention_narrowness` | `[N]` | Focused-attention strength, `1 - attention_entropy`, when that rule is enabled; unavailable maps have strength zero. |
| `strength_neighbor_disagreement` | `[N]` | Fulfillment strength for the neighbor-disagreement rule. |
| `strength_high_softmax_entropy` | `[N]` | Normalized softmax entropy itself when the high-class-entropy rule is enabled. |
| `routing_rank` | `[N]` | General-rule priority: 0 is not a general candidate; 1 is highest priority. |
| `indices_of_patches_routed_by_general_rules` | variable | Patch-row indices retained after general-rule limits. |
| `indices_of_patches_routed_by_special_rules` | variable | Patch-row indices retained after special-rule limits. |
| `indices_of_all_routed_patches` | variable | Sorted union of general-rule and special-rule routed indices. |
| `target_classes_of_special_rules_that_routed_this_patch` | `[N]` | JSON-encoded target-class list forced by special rules for each patch. |

## Fine segmentation

| Dataset | Shape | Meaning |
|---|---:|---|
| `indices_of_fine_segmented_patches` | `[F]` | Patch-row index corresponding to each row of the compact fine arrays. |
| `number_of_fine_segmented_classes_per_patch` | `[F]` | Number of class masks produced for each fine-segmented patch. |
| `fine_segmentation_adaptive_thresholds_per_class` | `[F, Kmax]` | Full-source-context Otsu thresholds; padding or fixed-threshold mode uses NaN. |
| `names_of_fine_segmented_classes_per_patch` | `[N]` | JSON-encoded ordered class-name list attempted for every patch. |
| `fine_segmentation_masks_as_pixel_probabilities_per_class` (legacy wrapper only) | `[F, Kmax, Hp, Wp]` | Optional per-class probabilities needed by the legacy wrapper's 40x probability-resampling path. Official-equivalent inference discards float32 maps after making each categorical mask and does not save this dataset. |
| `final_fine_segmentation_masks_as_multi_class_labels` | `[F, Hm, Wm]` | Final mutually exclusive integer output-mask labels after official VISTA-Path probability resizing and area-overwrite merging, including the configured mode-specific empty-pixel fallback. |
| `fine_segmentation_status` | `[N]` | Compact status code: 0 coarse-only, 1 coarse, 2 no eligible candidate, 3 fine failure/coarse fallback, 4 fine success, 5 fine-only failure/background fallback. |

## HDF5 attributes

File-level attributes record WSI provenance, target-class names/colors and
output-mask label mapping, routing mode/thresholds/limits, special rules,
fine-segmentation backend/checkpoint/threshold, fine-mask resolutions,
visualization downsample, requested TIFF outputs, and the status-code mapping.
JSON-valued attributes and datasets are explicitly named with their encoding
where applicable. The prompt set defines the output-mask value reserved for
background outside tissue retained by the segmenter. The
`fine_segmentation_empty_area_policy` attribute records whether a threshold-
empty fine pixel uses the routed patch's CONCH coarse label, the fine-only
class with the largest predicted area, a fixed configured output-mask label,
or the highest VISTA-Path candidate probability at that pixel.
"""


def _write_h5_schema_explanation(directory: Path) -> None:
    """Keep one human-readable schema description beside per-WSI HDF5 files."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "README.md"
    if not path.exists() or path.read_text(encoding="utf-8") != H5_SCHEMA_EXPLANATION:
        temporary = path.with_name(f"{path.name}.partial.{os.getpid()}")
        temporary.write_text(H5_SCHEMA_EXPLANATION, encoding="utf-8")
        temporary.replace(path)


def _extended_conch_evidence_arrays(
    batch: ParentPatchBatch,
    result: ParentInferenceResult,
    tissue_classes: list[TissueClass],
) -> dict[str, object]:
    """Return CONCH evidence that belongs in the final segmentation HDF5."""
    if batch.attention_maps is None:
        raise ValueError("Final inference HDF5 requires CONCH attention maps")
    if batch.cls_attention_weights is None:
        raise ValueError("Final inference HDF5 requires CONCH CLS attention weights")
    arrays: dict[str, object] = {
        "features": np.asarray(batch.image_embeddings, dtype=np.float32),
        "features_projected_to_text_space": np.asarray(
            batch.image_embeddings_projected,
            dtype=np.float32,
        ),
        "grid_coords": batch.grid_coordinates(),
        "target_classes_names": list(target_names(tissue_classes)),
        "target_classes_cosine_similarities": np.asarray(
            result.raw_target_cosines,
            dtype=np.float32,
        ),
        "target_classes_softmax_probabilities": np.asarray(
            result.raw_target_probabilities,
            dtype=np.float32,
        ),
        "attention_maps": np.asarray(batch.attention_maps, dtype=np.float32),
        "cls_attention_weights": np.asarray(
            batch.cls_attention_weights,
            dtype=np.float32,
        ),
        "attention_summaries_values": np.asarray(
            result.attention_summaries,
            dtype=np.float32,
        ),
        "attention_summaries_names": list(SPATIAL_SUMMARY_NAMES),
    }
    return arrays


def _fine_segmentation_status_codes(statuses: list[str]) -> np.ndarray:
    """Encode validated fine-segmentation outcomes as compact uint8 values."""
    unknown = sorted(set(statuses) - set(FINE_SEGMENTATION_STATUS_TO_CODE))
    if unknown:
        raise ValueError(f"Unknown fine-segmentation status values: {unknown}")
    return np.asarray(
        [FINE_SEGMENTATION_STATUS_TO_CODE[status] for status in statuses],
        dtype=np.uint8,
    )


def _manual_routing_measurement_arrays(
    result: ParentInferenceResult,
) -> dict[str, np.ndarray]:
    """Return the raw scalar measurements checked by manual routing rules."""
    raw_probabilities = np.asarray(result.raw_target_probabilities)
    if raw_probabilities.ndim != 2 or raw_probabilities.shape[1] == 0:
        raise ValueError(
            "raw_target_probabilities must have shape [patches, target_classes]"
        )
    attention_summaries = np.asarray(result.attention_summaries)
    if (
        attention_summaries.ndim != 2
        or attention_summaries.shape[0] != raw_probabilities.shape[0]
        or attention_summaries.shape[1] == 0
    ):
        raise ValueError(
            "attention_summaries must contain normalized entropy in column zero "
            "for every patch"
        )
    return {
        "highest_raw_softmax_probability": np.max(
            raw_probabilities, axis=1
        ).astype(np.float32, copy=False),
        "attention_entropy": attention_summaries[:, 0].astype(
            np.float32, copy=False
        ),
    }


def _manual_routing_flag_arrays(
    result: ParentInferenceResult,
) -> dict[str, np.ndarray]:
    """Return consistently named Boolean flags written to final inference HDF5."""
    return {
        "flag_low_softmax_probability": result.manual_uncertain,
        "flag_narrow_attention": result.manual_narrow_attention,
        "flag_neighbor_disagreement": (
            result.manual_neighbor_disagreement
        ),
        "flag_high_softmax_entropy": (
            result.high_softmax_probabilities_entropy
        ),
    }


def _manual_routing_strength_arrays(
    result: ParentInferenceResult,
) -> dict[str, np.ndarray]:
    """Return consistently named general-routing strength arrays."""
    return {
        "strength_low_softmax_probability": (
            result.strength_low_softmax_probability
        ),
        "strength_attention_narrowness": result.strength_attention_narrowness,
        "strength_neighbor_disagreement": (
            result.strength_neighbor_disagreement
        ),
        "strength_high_softmax_entropy": result.strength_high_softmax_entropy,
    }


def _combined_routing_arrays(
    result: ParentInferenceResult,
) -> dict[str, object]:
    """Return primary/special routing selections using the public HDF5 schema."""
    return {
        "indices_of_all_routed_patches": result.routed_indices,
        "indices_of_patches_routed_by_general_rules": (
            result.indices_of_patches_routed_by_general_rules
        ),
        "indices_of_patches_routed_by_special_rules": np.flatnonzero(
            result.special_rule_candidate
        ).astype(
            np.int64,
            copy=False,
        ),
        "target_classes_of_special_rules_that_routed_this_patch": [
            json.dumps(value) for value in result.special_rule_candidate_names
        ],
    }


def _coarse_segmentation_arrays(
    coarse_output_values: np.ndarray,
) -> dict[str, object]:
    """Return one uint8 coarse output-mask label per retained patch."""
    labels = np.asarray(coarse_output_values, dtype=np.uint8)
    if labels.ndim != 1:
        raise ValueError(
            "One coarse output-mask label is required for every retained patch"
        )
    return {"coarse_segmentation_label": labels}

def save_parent_inference(
    output_root: str | Path,
    batch: ParentPatchBatch,
    result: ParentInferenceResult,
    tissue_classes: list[TissueClass],
    background_output_value: int = 0,
    fine_segmentation_empty_area_label: int | None = None,
    fine_segmentation_empty_area_use_highest_probability: bool = False,
    fine_segmentation_empty_area_use_coarse_label: bool = False,
    fine_segmentation_empty_area_use_largest_predicted_area: bool = False,
    visualization_max_dimension: int = 1000,
    tif_mask_outputs: tuple[str, ...] = ("20x",),
    mask_output_format: str = "bigtiff",
    trident_thumbnail_path: str | Path | None = None,
    trident_contour_path: str | Path | None = None,
    trident_patch_visualization_path: str | Path | None = None,
) -> tuple[int, dict[str, float]]:
    """Write inference outputs; return patch count and per-mask generation times."""
    output_root = Path(output_root)
    if mask_output_format not in {"bigtiff", "png"}:
        raise ValueError("mask_output_format must be 'bigtiff' or 'png'")
    background_output_value = int(background_output_value)
    if not 0 <= background_output_value <= 255:
        raise ValueError("background_output_value must be between 0 and 255")
    fine_segmentation_empty_area_label = int(
        background_output_value
        if fine_segmentation_empty_area_label is None
        else fine_segmentation_empty_area_label
    )
    if not 0 <= fine_segmentation_empty_area_label <= 255:
        raise ValueError(
            "fine_segmentation_empty_area_label must be between 0 and 255"
        )
    h5_directory = output_root / "h5_files_per_wsi"
    _write_h5_schema_explanation(h5_directory)
    h5_path = h5_directory / f"{batch.parent_stem}.h5"
    # Fine tensors are sparse by patch. Store them compactly with explicit
    # patch indices rather than allocating full-context maps for all patches.
    coarse_internal_indices = np.asarray(
        result.coarse_indices, dtype=np.int16
    )
    output_values = np.asarray(tissue_output_values(tissue_classes), dtype=np.uint8)
    valid_output_values = {background_output_value, *map(int, output_values)}
    if fine_segmentation_empty_area_label not in valid_output_values:
        raise ValueError(
            "fine_segmentation_empty_area_label must equal the background label "
            "or one of the configured target-class output values; valid labels "
            f"are {sorted(valid_output_values)}"
        )
    if (
        sum(
            (
                bool(fine_segmentation_empty_area_use_coarse_label),
                bool(fine_segmentation_empty_area_use_highest_probability),
                bool(fine_segmentation_empty_area_use_largest_predicted_area),
            )
        )
        > 1
    ):
        raise ValueError(
            "Only one fine empty-area fallback policy can be enabled"
        )
    fine_only = result.routing_mode == "fine_segmentation_only"
    if fine_only and fine_segmentation_empty_area_use_coarse_label:
        raise ValueError(
            "Fine-segmentation-only mode cannot retain a coarse label because "
            "CONCH is not run"
        )
    configured_fine_context_size = getattr(result, "fine_context_size_20x", None)
    fine_context_size_20x = (
        int(configured_fine_context_size)
        if configured_fine_context_size is not None
        else int(batch.records[0].metadata.get("original_tile_width", 512))
        if fine_only and batch.records
        else VISTAPATH_FINE_OUTPUT_SIZE_20X
    )
    if fine_only:
        coarse_output_values = np.full(
            len(batch.records), background_output_value, dtype=np.uint8
        )
        raw_conch_output_values = coarse_output_values.copy()
        coarse_spatial_scores = None
    else:
        if np.any(coarse_internal_indices < 0) or np.any(
            coarse_internal_indices >= len(tissue_classes)
        ):
            raise ValueError(
                "Every tissue-segmenter-retained patch must have one target-class index"
            )
        coarse_output_values = output_values[coarse_internal_indices]
        raw_conch_output_values = output_values[
            np.argmax(np.asarray(result.raw_target_cosines), axis=1)
        ]
        # Raw CONCH class cosines drive coarse segmentation and routing.
        coarse_spatial_scores = np.asarray(
            result.raw_target_cosines,
            dtype=np.float32,
        )
    fine_indices = np.asarray(sorted(result.fine_masks), dtype=np.int64)
    maximum_candidates = max(
        (
            len(result.candidate_indices[int(patch_index)])
            for patch_index in fine_indices
        ),
        default=0,
    )
    probabilities_saved = bool(result.candidate_probabilities)
    if fine_indices.size and not getattr(result, "fine_masks_are_final", False) and not probabilities_saved:
        raise ValueError("Non-final fine masks require candidate probability maps")
    if probabilities_saved and any(
        int(patch_index) not in result.candidate_probabilities
        for patch_index in fine_indices
    ):
        raise ValueError("Candidate probability maps are missing for fine-segmented patches")
    candidate_height, candidate_width = next(
        (
            tuple(result.candidate_probabilities[int(patch_index)].shape[-2:])
            for patch_index in fine_indices
            if probabilities_saved
        ),
        (0, 0),
    )
    final_height, final_width = next(
        (
            tuple(result.fine_masks[int(patch_index)].shape[-2:])
            for patch_index in fine_indices
        ),
        (224, 224),
    )
    candidate_probabilities = (
        np.zeros(
            (len(fine_indices), maximum_candidates, candidate_height, candidate_width),
            dtype=np.float16,
        )
        if probabilities_saved
        else None
    )
    final_masks = np.full(
        (len(fine_indices), final_height, final_width),
        fine_segmentation_empty_area_label,
        dtype=np.int16,
    )
    fine_output_masks: dict[int, np.ndarray] = {}
    fine_candidate_output_values: dict[int, np.ndarray] = {}
    candidate_counts = np.zeros(len(fine_indices), dtype=np.int32)
    candidate_thresholds = np.full((len(fine_indices), maximum_candidates), np.nan, dtype=np.float32)
    threshold_by_patch = getattr(result, "fine_probability_thresholds", {})
    for row, patch_index in enumerate(fine_indices):
        count = len(result.candidate_indices[patch_index])
        candidate_counts[row] = count
        if patch_index in threshold_by_patch:
            candidate_thresholds[row, :count] = threshold_by_patch[patch_index]
        if candidate_probabilities is not None:
            candidate_probabilities[row, :count] = (
                result.candidate_probabilities[patch_index]
            )
        internal_mask = np.asarray(result.fine_masks[patch_index], dtype=np.int16)
        valid = internal_mask >= 0
        fine_empty_storage_value = (
            int(raw_conch_output_values[patch_index])
            if fine_segmentation_empty_area_use_coarse_label
            else fine_segmentation_empty_area_label
        )
        # Hybrid mode resolves empty pixels to this routed patch's raw CONCH
        # top-1 output value. Fine-only largest-area fallback is already
        # resolved in the VISTA-Path multiclass merge.
        output_mask = np.full(
            internal_mask.shape,
            fine_empty_storage_value,
            dtype=np.int16,
        )
        output_mask[valid] = output_values[internal_mask[valid]]
        final_masks[row] = output_mask
        fine_output_masks[int(patch_index)] = output_mask
        candidate_output_values = output_values[
            np.asarray(result.candidate_indices[patch_index], dtype=np.int64)
        ]
        fine_candidate_output_values[int(patch_index)] = candidate_output_values

    for patch_index, patch_image in result.fine_patch_images.items():
        record = batch.records[patch_index]
        native_patch_width = int(
            record.metadata.get("original_tile_width", 224)
        )
        context_margin_20x = (
            fine_context_size_20x - native_patch_width
        ) // 2
        source_magnification = float(
            record.metadata.get("trident_level0_magnification", 40)
        )
        target_magnification = float(
            record.metadata.get("trident_target_magnification", 20)
        )
        context_margin_level0 = int(
            round(
                context_margin_20x
                * source_magnification
                / target_magnification
            )
        )
        context_level0_x = int(record.patch_x) - context_margin_level0
        context_level0_y = int(record.patch_y) - context_margin_level0
        context_20x_x = int(record.spatial_x) - context_margin_20x
        context_20x_y = int(record.spatial_y) - context_margin_20x
        display_mask = fine_output_masks[patch_index]
        display_candidate_names = list(result.candidate_names[patch_index])
        if fine_segmentation_empty_area_use_coarse_label:
            coarse_value = int(raw_conch_output_values[patch_index])
            display_mask = np.where(
                display_mask >= 0,
                display_mask,
                coarse_value,
            ).astype(np.int16)
            coarse_class_name = next(
                tissue.name
                for value, tissue in zip(output_values, tissue_classes)
                if int(value) == coarse_value
            )
            if coarse_class_name not in display_candidate_names:
                display_candidate_names.append(coarse_class_name)
        save_fine_segmented_patch_image(
            patch_image,
            display_mask,
            tissue_classes,
            display_candidate_names,
            output_root
            / "fine_segmented_patches_images"
            / batch.parent_stem
            / (
                f"{patch_index:06d}_level0_x{context_level0_x}"
                f"_y{context_level0_y}_fine_segmentation.png"
            ),
            wsi_file_name=record.parent_name,
            level0_coordinate=(context_level0_x, context_level0_y),
            level_coordinate=(context_20x_x, context_20x_y),
            background_output_value=background_output_value,
        )

    arrays: dict[str, object] = {
        "coords": batch.coordinates(),
        "level_coords": batch.spatial_coordinates(),
        "grid_coords": batch.grid_coordinates(),
        "target_classes_names": list(target_names(tissue_classes)),
        **_combined_routing_arrays(result),
        "indices_of_fine_segmented_patches": fine_indices,
        "number_of_fine_segmented_classes_per_patch": candidate_counts,
        "fine_segmentation_adaptive_thresholds_per_class": candidate_thresholds,
        "final_fine_segmentation_masks_as_multi_class_labels": final_masks,
        "names_of_fine_segmented_classes_per_patch": [
            json.dumps(value) for value in result.candidate_names
        ],
        "fine_segmentation_status": _fine_segmentation_status_codes(
            result.fine_segmentation_status
        ),
    }
    if candidate_probabilities is not None:
        arrays["fine_segmentation_masks_as_pixel_probabilities_per_class"] = (
            candidate_probabilities
        )
    if not fine_only:
        arrays.update(
            {
                **_extended_conch_evidence_arrays(batch, result, tissue_classes),
                **_manual_routing_measurement_arrays(result),
                **_manual_routing_flag_arrays(result),
                "number_of_disagreeing_neighbors": (
                    result.number_of_disagreeing_neighbors
                ),
                "softmax_entropy": (
                    result.softmax_probabilities_normalized_entropy
                ),
                **_manual_routing_strength_arrays(result),
                **_coarse_segmentation_arrays(coarse_output_values),
                "routing_rank": result.routing_ranks,
            }
        )
    write_parent_h5(
        h5_path,
        arrays,
        {
            "parent_stem": batch.parent_stem,
            "parent_file_name": batch.records[0].parent_name if batch.records else "",
            "parent_file_path": (
                batch.records[0].metadata.get(
                    "original_parent_path", batch.records[0].parent_path
                )
                if batch.records
                else ""
            ),
            "wsi_relative_path": (
                batch.records[0].metadata.get("wsi_relative_path", "")
                if batch.records
                else ""
            ),
            "stable_wsi_identifier": batch.parent_stem,
            "raw_conch_feature_h5": batch.source_h5_path or "",
            "conch_evidence_available": bool(batch.conch_evidence_available),
            "target_class_names_json": json.dumps(target_names(tissue_classes)),
            "target_class_colors_json": json.dumps(
                [item.color for item in tissue_classes]
            ),
            "background_class_name": "background",
            "background_output_value": background_output_value,
            "fine_segmentation_empty_area_label": (
                fine_segmentation_empty_area_label
            ),
            "fine_segmentation_empty_area_use_highest_probability": bool(
                fine_segmentation_empty_area_use_highest_probability
            ),
            "fine_segmentation_empty_area_use_coarse_label": bool(
                fine_segmentation_empty_area_use_coarse_label
            ),
            "fine_segmentation_empty_area_use_largest_predicted_area": bool(
                fine_segmentation_empty_area_use_largest_predicted_area
            ),
            "output_mask_value_to_class_json": json.dumps(
                {
                    str(background_output_value): "background",
                    **{
                        str(value): tissue.name
                        for value, tissue in zip(output_values, tissue_classes)
                    },
                }
            ),
            "routing_mode": result.routing_mode,
            "max_probability_upper_threshold_json": json.dumps(
                result.max_probability_upper_threshold
            ),
            "max_probability_maximum_number_json": json.dumps(
                result.max_probability_maximum_number
            ),
            "attention_entropy_upper_threshold_json": json.dumps(
                result.attention_entropy_upper_threshold
            ),
            "attention_entropy_maximum_number_json": json.dumps(
                result.attention_entropy_maximum_number
            ),
            "disagreeing_neighbors_lower_threshold_json": json.dumps(
                result.disagreeing_neighbors_lower_threshold
            ),
            "disagreeing_neighbors_maximum_number_json": json.dumps(
                result.disagreeing_neighbors_maximum_number
            ),
            "softmax_probabilities_entropy_lower_threshold_json": json.dumps(
                result.softmax_probabilities_entropy_lower_threshold
            ),
            "softmax_probabilities_entropy_maximum_number_json": json.dumps(
                result.softmax_probabilities_entropy_maximum_number
            ),
            "maximum_percentage_for_fine_segmentation_json": json.dumps(
                result.maximum_percentage_for_fine_segmentation
            ),
            "maximum_number_for_fine_segmentation_json": json.dumps(
                result.maximum_number_for_fine_segmentation
            ),
            "general_routing_rule_combination": (
                result.general_routing_rule_combination
            ),
            "manual_routing_maximum_count": int(
                result.manual_routing_maximum_count
            ),
            "special_rules_for_fine_segmentation_json": json.dumps(
                [
                    {
                        "target_class": rule.target_class,
                        "minimum_target_cosine_similarity": (
                            rule.minimum_target_cosine_similarity
                        ),
                        "maximum_target_cosine_similarity": (
                            rule.maximum_target_cosine_similarity
                        ),
                        "minimum_target_softmax_probability": (
                            rule.minimum_target_softmax_probability
                        ),
                        "maximum_target_softmax_probability": (
                            rule.maximum_target_softmax_probability
                        ),
                        "minimum_attention_normalized_entropy": (
                            rule.minimum_attention_normalized_entropy
                        ),
                        "maximum_attention_normalized_entropy": (
                            rule.maximum_attention_normalized_entropy
                        ),
                        "minimum_disagreeing_neighbors": (
                            rule.minimum_disagreeing_neighbors
                        ),
                        "maximum_disagreeing_neighbors": (
                            rule.maximum_disagreeing_neighbors
                        ),
                        "minimum_softmax_probabilities_normalized_entropy": (
                            rule.minimum_softmax_probabilities_normalized_entropy
                        ),
                        "maximum_softmax_probabilities_normalized_entropy": (
                            rule.maximum_softmax_probabilities_normalized_entropy
                        ),
                        "maximum_number": rule.maximum_number,
                    }
                    for rule in result.special_rules_for_fine_segmentation
                ]
            ),
            "special_rule_selected_counts_json": json.dumps(
                result.special_rule_selected_counts
            ),
            "special_rule_boundary_policy": "inclusive minimum and maximum",
            "special_rule_cap_policy": (
                "maximum_number=null means unlimited; otherwise retain the first "
                "matching patches in ascending parent HDF5 row order"
            ),
            "manual_routing_rule": (
                "each enabled rule first keeps threshold matches up to its "
                "optional strongest-first maximum number; route the union; "
                "when an overall cap applies, rank by descending fulfilled-rule "
                "count, then descending sum of fulfilled-rule strengths, then "
                "ascending stored patch row for exact ties; "
                "maximum raw target probability <= its upper threshold; "
                "normalized attention entropy <= its upper threshold; "
                "disagreeing-neighbor count >= its lower threshold; or "
                "normalized target-softmax entropy >= its lower threshold"
            ),
            "coarse_tissue_rule": (
                (
                    "not applicable: fine-segmentation-only mode does not run "
                    "CONCH or produce coarse labels; below-threshold fine pixels "
                    + (
                        "use the class having the highest VISTA-Path probability "
                        "at that pixel, while failed crops "
                        if fine_segmentation_empty_area_use_highest_probability
                        else (
                            "use the class whose thresholded VISTA-Path mask has "
                            "the largest predicted area, while failed crops "
                            if fine_segmentation_empty_area_use_largest_predicted_area
                            else (
                                "use the configured fine-segmentation empty-area label "
                                f"{fine_segmentation_empty_area_label}, while failed crops "
                            )
                        )
                    )
                    + f"use background label {background_output_value}"
                )
                if fine_only
                else (
                    "each retained tile stores its own top-1 class; spatial coarse "
                    "masks uniformly average per-class raw CONCH cosine similarities, "
                    "then take pixel-wise argmax; "
                    f"output value {background_output_value} is reserved for "
                    "spatial background outside retained tissue"
                )
            ),
            "coarse_spatial_overlap_policy": (
                "not applicable in fine-segmentation-only mode"
                if fine_only
                else (
                    "uniform per-class tile cosine averaging at each covered pixel, "
                    "followed by pixel-wise argmax; lowest class index wins exact ties"
                )
            ),
            "coarse_spatial_score_source": (
                "none" if fine_only else "target_classes_cosine_similarities"
            ),
            "fine_mask_output_scale": int(result.fine_mask_output_scale),
            "fine_context_size_20x": fine_context_size_20x,
            "fine_segmentation_backend": result.fine_segmentation_backend,
            "fine_masks_are_final": bool(
                getattr(result, "fine_masks_are_final", False)
            ),
            "vistapath_checkpoint": result.vistapath_checkpoint,
            "vistapath_probability_threshold": (
                float(result.vistapath_probability_threshold)
                if result.vistapath_probability_threshold is not None
                else "adaptive_otsu_full_source_context"
            ),
            "fine_segmentation_masks_as_pixel_probabilities_per_class_resolution": (
                f"{candidate_height}x{candidate_width}"
                if probabilities_saved
                else "not_saved"
            ),
            "fine_probabilities_saved": probabilities_saved,
            "final_fine_segmentation_masks_as_multi_class_labels_resolution": (
                f"{final_height}x{final_width}"
            ),
            "fine_segmentation_empty_area_policy": (
                (
                    "pixels where no VISTA-Path candidate reaches the foreground "
                    "threshold use the output label of the candidate with the "
                    "highest foreground probability at that pixel"
                )
                if fine_segmentation_empty_area_use_highest_probability
                else (
                    "pixels where no VISTA-Path candidate reaches the foreground "
                    "threshold use that routed patch's raw CONCH top-1 output label"
                    if fine_segmentation_empty_area_use_coarse_label
                    else (
                        "pixels where no VISTA-Path candidate reaches the foreground "
                        "threshold use the candidate whose thresholded mask has the "
                        "largest predicted area in that crop"
                        if fine_segmentation_empty_area_use_largest_predicted_area
                        else (
                            "pixels where no VISTA-Path candidate reaches the foreground "
                            f"threshold use output-mask label "
                            f"{fine_segmentation_empty_area_label}"
                        )
                    )
                )
            ),
            "fine_segmentation_status_code_to_name_json": json.dumps(
                {
                    str(code): name
                    for name, code in FINE_SEGMENTATION_STATUS_TO_CODE.items()
                }
            ),
            "visualization_max_dimension": int(visualization_max_dimension),
            "tif_mask_outputs_json": json.dumps(list(tif_mask_outputs)),
            "wsi_mask_output_format": mask_output_format,
            "mask_output_magnifications_json": json.dumps(list(tif_mask_outputs)),
        },
    )

    width = next((record.parent_width for record in batch.records if record.parent_width), None)
    height = next((record.parent_height for record in batch.records if record.parent_height), None)
    if visualization_max_dimension < 1:
        raise ValueError("visualization_max_dimension must be positive")
    patch_extents = np.asarray(
        [
            (
                record.metadata.get("original_tile_width", 224),
                record.metadata.get("original_tile_height", 224),
            )
            for record in batch.records
        ],
        dtype=np.int64,
    )
    inferred_visualization_width = width or int(
        np.max(batch.spatial_coordinates()[:, 0] + patch_extents[:, 0])
    )
    inferred_visualization_height = height or int(
        np.max(batch.spatial_coordinates()[:, 1] + patch_extents[:, 1])
    )
    visualization_downsample = max(
        1.0,
        max(inferred_visualization_width, inferred_visualization_height)
        / float(visualization_max_dimension),
    )
    label_map = reconstruct_label_map(
        batch.spatial_coordinates(),
        coarse_output_values,
        fine_output_masks,
        patch_extents=patch_extents,
        parent_width=width,
        parent_height=height,
        background_index=background_output_value,
        coarse_class_scores=coarse_spatial_scores,
        coarse_class_output_values=(None if fine_only else output_values),
        downsample=visualization_downsample,
        fine_context_size=fine_context_size_20x,
        fine_segmentation_empty_area_use_coarse_label=(
            fine_segmentation_empty_area_use_coarse_label
        ),
    )
    parent_width_20x = width or inferred_visualization_width
    parent_height_20x = height or inferred_visualization_height
    save_overview_visualizations(
        label_map,
        tissue_classes,
        output_root
        / "visualizations_only_colors"
        / f"{batch.parent_stem}_visualization_only_colors.png",
        output_root
        / "visualizations_overlay"
        / f"{batch.parent_stem}_visualization_overlay.png",
        trident_thumbnail_path=trident_thumbnail_path,
        trident_contour_path=trident_contour_path,
        trident_patch_visualization_path=trident_patch_visualization_path,
        merged_path=(
            output_root
            / "visualizations_all_merged"
            / f"{batch.parent_stem}_visualization_all_merged.png"
        ),
        wsi_file_name=(
            batch.records[0].parent_name if batch.records else batch.parent_stem
        ),
        original_wsi_size=(
            (
                int(batch.records[0].metadata["wsi_level0_width"]),
                int(batch.records[0].metadata["wsi_level0_height"]),
            )
            if batch.records
            and batch.records[0].metadata.get("wsi_level0_width") is not None
            and batch.records[0].metadata.get("wsi_level0_height") is not None
            else None
        ),
        retained_patch_count=len(batch.records),
        source_mpp=(
            float(batch.records[0].metadata["level0_mpp_x"])
            if batch.records
            and batch.records[0].metadata.get("level0_mpp_x") is not None
            else None
        ),
        source_magnification=(
            float(batch.records[0].metadata["trident_level0_magnification"])
            if batch.records
            and batch.records[0].metadata.get("trident_level0_magnification")
            is not None
            else None
        ),
        patch_size=(
            int(batch.records[0].metadata.get("output_tile_width", 224))
            if batch.records
            else 224
        ),
        overlap=(
            int(batch.records[0].metadata.get("patch_overlap_pixels", 0))
            if batch.records
            else 0
        ),
        target_mpp=(
            float(batch.records[0].metadata.get("actual_effective_mpp_x", 0.5))
            if batch.records
            else 0.5
        ),
        target_magnification=(
            float(
                batch.records[0].metadata.get(
                    "trident_target_magnification", 20.0
                )
            )
            if batch.records
            else 20.0
        ),
        source_wsi_path=(
            batch.records[0].parent_path if batch.records else None
        ),
        overlay_opacity=0.5,
        background_output_value=background_output_value,
    )
    mask_generation_seconds_by_magnification: dict[str, float] = {}
    for magnification in tif_mask_outputs:
        source_magnification = (
            float(
                batch.records[0].metadata.get(
                    "trident_level0_magnification", 40
                )
            )
            if batch.records
            else 40.0
        )
        target_magnification = (
            float(
                batch.records[0].metadata.get(
                    "trident_target_magnification", 20
                )
            )
            if batch.records
            else 20.0
        )
        native_scale = source_magnification / target_magnification
        exact_40x = magnification == "40x" and bool(batch.records)
        mask_started = time.perf_counter()
        value_to_class = {
            background_output_value: "background",
            **{
                int(value): tissue.name
                for value, tissue in zip(output_values, tissue_classes)
            },
        }
        exact_coordinates_40x = batch.coordinates() if exact_40x else None
        exact_patch_extents_40x = (
            np.rint(patch_extents * native_scale).astype(np.int64)
            if exact_40x
            else None
        )
        exact_parent_width_40x = (
            int(batch.records[0].metadata["wsi_level0_width"])
            if exact_40x
            else None
        )
        exact_parent_height_40x = (
            int(batch.records[0].metadata["wsi_level0_height"])
            if exact_40x
            else None
        )
        if mask_output_format == "png":
            if not bool(getattr(result, "fine_masks_are_final", False)) and fine_output_masks:
                raise ValueError(
                    "The full-RAM PNG backend requires final categorical "
                    "VISTA-Path masks; use the current batched-official backend"
                )
            write_full_ram_label_png(
                output_root
                / f"png_masks_{magnification}"
                / f"{batch.parent_stem}.png",
                batch.spatial_coordinates(),
                coarse_output_values,
                fine_output_masks,
                patch_extents_20x=patch_extents,
                parent_width_20x=parent_width_20x,
                parent_height_20x=parent_height_20x,
                magnification=magnification,
                fine_context_size_20x=fine_context_size_20x,
                coordinates_40x=exact_coordinates_40x,
                patch_extents_40x=exact_patch_extents_40x,
                parent_width_40x=exact_parent_width_40x,
                parent_height_40x=exact_parent_height_40x,
                background_output_value=background_output_value,
                overlap_20x=(
                    int(batch.records[0].metadata.get("patch_overlap_pixels", 0))
                    if batch.records
                    else 0
                ),
                value_to_class=value_to_class,
            )
        else:
            write_tiled_label_tiff(
                output_root
                / f"tif_masks_{magnification}"
                / f"{batch.parent_stem}.tif",
                batch.spatial_coordinates(),
                coarse_output_values,
                fine_output_masks,
                patch_extents_20x=patch_extents,
                parent_width_20x=parent_width_20x,
                parent_height_20x=parent_height_20x,
                magnification=magnification,
                value_to_class=value_to_class,
                fine_probability_maps=(
                    None
                    if getattr(result, "fine_masks_are_final", False)
                    else result.candidate_probabilities
                ),
                fine_masks_are_final=bool(
                    getattr(result, "fine_masks_are_final", False)
                ),
                fine_candidate_output_values=fine_candidate_output_values,
                fine_probability_threshold=result.vistapath_probability_threshold,
                fine_probability_thresholds_per_patch=threshold_by_patch,
                fine_segmentation_empty_area_label=(
                    fine_segmentation_empty_area_label
                ),
                fine_segmentation_empty_area_use_highest_probability=(
                    fine_segmentation_empty_area_use_highest_probability
                ),
                fine_segmentation_empty_area_use_coarse_label=(
                    fine_segmentation_empty_area_use_coarse_label
                ),
                fine_segmentation_empty_area_use_largest_predicted_area=(
                    fine_segmentation_empty_area_use_largest_predicted_area
                ),
                fine_segmentation_empty_area_coarse_output_values=(
                    raw_conch_output_values
                    if fine_segmentation_empty_area_use_coarse_label
                    else None
                ),
                fine_context_size_20x=fine_context_size_20x,
                coordinates_40x=exact_coordinates_40x,
                patch_extents_40x=exact_patch_extents_40x,
                parent_width_40x=exact_parent_width_40x,
                parent_height_40x=exact_parent_height_40x,
                output_mpp=(
                    float(batch.records[0].metadata["level0_mpp_x"])
                    if exact_40x
                    else None
                ),
                background_output_value=background_output_value,
                coarse_class_scores=coarse_spatial_scores,
                coarse_class_output_values=(None if fine_only else output_values),
            )
        mask_generation_seconds_by_magnification[magnification] = (
            time.perf_counter() - mask_started
        )

    return len(batch.records), mask_generation_seconds_by_magnification

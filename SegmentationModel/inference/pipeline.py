"""End-to-end parent inference for selective coarse-to-fine segmentation."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence
import gc
import time

import numpy as np
from PIL import Image
import torch
from torch import nn

from ..common.config import ROUTING_MODES, TissueClass, target_names
from ..common.data.records import ParentPatchBatch, PatchRecord, resolve_record_path
from ..common.models.attention import summarize_attention_batch
from ..common.errors import record_error
from ..common.models.spatial import adjacent_neighbor_indices
from ..common.models.similarity import (
    FrozenConchService,
    target_probabilities_from_cosines,
)
from ..common.models.vistapath import (
    VISTAPATH_FINE_OUTPUT_SIZE_20X,
    VISTAPATH_SOURCE_CROP_SIZE_20X,
    VistaPathFineSegmenter,
    merge_vistapath_probability_maps,
    resize_vistapath_probability_maps,
    vistapath_otsu_thresholds,
)
from ..common.models.vistapath_official_script import VistaPathOfficialScriptRunner
from .routing import (
    RoutingResult,
    SpecialFineSegmentationRule,
    normalized_softmax_probabilities_entropy,
    select_candidate_classes,
    select_manual_rule_patches,
    select_special_fine_segmentation_patches,
)


VISTAPATH_SOURCE_CONTEXT_SIZE = VISTAPATH_SOURCE_CROP_SIZE_20X


@dataclass
class ParentInferenceResult:
    """All coarse, routing, fine-mask, and attention outputs for one WSI."""

    raw_target_cosines: np.ndarray
    raw_target_probabilities: np.ndarray
    manual_uncertain: np.ndarray
    manual_narrow_attention: np.ndarray
    manual_neighbor_disagreement: np.ndarray
    number_of_disagreeing_neighbors: np.ndarray
    high_softmax_probabilities_entropy: np.ndarray
    softmax_probabilities_normalized_entropy: np.ndarray
    strength_low_softmax_probability: np.ndarray
    strength_attention_narrowness: np.ndarray
    strength_neighbor_disagreement: np.ndarray
    strength_high_softmax_entropy: np.ndarray
    manual_metric_candidate: np.ndarray
    coarse_indices: np.ndarray
    routing_ranks: np.ndarray
    routed_indices: np.ndarray
    indices_of_patches_routed_by_general_rules: np.ndarray
    special_rule_candidate: np.ndarray
    special_rule_candidate_names: list[list[str]]
    special_rules_for_fine_segmentation: tuple[SpecialFineSegmentationRule, ...]
    special_rule_selected_counts: tuple[int, ...]
    candidate_names: list[list[str]]
    candidate_indices: list[np.ndarray]
    fine_masks: dict[int, np.ndarray]
    candidate_probabilities: dict[int, np.ndarray]
    fine_patch_images: dict[int, Image.Image]
    fine_segmentation_status: list[str]
    fine_mask_output_scale: int
    fine_segmentation_backend: str
    vistapath_checkpoint: str
    vistapath_probability_threshold: float | None
    routing_mode: str
    general_routing_rule_combination: str
    max_probability_upper_threshold: float | None
    max_probability_maximum_number: int | None
    attention_entropy_upper_threshold: float | None
    attention_entropy_maximum_number: int | None
    disagreeing_neighbors_lower_threshold: int | None
    disagreeing_neighbors_maximum_number: int | None
    softmax_probabilities_entropy_lower_threshold: float | None
    softmax_probabilities_entropy_maximum_number: int | None
    maximum_percentage_for_fine_segmentation: float | None
    maximum_number_for_fine_segmentation: int | None
    manual_routing_maximum_count: int
    flattened_attention: np.ndarray
    attention_summaries: np.ndarray
    attention_available: np.ndarray
    coarse_segmentation_seconds: float
    fine_segmentation_seconds: float
    model_processing_seconds: float
    fine_probability_thresholds: dict[int, np.ndarray] = field(default_factory=dict)
    fine_masks_are_final: bool = False
    fine_context_size_20x: int | None = None


class SelectiveWSISegmenter(nn.Module):
    """Coordinate context-aware coarse labeling and selective fine decoding."""

    def __init__(
        self,
        conch: FrozenConchService | None,
        vistapath: VistaPathFineSegmenter | VistaPathOfficialScriptRunner | None = None,
    ):
        """Compose prebuilt CONCH and VISTA-Path modules."""
        super().__init__()
        self.conch = conch
        self.vistapath = vistapath

    def process_parent(
        self,
        batch: ParentPatchBatch,
        tissue_classes: Sequence[TissueClass],
        target_text_embeddings: torch.Tensor | None,
        dataset_root: str | Path,
        errors_file: str | Path,
        candidate_min_probability: float = 0.0,
        candidate_max_classes: int | None = None,
        routing_mode: str = "none",
        general_routing_rule_combination: str = "union",
        max_probability_upper_threshold: float | None = None,
        max_probability_maximum_number: int | None = None,
        attention_entropy_upper_threshold: float | None = None,
        attention_entropy_maximum_number: int | None = None,
        disagreeing_neighbors_lower_threshold: int | None = None,
        disagreeing_neighbors_maximum_number: int | None = None,
        softmax_probabilities_entropy_lower_threshold: float | None = None,
        softmax_probabilities_entropy_maximum_number: int | None = None,
        maximum_percentage_for_fine_segmentation: float | None = None,
        maximum_number_for_fine_segmentation: int | None = None,
        fine_mask_output_scale: int = 1,
        fine_batch_size: int = 8,
        fine_context_size_20x: int = VISTAPATH_SOURCE_CONTEXT_SIZE,
        vistapath_probability_threshold: float | None = None,
        fine_segmentation_empty_area_use_highest_probability: bool = False,
        fine_segmentation_empty_area_use_largest_predicted_area: bool = True,
        special_rules_for_fine_segmentation: Sequence[
            SpecialFineSegmentationRule
        ] = (),
        retain_fine_patch_images: bool = False,
        coarse_only: bool = False,
        fine_segmentation_only: bool = False,
        target_class_probability_lower_threshold: tuple[str, float] | None = None,
        fine_segmentation_target_classes: Sequence[str] | None = None,
    ) -> ParentInferenceResult:
        """Segment every patch belonging to one parent WSI.

        All patches first receive a raw-CONCH coarse target class. Rule-based
        routing applies deterministic rules, including a threshold
        on the maximum raw CONCH target softmax probability. Failed or
        ineligible fine patches retain their raw-CONCH top-1 coarse prediction.
        Fine-segmentation-only mode bypasses every router and ordinary candidate
        filter, and evaluates every configured class on every native square,
        zero-overlap TRIDENT patch at 20x.
        """
        fine_context_size_20x = int(fine_context_size_20x)
        if fine_context_size_20x not in {224, 512, 1024}:
            raise ValueError(
                "fine_context_size_20x must be 224, 512, or 1024"
            )
        batch.validate()
        # A worker processes one parent at a time; save full-context thresholds
        # alongside cropped maps for later output-mask reconstruction.
        self._fine_probability_thresholds: dict[int, np.ndarray] = {}
        configured_names = [item.name for item in tissue_classes]
        if fine_segmentation_target_classes is not None and (not fine_segmentation_target_classes or any(name not in configured_names for name in fine_segmentation_target_classes)):
            raise ValueError("Fine-segmentation target classes must be configured tissue classes")
        target_rule_index = None
        if target_class_probability_lower_threshold is not None:
            rule_name, rule_threshold = target_class_probability_lower_threshold
            if rule_name not in configured_names:
                raise ValueError(f"Unknown routing target class: {rule_name}")
            target_rule_index = configured_names.index(rule_name)
        if routing_mode not in ROUTING_MODES:
            raise ValueError(f"Unsupported routing_mode: {routing_mode!r}")
        if general_routing_rule_combination not in {"union", "intersection"}:
            raise ValueError(
                "general_routing_rule_combination must be 'union' or 'intersection'"
            )
        if fine_segmentation_only != (routing_mode == "fine_segmentation_only"):
            raise ValueError(
                "fine_segmentation_only and routing_mode='fine_segmentation_only' "
                "must be enabled together"
            )
        if coarse_only and fine_segmentation_only:
            raise ValueError(
                "coarse-only and fine-segmentation-only modes are mutually exclusive"
            )
        if (
            vistapath_probability_threshold is not None
            and not 0 <= vistapath_probability_threshold <= 1
        ):
            raise ValueError(
                "vistapath_probability_threshold must be between zero and one"
            )
        if fine_segmentation_only:
            return self._process_vistapath_only(
                batch,
                tissue_classes,
                dataset_root,
                errors_file,
                fine_batch_size=fine_batch_size,
                probability_threshold=vistapath_probability_threshold,
                fill_empty_with_highest_probability=(
                    fine_segmentation_empty_area_use_highest_probability
                ),
                fill_empty_with_largest_predicted_area=(
                    fine_segmentation_empty_area_use_largest_predicted_area
                ),
                retain_images=retain_fine_patch_images,
            )
        special_rules = tuple(special_rules_for_fine_segmentation)
        configured_target_names = [item.name for item in tissue_classes]
        for rule in special_rules:
            if rule.target_class not in configured_target_names:
                raise ValueError(
                    f"Unknown special-rule target class: {rule.target_class!r}"
                )
            if rule.maximum_number is not None and (
                isinstance(rule.maximum_number, bool)
                or not isinstance(rule.maximum_number, (int, np.integer))
                or rule.maximum_number < 0
            ):
                raise ValueError(
                    "Special-rule maximum number must be a non-negative integer"
                )
        if (
            max_probability_upper_threshold is not None
            and not 0 <= max_probability_upper_threshold <= 1
        ):
            raise ValueError(
                "max_probability_upper_threshold must be between zero and one"
            )
        if (
            attention_entropy_upper_threshold is not None
            and not 0 <= attention_entropy_upper_threshold <= 1
        ):
            raise ValueError(
                "attention_entropy_upper_threshold must be between zero and one"
            )
        if (
            disagreeing_neighbors_lower_threshold is not None
            and (
                isinstance(disagreeing_neighbors_lower_threshold, bool)
                or not isinstance(disagreeing_neighbors_lower_threshold, int)
                or not 0 <= disagreeing_neighbors_lower_threshold <= 8
            )
        ):
            raise ValueError(
                "disagreeing_neighbors_lower_threshold must be an integer between zero and eight"
            )
        if (
            softmax_probabilities_entropy_lower_threshold is not None
            and not 0 <= softmax_probabilities_entropy_lower_threshold <= 1
        ):
            raise ValueError(
                "softmax_probabilities_entropy_lower_threshold must be between zero and one"
            )
        for name, value in (
            ("max_probability_maximum_number", max_probability_maximum_number),
            ("attention_entropy_maximum_number", attention_entropy_maximum_number),
            (
                "disagreeing_neighbors_maximum_number",
                disagreeing_neighbors_maximum_number,
            ),
            (
                "softmax_probabilities_entropy_maximum_number",
                softmax_probabilities_entropy_maximum_number,
            ),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative integer")
        if (
            not isinstance(fine_mask_output_scale, int)
            or isinstance(fine_mask_output_scale, bool)
            or fine_mask_output_scale < 1
        ):
            raise ValueError("fine_mask_output_scale must be a positive integer")
        if (
            routing_mode == "rule_based_manual"
            and all(
                value is None
                for value in (
                    max_probability_upper_threshold,
                    attention_entropy_upper_threshold,
                    disagreeing_neighbors_lower_threshold,
                    softmax_probabilities_entropy_lower_threshold,
                    target_class_probability_lower_threshold,
                )
            )
        ):
            raise ValueError(
                "Manual routing requires at least one enabled selection metric"
            )
        device = next(self.conch.model.parameters()).device

        def synchronize() -> None:
            """Finish queued CUDA kernels before reading a wall-clock timer."""
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize(device)

        synchronize()
        model_started = time.perf_counter()
        coarse_started = model_started
        normal = torch.as_tensor(batch.image_embeddings, device=device, dtype=torch.float32)
        raw_projected = torch.as_tensor(
            batch.image_embeddings_projected, device=device, dtype=torch.float32
        )
        target_text = target_text_embeddings.to(device)

        active_target_names = tuple(target_names(tissue_classes))
        stored_target_cosines = batch.raw_target_classes_cosine_similarities
        stored_target_names = batch.raw_target_classes_cosine_class_names
        reuse_raw_target_evidence = (
            stored_target_cosines is not None
            and tuple(stored_target_names) == active_target_names
            and stored_target_cosines.shape
            == (len(batch.records), len(active_target_names))
        )
        raw_target = (
            torch.as_tensor(
                stored_target_cosines,
                device=device,
                dtype=torch.float32,
            )
            if reuse_raw_target_evidence
            else self.conch.cosine(raw_projected, target_text)
        )
        stored_target_probabilities = (
            batch.raw_target_classes_softmax_probabilities
        )
        raw_target_probabilities = (
            torch.as_tensor(
                stored_target_probabilities,
                device=device,
                dtype=torch.float32,
            )
            if (
                reuse_raw_target_evidence
                and stored_target_probabilities is not None
                and stored_target_probabilities.shape == raw_target.shape
            )
            else target_probabilities_from_cosines(
                raw_target,
                self.conch.logit_scale(),
            )
        )
        maximum_raw_probability = raw_target_probabilities.max(dim=-1).values
        raw_probability_entropy_np = normalized_softmax_probabilities_entropy(
            raw_target_probabilities.detach().cpu().numpy()
        )
        flat_np, summary_np, available_np = summarize_attention_batch(
            batch.attention_maps, batch.attention_available
        )
        manual_metrics = select_manual_rule_patches(
            maximum_raw_probability.detach().cpu().numpy(),
            summary_np[:, 0],
            raw_probability_entropy_np,
            available_np,
            raw_target_probabilities.argmax(dim=-1).detach().cpu().numpy(),
            (
                adjacent_neighbor_indices(
                    batch.grid_coordinates(),
                    patch_size=1,
                    group_ids=batch.neighbor_group_ids(),
                )
                if routing_mode == "rule_based_manual" or special_rules
                else [{} for _ in batch.records]
            ),
            max_probability_upper_threshold=(
                max_probability_upper_threshold
                if routing_mode == "rule_based_manual"
                else None
            ),
            max_probability_maximum_number=max_probability_maximum_number,
            attention_entropy_upper_threshold=(
                attention_entropy_upper_threshold
                if routing_mode == "rule_based_manual"
                else None
            ),
            attention_entropy_maximum_number=attention_entropy_maximum_number,
            disagreeing_neighbors_lower_threshold=(
                disagreeing_neighbors_lower_threshold
                if routing_mode == "rule_based_manual"
                else None
            ),
            disagreeing_neighbors_maximum_number=(
                disagreeing_neighbors_maximum_number
            ),
            softmax_probabilities_entropy_lower_threshold=(
                softmax_probabilities_entropy_lower_threshold
                if routing_mode == "rule_based_manual"
                else None
            ),
            softmax_probabilities_entropy_maximum_number=(
                softmax_probabilities_entropy_maximum_number
            ),
            maximum_percentage_for_fine_segmentation=(
                maximum_percentage_for_fine_segmentation
            ),
            maximum_number_for_fine_segmentation=(
                maximum_number_for_fine_segmentation
            ),
            general_routing_rule_combination=general_routing_rule_combination,
            target_class_probabilities=(raw_target_probabilities[:, target_rule_index].detach().cpu().numpy() if target_rule_index is not None else None),
            target_class_probability_lower_threshold=(rule_threshold if target_rule_index is not None and routing_mode == "rule_based_manual" else None),
        )
        # The selected TRIDENT segmenter decides which spatial regions are
        # tissue. Every retained patch therefore receives one configured target
        # class. The prompt-set/output writer reserves the configured background
        # value for space outside retained tissue. Internal class indices remain
        # zero-based here and are mapped to output values only during writing.
        # Raw frozen-CONCH probabilities determine the coarse class. Routing
        # and candidate selection use the same evidence below.
        coarse = raw_target_probabilities.argmax(dim=-1)

        if coarse_only:
            # Benchmark/inference mode requested by the user: stop before
            # routing or fine segmentation. Attention
            # was already obtained during the one-pass CONCH encoding stage;
            # retaining it here does not invoke patch selection.
            synchronize()
            coarse_seconds = time.perf_counter() - coarse_started
            count = len(batch.records)
            return ParentInferenceResult(
                raw_target_cosines=raw_target.detach().cpu().numpy(),
                raw_target_probabilities=(
                    raw_target_probabilities.detach().cpu().numpy()
                ),
                manual_uncertain=manual_metrics.uncertainty_patch,
                manual_narrow_attention=manual_metrics.narrow_attention_patch,
                manual_neighbor_disagreement=(
                    manual_metrics.neighbor_disagreement_patch
                ),
                number_of_disagreeing_neighbors=(
                    manual_metrics.number_of_disagreeing_neighbors
                ),
                high_softmax_probabilities_entropy=(
                    manual_metrics.high_softmax_probabilities_entropy_patch
                ),
                softmax_probabilities_normalized_entropy=(
                    manual_metrics.softmax_probabilities_normalized_entropy
                ),
                strength_low_softmax_probability=(
                    manual_metrics.strength_low_softmax_probability
                ),
                strength_attention_narrowness=(
                    manual_metrics.strength_attention_narrowness
                ),
                strength_neighbor_disagreement=(
                    manual_metrics.strength_neighbor_disagreement
                ),
                strength_high_softmax_entropy=(
                    manual_metrics.strength_high_softmax_entropy
                ),
                manual_metric_candidate=manual_metrics.routing.eligible,
                coarse_indices=coarse.detach().cpu().numpy(),
                routing_ranks=np.zeros(count, dtype=np.int64),
                routed_indices=np.empty(0, dtype=np.int64),
                indices_of_patches_routed_by_general_rules=np.empty(
                    0, dtype=np.int64
                ),
                special_rule_candidate=np.zeros(count, dtype=bool),
                special_rule_candidate_names=[[] for _ in range(count)],
                special_rules_for_fine_segmentation=special_rules,
                special_rule_selected_counts=tuple(0 for _ in special_rules),
                candidate_names=[[] for _ in range(count)],
                candidate_indices=[np.empty(0, dtype=np.int64) for _ in range(count)],
                fine_masks={},
                candidate_probabilities={},
                fine_patch_images={},
                fine_segmentation_status=["coarse_only" for _ in range(count)],
                fine_mask_output_scale=fine_mask_output_scale,
                fine_segmentation_backend="none",
                vistapath_checkpoint="",
                vistapath_probability_threshold=vistapath_probability_threshold,
                routing_mode=routing_mode,
                general_routing_rule_combination=general_routing_rule_combination,
                max_probability_upper_threshold=max_probability_upper_threshold,
                max_probability_maximum_number=max_probability_maximum_number,
                attention_entropy_upper_threshold=attention_entropy_upper_threshold,
                attention_entropy_maximum_number=attention_entropy_maximum_number,
                disagreeing_neighbors_lower_threshold=(
                    disagreeing_neighbors_lower_threshold
                ),
                disagreeing_neighbors_maximum_number=(
                    disagreeing_neighbors_maximum_number
                ),
                softmax_probabilities_entropy_lower_threshold=(
                    softmax_probabilities_entropy_lower_threshold
                ),
                softmax_probabilities_entropy_maximum_number=(
                    softmax_probabilities_entropy_maximum_number
                ),
                maximum_percentage_for_fine_segmentation=(
                    maximum_percentage_for_fine_segmentation
                ),
                maximum_number_for_fine_segmentation=(
                    maximum_number_for_fine_segmentation
                ),
                manual_routing_maximum_count=(
                    manual_metrics.routing.maximum_count
                    if routing_mode == "rule_based_manual"
                    else 0
                ),
                flattened_attention=flat_np,
                attention_summaries=summary_np,
                attention_available=available_np,
                coarse_segmentation_seconds=coarse_seconds,
                fine_segmentation_seconds=0.0,
                model_processing_seconds=coarse_seconds,
            )

        count = len(batch.records)
        if routing_mode == "fine_segmentation_only":
            route = RoutingResult(
                selected_indices=np.arange(count, dtype=np.int64),
                eligible=np.ones(count, dtype=bool),
                routing_ranks=np.zeros(count, dtype=np.int64),
                maximum_count=count,
            )
        elif routing_mode == "rule_based_manual":
            route = manual_metrics.routing
        else:
            route = manual_metrics.routing

        configured_target_names = [item.name for item in tissue_classes]
        raw_target_np = raw_target.detach().cpu().numpy()
        raw_target_probability_np = (
            raw_target_probabilities.detach().cpu().numpy()
        )
        base_routed_indices = (
            np.empty(0, dtype=np.int64)
            if fine_segmentation_only
            else np.asarray(route.selected_indices, dtype=np.int64)
        )
        special_routing = select_special_fine_segmentation_patches(
            raw_target_np,
            raw_target_probability_np,
            summary_np[:, 0],
            manual_metrics.number_of_disagreeing_neighbors,
            raw_probability_entropy_np,
            configured_target_names,
            special_rules,
            attention_available=available_np,
        )
        combined_selected_indices = (
            np.arange(count, dtype=np.int64)
            if fine_segmentation_only
            else np.union1d(
                base_routed_indices, special_routing.selected_indices
            ).astype(np.int64)
        )
        combined_eligible = (
            np.ones(count, dtype=bool)
            if fine_segmentation_only
            else np.asarray(route.eligible, dtype=bool) | special_routing.eligible
        )
        # Special rules bypass the general-router cap and do not participate
        # in its ranking. A special-only patch therefore keeps routing_rank 0.
        general_routing_ranks = np.asarray(
            route.routing_ranks,
            dtype=np.int64,
        ).copy()
        route = RoutingResult(
            selected_indices=combined_selected_indices,
            eligible=combined_eligible,
            routing_ranks=general_routing_ranks,
            maximum_count=len(combined_selected_indices),
        )
        base_routed_set = set(map(int, base_routed_indices))
        special_rule_candidate_names = [
            [configured_target_names[int(index)] for index in indices]
            for indices in special_routing.forced_candidate_indices
        ]
        candidate_names: list[list[str]] = [[] for _ in batch.records]
        candidate_indices: list[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in batch.records]
        eligible_for_fine = []
        for patch_index in route.selected_indices:
            # Candidate selection ranks only configured target classes. A
            # routed patch with no target meeting the probability floor remains
            # coarse.
            if fine_segmentation_only:
                merged_indices = list(range(len(configured_target_names)))
            else:
                forced_indices = list(
                    map(int, special_routing.forced_candidate_indices[int(patch_index)])
                )
            if (
                not fine_segmentation_only
                and candidate_min_probability == 0.0
                and (
                    candidate_max_classes is None
                    or candidate_max_classes >= len(configured_target_names)
                )
            ):
                # The default sends all configured prompts, in their configured
                # order, even when a special rule alone selected the crop.
                merged_indices = list(range(len(configured_target_names)))
            elif not fine_segmentation_only and int(patch_index) in base_routed_set:
                _, ordinary_indices = select_candidate_classes(
                    configured_target_names,
                    raw_target_probability_np[
                        patch_index, : len(configured_target_names)
                    ],
                    candidate_min_probability,
                    candidate_max_classes,
                )
                merged_indices = forced_indices + [
                    int(index)
                    for index in ordinary_indices
                    if int(index) not in forced_indices
                ]
            elif not fine_segmentation_only:
                merged_indices = forced_indices
            if fine_segmentation_target_classes is not None:
                merged_indices = [configured_target_names.index(name) for name in fine_segmentation_target_classes]
            indices = np.asarray(merged_indices, dtype=np.int64)
            names = [configured_target_names[int(index)] for index in indices]
            candidate_names[patch_index] = names
            candidate_indices[patch_index] = indices
            if names:
                eligible_for_fine.append(int(patch_index))

        synchronize()
        coarse_seconds = time.perf_counter() - coarse_started
        fine_started = time.perf_counter()

        fine_masks: dict[int, np.ndarray] = {}
        candidate_probabilities: dict[int, np.ndarray] = {}
        fine_patch_images: dict[int, Image.Image] = {}
        statuses = ["coarse" for _ in batch.records]
        for patch_index in route.selected_indices:
            if not candidate_names[int(patch_index)]:
                statuses[int(patch_index)] = "coarse_no_eligible_candidate"
        if eligible_for_fine:
            if self.vistapath is None:
                raise RuntimeError("VISTA-Path is required for routed patches")
            raw_fine_records = [
                batch.records[index]
                for index in eligible_for_fine
                if not batch.records[index].image_path
            ]
            if raw_fine_records:
                from ..common.data.raw_wsi import open_trident_patch_reader

                native_patch_sizes = {
                    int(record.metadata.get("original_tile_width", 224))
                    for record in raw_fine_records
                }
                if len(native_patch_sizes) != 1:
                    raise RuntimeError(
                        "One parent contains inconsistent native TRIDENT patch sizes"
                    )
                native_patch_size = native_patch_sizes.pop()
                patch_reader_context = open_trident_patch_reader(
                    raw_fine_records[0],
                    patch_size=fine_context_size_20x,
                    center_on_record=(
                        native_patch_size != fine_context_size_20x
                    ),
                )
            else:
                patch_reader_context = nullcontext(None)
            with patch_reader_context as trident_patch_reader:
                crop_group_size = (
                    1
                    if isinstance(self.vistapath, VistaPathOfficialScriptRunner)
                    else fine_batch_size
                )
                for start in range(0, len(eligible_for_fine), crop_group_size):
                    indices = eligible_for_fine[start : start + crop_group_size]
                    try:
                        (
                            batch_masks,
                            batch_probabilities,
                            batch_images,
                        ) = self._vistapath_batch(
                            indices,
                            batch,
                            candidate_names,
                            candidate_indices,
                            dataset_root,
                            vistapath_probability_threshold,
                            fill_empty_with_highest_probability=(
                                fine_segmentation_empty_area_use_highest_probability
                            ),
                            crop_batch_size=fine_batch_size,
                            trident_patch_reader=trident_patch_reader,
                            retain_images=retain_fine_patch_images,
                            output_center_size=None,
                            use_bounding_box=False,
                        )
                        fine_masks.update(batch_masks)
                        candidate_probabilities.update(batch_probabilities)
                        fine_patch_images.update(batch_images)
                        for index in indices:
                            statuses[index] = "fine"
                    except torch.cuda.OutOfMemoryError as error:
                        record_error(
                            errors_file,
                            "vistapath_batch_oom",
                            batch.parent_stem,
                            error,
                        )
                        print(
                            f"[OOM] Fine batch for {batch.parent_stem}: "
                            "retrying patches individually",
                            flush=True,
                        )
                        gc.collect()
                        torch.cuda.empty_cache()
                        for index in indices:
                            # The same open WSI reader is reused during retries.
                            try:
                                one_masks, one_probabilities, one_images = (
                                    self._vistapath_batch(
                                        [index],
                                        batch,
                                        candidate_names,
                                        candidate_indices,
                                        dataset_root,
                                        vistapath_probability_threshold,
                                        fill_empty_with_highest_probability=(
                                            fine_segmentation_empty_area_use_highest_probability
                                        ),
                                        crop_batch_size=fine_batch_size,
                                        trident_patch_reader=(
                                            trident_patch_reader
                                        ),
                                        retain_images=retain_fine_patch_images,
                                        output_center_size=None,
                                        use_bounding_box=False,
                                    )
                                )
                                fine_masks.update(one_masks)
                                candidate_probabilities.update(one_probabilities)
                                fine_patch_images.update(one_images)
                                statuses[index] = "fine"
                            except Exception as individual_error:
                                record_error(
                                    errors_file,
                                    "fine_patch_failure",
                                    batch.parent_stem,
                                    individual_error,
                                )
                                statuses[index] = "coarse_fallback"
                    except Exception as error:
                        record_error(
                            errors_file,
                            "fine_batch_failure",
                            batch.parent_stem,
                            error,
                        )
                        for index in indices:
                            statuses[index] = "coarse_fallback"

        synchronize()
        fine_seconds = time.perf_counter() - fine_started
        model_seconds = time.perf_counter() - model_started

        return ParentInferenceResult(
            raw_target_cosines=raw_target_np,
            raw_target_probabilities=raw_target_probability_np,
            manual_uncertain=manual_metrics.uncertainty_patch,
            manual_narrow_attention=manual_metrics.narrow_attention_patch,
            manual_neighbor_disagreement=(
                manual_metrics.neighbor_disagreement_patch
            ),
            number_of_disagreeing_neighbors=(
                manual_metrics.number_of_disagreeing_neighbors
            ),
            high_softmax_probabilities_entropy=(
                manual_metrics.high_softmax_probabilities_entropy_patch
            ),
            softmax_probabilities_normalized_entropy=(
                manual_metrics.softmax_probabilities_normalized_entropy
            ),
            strength_low_softmax_probability=(
                manual_metrics.strength_low_softmax_probability
            ),
            strength_attention_narrowness=(
                manual_metrics.strength_attention_narrowness
            ),
            strength_neighbor_disagreement=(
                manual_metrics.strength_neighbor_disagreement
            ),
            strength_high_softmax_entropy=(
                manual_metrics.strength_high_softmax_entropy
            ),
            manual_metric_candidate=manual_metrics.routing.eligible,
            coarse_indices=coarse.detach().cpu().numpy(),
            routing_ranks=route.routing_ranks,
            routed_indices=route.selected_indices,
            indices_of_patches_routed_by_general_rules=base_routed_indices,
            special_rule_candidate=special_routing.eligible,
            special_rule_candidate_names=special_rule_candidate_names,
            special_rules_for_fine_segmentation=special_rules,
            special_rule_selected_counts=tuple(
                len(indices) for indices in special_routing.selected_indices_by_rule
            ),
            candidate_names=candidate_names,
            candidate_indices=candidate_indices,
            fine_masks=fine_masks,
            candidate_probabilities=candidate_probabilities,
            fine_patch_images=fine_patch_images,
            fine_segmentation_status=statuses,
            fine_mask_output_scale=1,
            fine_segmentation_backend=(
                "vistapath_official_inference_py_per_patch"
                if isinstance(self.vistapath, VistaPathOfficialScriptRunner)
                else "vistapath_batched_official_equivalent"
                if getattr(self.vistapath, "official_equivalent", False)
                else "vistapath_model_wrapper"
            ),
            vistapath_checkpoint=str(
                getattr(self.vistapath, "checkpoint_path", "")
            ),
            vistapath_probability_threshold=vistapath_probability_threshold,
            routing_mode=routing_mode,
            general_routing_rule_combination=general_routing_rule_combination,
            max_probability_upper_threshold=max_probability_upper_threshold,
            max_probability_maximum_number=max_probability_maximum_number,
            attention_entropy_upper_threshold=attention_entropy_upper_threshold,
            attention_entropy_maximum_number=attention_entropy_maximum_number,
            disagreeing_neighbors_lower_threshold=(
                disagreeing_neighbors_lower_threshold
            ),
            disagreeing_neighbors_maximum_number=(
                disagreeing_neighbors_maximum_number
            ),
            softmax_probabilities_entropy_lower_threshold=(
                softmax_probabilities_entropy_lower_threshold
            ),
            softmax_probabilities_entropy_maximum_number=(
                softmax_probabilities_entropy_maximum_number
            ),
            maximum_percentage_for_fine_segmentation=(
                maximum_percentage_for_fine_segmentation
            ),
            maximum_number_for_fine_segmentation=(
                maximum_number_for_fine_segmentation
            ),
            manual_routing_maximum_count=(
                manual_metrics.routing.maximum_count
                if routing_mode == "rule_based_manual"
                else 0
            ),
            flattened_attention=flat_np,
            attention_summaries=summary_np,
            attention_available=available_np,
            coarse_segmentation_seconds=coarse_seconds,
            fine_segmentation_seconds=fine_seconds,
            model_processing_seconds=model_seconds,
            fine_probability_thresholds=dict(self._fine_probability_thresholds),
            fine_masks_are_final=(
                isinstance(self.vistapath, VistaPathOfficialScriptRunner)
                or bool(getattr(self.vistapath, "official_equivalent", False))
            ),
            fine_context_size_20x=fine_context_size_20x,
        )

    def _process_vistapath_only(
        self,
        batch: ParentPatchBatch,
        tissue_classes: Sequence[TissueClass],
        dataset_root: str | Path,
        errors_file: str | Path,
        *,
        fine_batch_size: int,
        probability_threshold: float | None,
        fill_empty_with_highest_probability: bool,
        fill_empty_with_largest_predicted_area: bool,
        retain_images: bool,
    ) -> ParentInferenceResult:
        """Run VISTA-Path on every supported native square tile without CONCH."""
        if self.vistapath is None:
            raise RuntimeError("VISTA-Path is required for fine-segmentation-only mode")
        if batch.conch_evidence_available:
            raise ValueError(
                "Fine-segmentation-only input must be prepared without CONCH"
            )
        if fine_batch_size <= 0:
            raise ValueError("fine_batch_size must be positive")
        native_sizes = {
            (
                int(record.metadata.get("original_tile_width", 0)),
                int(record.metadata.get("original_tile_height", 0)),
            )
            for record in batch.records
        }
        if len(native_sizes) != 1:
            raise ValueError(
                "Fine-segmentation-only mode requires one consistent native "
                "TRIDENT tile size per WSI"
            )
        fine_source_width, fine_source_height = next(iter(native_sizes))
        if (
            fine_source_width not in {224, 512, 1024}
            or fine_source_height != fine_source_width
        ):
            raise ValueError(
                "Fine-segmentation-only mode requires square 224x224, 512x512, "
                "or 1024x1024 TRIDENT tiles"
            )

        count = len(batch.records)
        class_names = [item.name for item in tissue_classes]
        class_indices = np.arange(len(class_names), dtype=np.int64)
        candidate_names = [list(class_names) for _ in range(count)]
        candidate_indices = [class_indices.copy() for _ in range(count)]
        all_indices = np.arange(count, dtype=np.int64)
        statuses = ["fine_failure_background" for _ in range(count)]
        fine_masks: dict[int, np.ndarray] = {}
        candidate_probabilities: dict[int, np.ndarray] = {}
        fine_patch_images: dict[int, Image.Image] = {}

        device = next(self.vistapath.parameters()).device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        raw_records = [record for record in batch.records if not record.image_path]
        if raw_records:
            from ..common.data.raw_wsi import open_trident_patch_reader

            reader_context = open_trident_patch_reader(
                raw_records[0],
                patch_size=fine_source_width,
                center_on_record=False,
            )
        else:
            reader_context = nullcontext(None)

        crop_group_size = (
            1
            if isinstance(self.vistapath, VistaPathOfficialScriptRunner)
            else fine_batch_size
        )
        with reader_context as trident_patch_reader:
            for start in range(0, count, crop_group_size):
                indices = list(
                    map(int, all_indices[start : start + crop_group_size])
                )
                try:
                    masks, probabilities, images = self._vistapath_batch(
                        indices,
                        batch,
                        candidate_names,
                        candidate_indices,
                        dataset_root,
                        probability_threshold,
                        fill_empty_with_highest_probability=(
                            fill_empty_with_highest_probability
                        ),
                        fill_empty_with_largest_predicted_area=(
                            fill_empty_with_largest_predicted_area
                        ),
                        crop_batch_size=fine_batch_size,
                        trident_patch_reader=trident_patch_reader,
                        retain_images=retain_images,
                    )
                    fine_masks.update(masks)
                    candidate_probabilities.update(probabilities)
                    fine_patch_images.update(images)
                    for index in indices:
                        statuses[index] = "fine"
                except torch.cuda.OutOfMemoryError as error:
                    record_error(
                        errors_file,
                        "vistapath_batch_oom",
                        batch.parent_stem,
                        error,
                    )
                    gc.collect()
                    torch.cuda.empty_cache()
                    for index in indices:
                        try:
                            masks, probabilities, images = self._vistapath_batch(
                                [index],
                                batch,
                                candidate_names,
                                candidate_indices,
                                dataset_root,
                                probability_threshold,
                                fill_empty_with_highest_probability=(
                                    fill_empty_with_highest_probability
                                ),
                                fill_empty_with_largest_predicted_area=(
                                    fill_empty_with_largest_predicted_area
                                ),
                                crop_batch_size=fine_batch_size,
                                trident_patch_reader=trident_patch_reader,
                                retain_images=retain_images,
                            )
                            fine_masks.update(masks)
                            candidate_probabilities.update(probabilities)
                            fine_patch_images.update(images)
                            statuses[index] = "fine"
                        except Exception as individual_error:
                            record_error(
                                errors_file,
                                "fine_patch_failure",
                                batch.parent_stem,
                                individual_error,
                            )
                except Exception as error:
                    record_error(
                        errors_file,
                        "fine_batch_failure",
                        batch.parent_stem,
                        error,
                    )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        fine_seconds = time.perf_counter() - started
        false = np.zeros(count, dtype=bool)
        zero_float = np.zeros(count, dtype=np.float32)
        zero_int = np.zeros(count, dtype=np.int64)
        empty_target = np.empty((count, 0), dtype=np.float32)
        return ParentInferenceResult(
            raw_target_cosines=empty_target,
            raw_target_probabilities=empty_target.copy(),
            manual_uncertain=false.copy(),
            manual_narrow_attention=false.copy(),
            manual_neighbor_disagreement=false.copy(),
            number_of_disagreeing_neighbors=zero_int.copy(),
            high_softmax_probabilities_entropy=false.copy(),
            softmax_probabilities_normalized_entropy=zero_float.copy(),
            strength_low_softmax_probability=zero_float.copy(),
            strength_attention_narrowness=zero_float.copy(),
            strength_neighbor_disagreement=zero_float.copy(),
            strength_high_softmax_entropy=zero_float.copy(),
            manual_metric_candidate=false.copy(),
            coarse_indices=np.full(count, -1, dtype=np.int16),
            routing_ranks=zero_int.copy(),
            routed_indices=all_indices,
            indices_of_patches_routed_by_general_rules=np.empty(0, dtype=np.int64),
            special_rule_candidate=false.copy(),
            special_rule_candidate_names=[[] for _ in range(count)],
            special_rules_for_fine_segmentation=(),
            special_rule_selected_counts=(),
            candidate_names=candidate_names,
            candidate_indices=candidate_indices,
            fine_masks=fine_masks,
            candidate_probabilities=candidate_probabilities,
            fine_patch_images=fine_patch_images,
            fine_segmentation_status=statuses,
            fine_mask_output_scale=1,
            fine_segmentation_backend=(
                "vistapath_official_inference_py_per_patch"
                if isinstance(self.vistapath, VistaPathOfficialScriptRunner)
                else "vistapath_batched_official_equivalent"
                if getattr(self.vistapath, "official_equivalent", False)
                else "vistapath_model_wrapper"
            ),
            vistapath_checkpoint=str(
                getattr(self.vistapath, "checkpoint_path", "")
            ),
            vistapath_probability_threshold=probability_threshold,
            routing_mode="fine_segmentation_only",
            general_routing_rule_combination="union",
            max_probability_upper_threshold=None,
            max_probability_maximum_number=None,
            attention_entropy_upper_threshold=None,
            attention_entropy_maximum_number=None,
            disagreeing_neighbors_lower_threshold=None,
            disagreeing_neighbors_maximum_number=None,
            softmax_probabilities_entropy_lower_threshold=None,
            softmax_probabilities_entropy_maximum_number=None,
            maximum_percentage_for_fine_segmentation=None,
            maximum_number_for_fine_segmentation=None,
            manual_routing_maximum_count=0,
            flattened_attention=np.empty((count, 0), dtype=np.float32),
            attention_summaries=np.empty((count, 0), dtype=np.float32),
            attention_available=false.copy(),
            coarse_segmentation_seconds=0.0,
            fine_segmentation_seconds=fine_seconds,
            model_processing_seconds=fine_seconds,
            fine_probability_thresholds=dict(self._fine_probability_thresholds),
            fine_masks_are_final=(
                isinstance(self.vistapath, VistaPathOfficialScriptRunner)
                or bool(getattr(self.vistapath, "official_equivalent", False))
            ),
        )

    def _vistapath_batch(
        self,
        patch_indices: list[int],
        batch: ParentPatchBatch,
        candidate_names: list[list[str]],
        candidate_indices: list[np.ndarray],
        dataset_root: str | Path,
        probability_threshold: float | None,
        *,
        fill_empty_with_highest_probability: bool = False,
        fill_empty_with_largest_predicted_area: bool = False,
        crop_batch_size: int,
        trident_patch_reader: (
            Callable[[Sequence[PatchRecord]], list[Image.Image]] | None
        ) = None,
        retain_images: bool = False,
        output_center_size: int | None = None,
        use_bounding_box: bool = True,
    ) -> tuple[
        dict[int, np.ndarray],
        dict[int, np.ndarray],
        dict[int, Image.Image],
    ]:
        """Segment candidates with pair-bounded official-style batching."""
        assert self.vistapath is not None
        root = Path(dataset_root)
        images: list[Image.Image | None] = [None] * len(patch_indices)
        raw_positions: list[int] = []
        raw_records: list[PatchRecord] = []
        for position, patch_index in enumerate(patch_indices):
            image_path = batch.records[patch_index].image_path
            if image_path:
                resolved = resolve_record_path(
                    batch.records[patch_index], image_path, root
                )
                with Image.open(resolved) as handle:
                    images[position] = handle.convert("RGB").copy()
            else:
                raw_positions.append(position)
                raw_records.append(batch.records[patch_index])
        if raw_records:
            if trident_patch_reader is None:
                raise RuntimeError(
                    "Raw VISTA-Path patches require one open TRIDENT WSI reader"
                )
            raw_images = trident_patch_reader(raw_records)
            for position, image in zip(raw_positions, raw_images):
                images[position] = image
        if any(image is None for image in images):
            raise RuntimeError("Failed to load every VISTA-Path input patch")
        if isinstance(self.vistapath, VistaPathOfficialScriptRunner) or getattr(
            self.vistapath, "official_equivalent", False
        ):
            if probability_threshold is not None:
                raise ValueError(
                    "The official VISTA-Path inference.py uses adaptive Otsu; "
                    "a fixed --vistapath-probability-threshold requires "
                    "--vistapath-execution-mode model-wrapper"
                )
            return self._vistapath_official_batch(
                patch_indices,
                [image for image in images if image is not None],
                candidate_names,
                candidate_indices,
                crop_batch_size=crop_batch_size,
                output_center_size=output_center_size,
                retain_images=retain_images,
                fill_empty_with_highest_probability=(
                    fill_empty_with_highest_probability
                ),
                fill_empty_with_largest_predicted_area=(
                    fill_empty_with_largest_predicted_area
                ),
            )
        prediction_args = {
            "batch_size": crop_batch_size,
        }
        if not use_bounding_box:
            prediction_args["use_bounding_box"] = False
        probabilities = self.vistapath.predict_candidates(
            [image for image in images if image is not None],
            [candidate_names[index] for index in patch_indices],
            **prediction_args,
        )
        masks: dict[int, np.ndarray] = {}
        if not hasattr(self, "_fine_probability_thresholds"):
            self._fine_probability_thresholds = {}
        stored_probabilities: dict[int, np.ndarray] = {}
        retained_images: dict[int, Image.Image] = {}
        for patch_index, patch_probabilities, image in zip(
            patch_indices, probabilities, images
        ):
            # Official VISTA-Path transfers foreground probabilities to CPU
            # NumPy before multiclass postprocessing. Preserve that data flow.
            patch_probabilities_numpy = (
                patch_probabilities.detach().cpu().float().numpy()
            )
            assert image is not None
            resized_probabilities_numpy = resize_vistapath_probability_maps(
                patch_probabilities_numpy,
                image.size,
            )
            output_image = image
            adaptive_thresholds = (vistapath_otsu_thresholds(resized_probabilities_numpy) if probability_threshold is None else None)
            if adaptive_thresholds is not None:
                self._fine_probability_thresholds[patch_index] = adaptive_thresholds
            # Merge the full context before cropping, like official box inference.
            exclusive = merge_vistapath_probability_maps(
                resized_probabilities_numpy,
                np.asarray(candidate_indices[patch_index], dtype=np.int64),
                probability_threshold=probability_threshold,
                background_value=-1,
                fill_empty_with_highest_probability=fill_empty_with_highest_probability,
                fill_empty_with_largest_predicted_area=fill_empty_with_largest_predicted_area,
                adaptive_thresholds=adaptive_thresholds,
            )
            if output_center_size is not None:
                output_size = int(output_center_size)
                width, height = image.size
                if output_size <= 0 or output_size > min(width, height):
                    raise ValueError(
                        "VISTA-Path center output size must be positive and fit "
                        "inside its source crop"
                    )
                left = (width - output_size) // 2
                top = (height - output_size) // 2
                resized_probabilities_numpy = resized_probabilities_numpy[
                    :, top : top + output_size, left : left + output_size
                ]
                exclusive = exclusive[top : top + output_size, left : left + output_size]
                output_image = image.crop(
                    (left, top, left + output_size, top + output_size)
                )
            masks[patch_index] = exclusive
            stored_probability_maps = (
                resized_probabilities_numpy
                if output_center_size is not None
                else patch_probabilities_numpy
            )
            stored_probabilities[patch_index] = stored_probability_maps.astype(
                np.float16
            )
            if retain_images:
                retained_images[patch_index] = output_image
        return masks, stored_probabilities, retained_images

    def _vistapath_official_batch(
        self,
        patch_indices: list[int],
        images: list[Image.Image],
        candidate_names: list[list[str]],
        candidate_indices: list[np.ndarray],
        *,
        crop_batch_size: int,
        output_center_size: int | None,
        retain_images: bool,
        fill_empty_with_highest_probability: bool,
        fill_empty_with_largest_predicted_area: bool,
    ) -> tuple[
        dict[int, np.ndarray],
        dict[int, np.ndarray],
        dict[int, Image.Image],
    ]:
        """Use official categorical masks and discard float32 maps after merging."""
        assert self.vistapath is not None
        if isinstance(self.vistapath, VistaPathOfficialScriptRunner):
            predictions = self.vistapath.predict_official_masks(
                images,
                [candidate_names[index] for index in patch_indices],
                batch_size=max(crop_batch_size, *(len(candidate_names[index]) for index in patch_indices)),
            )
        else:
            predictions = self.vistapath.predict_batched_official_masks(
                images,
                [candidate_names[index] for index in patch_indices],
                batch_size=crop_batch_size,
            )
        masks: dict[int, np.ndarray] = {}
        retained_images: dict[int, Image.Image] = {}
        for position, (patch_index, image) in enumerate(zip(patch_indices, images)):
            prediction = predictions[position]
            names = candidate_names[patch_index]
            indices = np.asarray(candidate_indices[patch_index], dtype=np.int64)
            if len(names) != len(indices):
                raise ValueError("Official VISTA-Path classes do not match target indices")
            local_mask = prediction.mask
            probabilities = prediction.probabilities
            if probabilities.shape != (len(names), image.height, image.width):
                raise ValueError("Official VISTA-Path probability shape is invalid")
            if local_mask.shape != (image.height, image.width):
                raise ValueError("Official VISTA-Path mask shape is invalid")
            if not hasattr(self, "_fine_probability_thresholds"):
                self._fine_probability_thresholds = {}
            self._fine_probability_thresholds[patch_index] = prediction.thresholds
            exclusive = np.full(local_mask.shape, -1, dtype=np.int16)
            for local_value, target_index in enumerate(indices, start=1):
                exclusive[local_mask == local_value] = int(target_index)
            if fill_empty_with_highest_probability:
                empty = exclusive < 0
                if np.any(empty):
                    exclusive[empty] = indices[
                        np.argmax(probabilities[:, empty], axis=0)
                    ]
            elif fill_empty_with_largest_predicted_area:
                areas = [
                    int(np.count_nonzero(probabilities[row] >= threshold))
                    for row, threshold in enumerate(prediction.thresholds)
                ]
                if np.any(exclusive < 0):
                    exclusive[exclusive < 0] = int(indices[int(np.argmax(areas))])
            output_image = image
            if output_center_size is not None:
                size = int(output_center_size)
                if size <= 0 or size > min(image.size):
                    raise ValueError("VISTA-Path center output size does not fit crop")
                left = (image.width - size) // 2
                top = (image.height - size) // 2
                exclusive = exclusive[top : top + size, left : left + size]
                output_image = image.crop(
                    (left, top, left + size, top + size)
                )
            masks[patch_index] = exclusive
            if retain_images:
                retained_images[patch_index] = output_image
            # The official-equivalent 40x writer uses the final categorical
            # mask, so neither the result nor its HDF5 file needs these maps.
            predictions[position] = None
            del prediction, probabilities
        return masks, {}, retained_images

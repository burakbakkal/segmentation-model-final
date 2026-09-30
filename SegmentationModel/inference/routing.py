"""Candidate selection and economical per-WSI routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

# CHANGE for SEG Pipeline: normalized entropy is already dimensionless and in
# [0,1], so expose a direct, interpretable focused-attention default.
DEFAULT_ATTENTION_NORMALIZED_ENTROPY_THRESHOLD = 0.25


@dataclass(frozen=True)
class RoutingResult:
    """Hard-routed indices plus eligibility, one-based ranks, and cap size."""

    selected_indices: np.ndarray
    eligible: np.ndarray
    routing_ranks: np.ndarray
    maximum_count: int


@dataclass(frozen=True)
class ManualRoutingResult:
    """Manual metric decisions, strengths, and the resulting hard route."""

    routing: RoutingResult
    uncertainty_patch: np.ndarray
    narrow_attention_patch: np.ndarray
    neighbor_disagreement_patch: np.ndarray
    number_of_disagreeing_neighbors: np.ndarray
    high_softmax_probabilities_entropy_patch: np.ndarray
    softmax_probabilities_normalized_entropy: np.ndarray
    strength_low_softmax_probability: np.ndarray
    strength_attention_narrowness: np.ndarray
    strength_neighbor_disagreement: np.ndarray
    strength_high_softmax_entropy: np.ndarray


@dataclass(frozen=True)
class SpecialFineSegmentationRoutingResult:
    """Sequentially capped class-specific routing decisions outside general rank."""

    selected_indices: np.ndarray
    eligible: np.ndarray
    forced_candidate_indices: tuple[np.ndarray, ...]
    selected_indices_by_rule: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class SpecialFineSegmentationRule:
    """Optional inclusive evidence bounds for one forced target-class prompt."""

    target_class: str
    minimum_target_cosine_similarity: float | None = None
    maximum_target_cosine_similarity: float | None = None
    minimum_target_softmax_probability: float | None = None
    maximum_target_softmax_probability: float | None = None
    minimum_attention_normalized_entropy: float | None = None
    maximum_attention_normalized_entropy: float | None = None
    minimum_disagreeing_neighbors: int | None = None
    maximum_disagreeing_neighbors: int | None = None
    minimum_softmax_probabilities_normalized_entropy: float | None = None
    maximum_softmax_probabilities_normalized_entropy: float | None = None
    maximum_number: int | None = 1000


def _one_based_ranks_from_descending_scores(
    scores: np.ndarray,
    eligible: np.ndarray,
) -> np.ndarray:
    """Rank eligible rows by descending score and stored order for ties."""
    score_values = np.asarray(scores, dtype=np.float32)
    eligible_values = np.asarray(eligible, dtype=bool)
    if score_values.shape != eligible_values.shape:
        raise ValueError("scores and eligible must have the same shape")
    ranked_indices = sorted(
        np.flatnonzero(eligible_values).tolist(),
        key=lambda index: (-float(score_values[index]), index),
    )
    ranks = np.zeros(len(eligible_values), dtype=np.int64)
    for rank, index in enumerate(ranked_indices, start=1):
        ranks[index] = rank
    return ranks


def select_special_fine_segmentation_patches(
    raw_target_cosine_similarities: np.ndarray,
    raw_target_probabilities: np.ndarray,
    attention_normalized_entropy: np.ndarray,
    number_of_disagreeing_neighbors: np.ndarray,
    softmax_probabilities_normalized_entropy: np.ndarray,
    target_class_names: Sequence[str],
    rules: Sequence[SpecialFineSegmentationRule],
    *,
    attention_available: np.ndarray | None = None,
) -> SpecialFineSegmentationRoutingResult:
    """Intersect each rule's supplied bounds and apply stable per-rule caps.

    Omitted bounds do not participate. All supplied lower and upper boundaries
    are inclusive. Matches remain in ascending patch row order and only the
    first ``maximum_number`` are retained. A retained rule also forces its
    named class into that patch's fine-segmentation prompt.
    """
    cosines = np.asarray(raw_target_cosine_similarities, dtype=np.float32)
    probabilities = np.asarray(raw_target_probabilities, dtype=np.float32)
    if cosines.shape != probabilities.shape:
        raise ValueError(
            "raw_target_cosine_similarities must align with raw_target_probabilities"
        )
    if not np.isfinite(cosines).all() or np.any((cosines < -1) | (cosines > 1)):
        raise ValueError(
            "Raw target cosine similarities must be finite and within [-1,1]"
        )
    if probabilities.ndim != 2 or probabilities.shape[1] != len(target_class_names):
        raise ValueError(
            "raw_target_probabilities must align with target_class_names"
        )
    if not np.isfinite(probabilities).all():
        raise ValueError("Raw target probabilities must be finite")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Raw target probabilities must be between zero and one")
    patch_count = probabilities.shape[0]
    attention_entropy = np.asarray(
        attention_normalized_entropy, dtype=np.float32
    )
    disagreeing_neighbors = np.asarray(number_of_disagreeing_neighbors)
    probability_entropy = np.asarray(
        softmax_probabilities_normalized_entropy, dtype=np.float32
    )
    for name, values in (
        ("attention_normalized_entropy", attention_entropy),
        ("number_of_disagreeing_neighbors", disagreeing_neighbors),
        ("softmax_probabilities_normalized_entropy", probability_entropy),
    ):
        if values.shape != (patch_count,):
            raise ValueError(f"{name} must contain one value per patch")
    if not np.isfinite(attention_entropy).all() or np.any(
        (attention_entropy < 0) | (attention_entropy > 1)
    ):
        raise ValueError(
            "attention_normalized_entropy must be finite and within [0,1]"
        )
    if (
        not np.issubdtype(disagreeing_neighbors.dtype, np.integer)
        or np.any((disagreeing_neighbors < 0) | (disagreeing_neighbors > 8))
    ):
        raise ValueError(
            "number_of_disagreeing_neighbors must be integers within [0,8]"
        )
    if not np.isfinite(probability_entropy).all() or np.any(
        (probability_entropy < 0) | (probability_entropy > 1)
    ):
        raise ValueError(
            "softmax_probabilities_normalized_entropy must be finite and within [0,1]"
        )
    if attention_available is None:
        available = np.ones(patch_count, dtype=bool)
    else:
        available = np.asarray(attention_available, dtype=bool)
        if available.shape != (patch_count,):
            raise ValueError("attention_available must contain one value per patch")
    class_lookup = {name: index for index, name in enumerate(target_class_names)}
    if len(class_lookup) != len(target_class_names):
        raise ValueError("Target class names must be unique")

    eligible = np.zeros(patch_count, dtype=bool)
    forced: list[list[int]] = [[] for _ in range(patch_count)]
    selected_by_rule: list[np.ndarray] = []
    for rule in rules:
        class_name = rule.target_class
        if class_name not in class_lookup:
            raise ValueError(f"Unknown special-rule target class: {class_name!r}")
        probability_bounds = (
            rule.minimum_target_softmax_probability,
            rule.maximum_target_softmax_probability,
        )
        cosine_bounds = (
            rule.minimum_target_cosine_similarity,
            rule.maximum_target_cosine_similarity,
        )
        attention_bounds = (
            rule.minimum_attention_normalized_entropy,
            rule.maximum_attention_normalized_entropy,
        )
        neighbor_bounds = (
            rule.minimum_disagreeing_neighbors,
            rule.maximum_disagreeing_neighbors,
        )
        probability_entropy_bounds = (
            rule.minimum_softmax_probabilities_normalized_entropy,
            rule.maximum_softmax_probabilities_normalized_entropy,
        )
        for label, (lower, upper), maximum in (
            ("target cosine similarity", cosine_bounds, 1),
            ("target softmax probability", probability_bounds, 1),
            ("attention entropy", attention_bounds, 1),
            ("softmax probability entropy", probability_entropy_bounds, 1),
            ("neighbor disagreement", neighbor_bounds, 8),
        ):
            minimum = -1 if label == "target cosine similarity" else 0
            if lower is not None and not minimum <= lower <= maximum:
                raise ValueError(f"Special-rule minimum {label} is out of range")
            if upper is not None and not minimum <= upper <= maximum:
                raise ValueError(f"Special-rule maximum {label} is out of range")
            if lower is not None and upper is not None and lower > upper:
                raise ValueError(
                    f"Special-rule {label} bounds must satisfy min <= max"
                )
        for label, value in zip(("minimum", "maximum"), neighbor_bounds):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
            ):
                raise ValueError(
                    f"Special-rule {label} neighbor disagreement must be an integer"
                )
        maximum_number = rule.maximum_number
        if maximum_number is not None and (
            isinstance(maximum_number, bool)
            or not isinstance(maximum_number, (int, np.integer))
            or maximum_number < 0
        ):
            raise ValueError("Special-rule maximum number must be non-negative")
        class_index = class_lookup[class_name]
        cosine_values = cosines[:, class_index]
        values = probabilities[:, class_index]
        matched = np.ones(patch_count, dtype=bool)
        for evidence, (lower, upper) in (
            (cosine_values, cosine_bounds),
            (values, probability_bounds),
            (attention_entropy, attention_bounds),
            (disagreeing_neighbors, neighbor_bounds),
            (probability_entropy, probability_entropy_bounds),
        ):
            if lower is not None:
                matched &= evidence >= lower
            if upper is not None:
                matched &= evidence <= upper
        if any(value is not None for value in attention_bounds):
            matched &= available
        matches = np.flatnonzero(matched).astype(np.int64)
        selected = (
            matches
            if maximum_number is None
            else matches[: int(maximum_number)]
        )
        selected_by_rule.append(selected)
        eligible[selected] = True
        for patch_index in selected:
            if class_index not in forced[int(patch_index)]:
                forced[int(patch_index)].append(class_index)
    selected_indices = np.flatnonzero(eligible).astype(np.int64)
    return SpecialFineSegmentationRoutingResult(
        selected_indices=selected_indices,
        eligible=eligible,
        forced_candidate_indices=tuple(
            np.asarray(indices, dtype=np.int64) for indices in forced
        ),
        selected_indices_by_rule=tuple(selected_by_rule),
    )


def normalized_softmax_probabilities_entropy(
    target_softmax_probabilities: np.ndarray,
) -> np.ndarray:
    """Return normalized Shannon entropy for each target-class probability row."""
    probabilities = np.asarray(target_softmax_probabilities, dtype=np.float32)
    if probabilities.ndim != 2 or probabilities.shape[1] < 1:
        raise ValueError(
            "target_softmax_probabilities must be [patches,target classes]"
        )
    if not np.isfinite(probabilities).all():
        raise ValueError("target softmax probabilities must be finite")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("target softmax probabilities must be between zero and one")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-4):
        raise ValueError("target softmax probabilities must sum to one per patch")
    if probabilities.shape[1] == 1:
        return np.zeros(probabilities.shape[0], dtype=np.float32)
    positive = np.where(probabilities > 0, probabilities, 1.0)
    entropy = -(probabilities * np.log(positive)).sum(axis=1)
    return (entropy / np.log(probabilities.shape[1])).astype(np.float32)


def select_low_confidence_patches(
    maximum_probabilities: np.ndarray,
    confidence_threshold: float,
) -> RoutingResult:
    """Route every patch at or below a fixed manual confidence threshold.

    This deterministic mode applies no learned thresholds or dynamic cap.
    """
    probabilities = np.asarray(maximum_probabilities, dtype=np.float32)
    if probabilities.ndim != 1:
        raise ValueError("One maximum target probability is required per patch")
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must be between zero and one")
    eligible = probabilities <= confidence_threshold
    scores = 1.0 - probabilities
    selected = np.flatnonzero(eligible).astype(np.int64)
    return RoutingResult(
        selected,
        eligible,
        _one_based_ranks_from_descending_scores(scores, eligible),
        len(selected),
    )


def select_manual_rule_patches(
    maximum_probabilities: np.ndarray,
    attention_normalized_entropy: np.ndarray,
    softmax_probabilities_normalized_entropy: np.ndarray,
    attention_available: np.ndarray,
    raw_probability_top1_indices: np.ndarray,
    adjacent_neighbors: Sequence[dict[str, int | None]],
    *,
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
    general_routing_rule_combination: str = "union",
    target_class_probabilities: np.ndarray | None = None,
    target_class_probability_lower_threshold: float | None = None,
) -> ManualRoutingResult:
    """Apply enabled deterministic metrics and optional per-WSI limits.

    In ``union`` mode, a patch is a candidate when it satisfies at least one
    enabled rule and every rule applies its own strongest-first cap before the
    union is formed. In ``intersection`` mode, a patch must satisfy every enabled
    rule; per-rule caps are intentionally ignored so they cannot discard valid
    intersections before the rules are combined. Both modes then apply the
    optional overall per-WSI cap. Exact ranking ties retain stored patch order.
    """
    probabilities = np.asarray(maximum_probabilities, dtype=np.float32)
    normalized_entropy = np.asarray(
        attention_normalized_entropy,
        dtype=np.float32,
    )
    probability_entropy = np.asarray(
        softmax_probabilities_normalized_entropy,
        dtype=np.float32,
    )
    attention_available = np.asarray(attention_available, dtype=bool)
    raw_top1 = np.asarray(raw_probability_top1_indices, dtype=np.int64)
    patch_count = len(probabilities)
    target_probabilities = np.zeros(patch_count, dtype=np.float32)
    if target_class_probability_lower_threshold is not None:
        if not 0 <= target_class_probability_lower_threshold <= 1:
            raise ValueError("Target-class probability threshold must be within [0, 1]")
        target_probabilities = np.asarray(target_class_probabilities, dtype=np.float32)
        if target_probabilities.shape != (patch_count,) or not np.isfinite(target_probabilities).all() or np.any((target_probabilities < 0) | (target_probabilities > 1)):
            raise ValueError("Target-class probabilities must contain one valid probability per patch")
    if general_routing_rule_combination not in {"union", "intersection"}:
        raise ValueError(
            "general_routing_rule_combination must be 'union' or 'intersection'"
        )
    expected_shape = (patch_count,)
    for name, values in (
        ("attention_normalized_entropy", normalized_entropy),
        ("attention_available", attention_available),
        ("softmax_probabilities_normalized_entropy", probability_entropy),
        ("raw_probability_top1_indices", raw_top1),
    ):
        if values.shape != expected_shape:
            raise ValueError(f"{name} must contain one value per patch")
    if (
        not np.isfinite(probability_entropy).all()
        or np.any(probability_entropy < 0)
        or np.any(probability_entropy > 1)
    ):
        raise ValueError(
            "softmax_probabilities_normalized_entropy must be finite and within [0,1]"
        )
    if len(adjacent_neighbors) != patch_count:
        raise ValueError("adjacent_neighbors must contain one record per patch")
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
            or not isinstance(
                disagreeing_neighbors_lower_threshold, (int, np.integer)
            )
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
    per_rule_maximum_numbers = {
        "max_probability_maximum_number": max_probability_maximum_number,
        "attention_entropy_maximum_number": attention_entropy_maximum_number,
        "disagreeing_neighbors_maximum_number": (
            disagreeing_neighbors_maximum_number
        ),
        "softmax_probabilities_entropy_maximum_number": (
            softmax_probabilities_entropy_maximum_number
        ),
    }
    for name, value in per_rule_maximum_numbers.items():
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 0
        ):
            raise ValueError(f"{name} must be a non-negative integer")
    if (
        maximum_percentage_for_fine_segmentation is not None
        and not 0 <= maximum_percentage_for_fine_segmentation <= 1
    ):
        raise ValueError(
            "maximum_percentage_for_fine_segmentation must be between zero and one"
        )
    if (
        maximum_number_for_fine_segmentation is not None
        and (
            isinstance(maximum_number_for_fine_segmentation, bool)
            or not isinstance(maximum_number_for_fine_segmentation, (int, np.integer))
            or maximum_number_for_fine_segmentation < 0
        )
    ):
        raise ValueError(
            "maximum_number_for_fine_segmentation must be a non-negative integer"
        )

    uncertainty = (
        probabilities <= max_probability_upper_threshold
        if max_probability_upper_threshold is not None
        else np.zeros(patch_count, dtype=bool)
    )
    if max_probability_upper_threshold is not None:
        # Low-confidence strength is the absolute complement of the highest
        # target probability. The threshold controls eligibility only.
        uncertainty_strength = np.clip(
            1.0 - probabilities, 0.0, 1.0
        ).astype(np.float32)
    else:
        uncertainty_strength = np.zeros(patch_count, dtype=np.float32)

    narrow_attention = (
        attention_available
        & (normalized_entropy <= attention_entropy_upper_threshold)
        if attention_entropy_upper_threshold is not None
        else np.zeros(patch_count, dtype=bool)
    )
    if attention_entropy_upper_threshold is not None:
        # Narrowness is an absolute property of the normalized attention map,
        # independent of the threshold used to decide rule eligibility. The
        # threshold controls only ``narrow_attention`` above; unavailable maps
        # have no usable narrowness evidence.
        narrowness_strength = np.where(
            attention_available,
            np.clip(1.0 - normalized_entropy, 0.0, 1.0),
            0.0,
        ).astype(np.float32)
    else:
        narrowness_strength = np.zeros(patch_count, dtype=np.float32)

    neighbor_directions = (
        "top",
        "bottom",
        "left",
        "right",
        "top-left",
        "top-right",
        "bottom-left",
        "bottom-right",
    )
    disagreement_counts = np.zeros(patch_count, dtype=np.int8)
    for patch_index, neighbors in enumerate(adjacent_neighbors):
        center_class = raw_top1[patch_index]
        for direction in neighbor_directions:
            neighbor_index = neighbors.get(direction)
            if (
                neighbor_index is not None
                and raw_top1[int(neighbor_index)] != center_class
            ):
                disagreement_counts[patch_index] += 1
    neighbor_disagreement = (
        disagreement_counts >= int(disagreeing_neighbors_lower_threshold)
        if disagreeing_neighbors_lower_threshold is not None
        else np.zeros(patch_count, dtype=bool)
    )
    neighbor_disagreement_strength = (
        disagreement_counts.astype(np.float32) / 8.0
    ).astype(np.float32)
    high_probability_entropy = (
        probability_entropy >= softmax_probabilities_entropy_lower_threshold
        if softmax_probabilities_entropy_lower_threshold is not None
        else np.zeros(patch_count, dtype=bool)
    )
    if softmax_probabilities_entropy_lower_threshold is not None:
        # Entropy strength is the absolute normalized class uncertainty. The
        # threshold controls eligibility but does not rescale this strength.
        probability_entropy_strength = np.clip(
            probability_entropy, 0.0, 1.0
        ).astype(np.float32)
    else:
        probability_entropy_strength = np.zeros(patch_count, dtype=np.float32)

    raw_metric_flags = {
        1: uncertainty,
        2: narrow_attention,
        3: neighbor_disagreement,
        4: high_probability_entropy,
        5: target_probabilities >= target_class_probability_lower_threshold if target_class_probability_lower_threshold is not None else np.zeros(patch_count, dtype=bool),
    }
    metric_strengths = {
        1: uncertainty_strength,
        2: narrowness_strength,
        3: neighbor_disagreement_strength,
        4: probability_entropy_strength,
        5: target_probabilities,
    }
    metric_enabled = {
        1: max_probability_upper_threshold is not None,
        2: attention_entropy_upper_threshold is not None,
        3: disagreeing_neighbors_lower_threshold is not None,
        4: softmax_probabilities_entropy_lower_threshold is not None,
        5: target_class_probability_lower_threshold is not None,
    }
    metric_maximum_numbers = {
        1: max_probability_maximum_number,
        2: attention_entropy_maximum_number,
        3: disagreeing_neighbors_maximum_number,
        4: softmax_probabilities_entropy_maximum_number,
        5: None,
    }

    def limit_rule_matches(metric_id: int) -> np.ndarray:
        """Apply a stable, strongest-first cap to one rule's matches."""
        matches = raw_metric_flags[metric_id]
        maximum_number = metric_maximum_numbers[metric_id]
        if maximum_number is None:
            return matches
        matching_indices = np.flatnonzero(matches).tolist()
        ranked_indices = sorted(
            matching_indices,
            key=lambda index: (-float(metric_strengths[metric_id][index]), index),
        )
        limited = np.zeros(patch_count, dtype=bool)
        limited[ranked_indices[: int(maximum_number)]] = True
        return limited

    # Union preserves the historical per-rule strongest-first caps. Intersection
    # deliberately uses the raw threshold matches and relies only on the overall
    # cap after all enabled conditions have been combined.
    metric_flags = (
        {
            metric_id: limit_rule_matches(metric_id)
            for metric_id in raw_metric_flags
        }
        if general_routing_rule_combination == "union"
        else {
            metric_id: matches.copy()
            for metric_id, matches in raw_metric_flags.items()
        }
    )
    uncertainty = metric_flags[1]
    narrow_attention = metric_flags[2]
    neighbor_disagreement = metric_flags[3]
    high_probability_entropy = metric_flags[4]
    enabled_metric_ids = [
        metric_id for metric_id, enabled in metric_enabled.items() if enabled
    ]
    eligible = np.zeros(patch_count, dtype=bool)
    if enabled_metric_ids:
        if general_routing_rule_combination == "union":
            for metric_id in enabled_metric_ids:
                eligible |= metric_flags[metric_id]
        else:
            eligible = np.ones(patch_count, dtype=bool)
            for metric_id in enabled_metric_ids:
                eligible &= metric_flags[metric_id]

    maximum_count = patch_count
    if maximum_percentage_for_fine_segmentation is not None:
        maximum_count = min(
            maximum_count,
            int(np.floor(patch_count * maximum_percentage_for_fine_segmentation)),
        )
    if maximum_number_for_fine_segmentation is not None:
        maximum_count = min(
            maximum_count, int(maximum_number_for_fine_segmentation)
        )

    fulfilled_rule_count = np.zeros(patch_count, dtype=np.int8)
    fulfilled_rule_strength_sum = np.zeros(patch_count, dtype=np.float32)
    for metric_id, enabled in metric_enabled.items():
        if not enabled:
            continue
        fulfilled = metric_flags[metric_id]
        fulfilled_rule_count += fulfilled.astype(np.int8)
        fulfilled_rule_strength_sum += np.where(
            fulfilled,
            metric_strengths[metric_id],
            0.0,
        ).astype(np.float32)

    eligible_indices = np.flatnonzero(eligible).tolist()
    ranked = sorted(
        eligible_indices,
        key=lambda index: (
            -int(fulfilled_rule_count[index]),
            -float(fulfilled_rule_strength_sum[index]),
            index,
        ),
    )
    selected = np.sort(
        np.asarray(ranked[:maximum_count], dtype=np.int64)
    )
    # Rank zero means the patch is not a manual-rule candidate. Eligible
    # patches use one-based ranks, where one is the highest routing priority.
    routing_ranks = np.zeros(patch_count, dtype=np.int64)
    for rank, index in enumerate(ranked, start=1):
        routing_ranks[index] = rank

    return ManualRoutingResult(
        routing=RoutingResult(selected, eligible, routing_ranks, maximum_count),
        uncertainty_patch=uncertainty,
        narrow_attention_patch=narrow_attention,
        neighbor_disagreement_patch=neighbor_disagreement,
        number_of_disagreeing_neighbors=disagreement_counts,
        high_softmax_probabilities_entropy_patch=high_probability_entropy,
        softmax_probabilities_normalized_entropy=probability_entropy,
        strength_low_softmax_probability=uncertainty_strength,
        strength_attention_narrowness=narrowness_strength,
        strength_neighbor_disagreement=neighbor_disagreement_strength,
        strength_high_softmax_entropy=probability_entropy_strength,
    )


def select_candidate_classes(
    target_class_names: Sequence[str],
    raw_target_probabilities: np.ndarray,
    minimum_probability: float = 0.0,
    maximum_classes: int | None = None,
) -> tuple[list[str], np.ndarray]:
    """Choose up to ``maximum_classes`` targets meeting the probability floor.

    ``target_class_names`` already comes exclusively from the resolved prompt set,
    so auxiliary HistoSelect-only names can never become fine-mask candidates.
    """
    probabilities = np.asarray(raw_target_probabilities, dtype=np.float32)
    if probabilities.ndim != 1 or len(probabilities) != len(target_class_names):
        raise ValueError("One raw softmax probability is required per target class")
    if not np.isfinite(probabilities).all():
        raise ValueError("Raw target probabilities must be finite")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("Raw target probabilities must be between zero and one")
    if not 0 <= minimum_probability <= 1:
        raise ValueError("minimum_probability must be between zero and one")
    if maximum_classes is not None and maximum_classes < 1:
        raise ValueError("maximum_classes must be at least one")
    top_count = len(probabilities) if maximum_classes is None else min(maximum_classes, len(probabilities))
    indices = np.argsort(-probabilities, kind="stable")[:top_count]
    indices = indices[probabilities[indices] >= minimum_probability]
    return [target_class_names[index] for index in indices], indices.astype(np.int64)

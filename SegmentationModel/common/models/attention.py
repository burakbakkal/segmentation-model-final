"""Stable validation and summarization of optional 14x14 CONCH attention."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import CONCH_ATTENTION_SIDE, SPATIAL_SUMMARY_COUNT

ATTENTION_SIDE = CONCH_ATTENTION_SIDE
ATTENTION_CELLS = ATTENTION_SIDE * ATTENTION_SIDE
NEGATIVE_TOLERANCE = -1e-6
MIN_TOTAL_MASS = 1e-12
# CHANGE for SEG Pipeline: give attention and attribution summaries one shared, explicit column order.
SPATIAL_SUMMARY_NAMES = (
    "normalized_entropy",
    "center_x",
    "center_y",
    "sigma_x",
    "sigma_y",
    "spatial_spread",
)
assert len(SPATIAL_SUMMARY_NAMES) == SPATIAL_SUMMARY_COUNT


@dataclass(frozen=True)
class AttentionFeatures:
    """Validated map, six summaries, and an explicit availability state."""

    normalized_map: np.ndarray
    summaries: np.ndarray
    available: bool
    invalid_reason: str | None = None


def _unavailable(reason: str) -> AttentionFeatures:
    return AttentionFeatures(
        normalized_map=np.zeros((ATTENTION_SIDE, ATTENTION_SIDE), dtype=np.float32),
        summaries=np.zeros(SPATIAL_SUMMARY_COUNT, dtype=np.float32),
        available=False,
        invalid_reason=reason,
    )


def summarize_attention(attention: np.ndarray | None) -> AttentionFeatures:
    """Return the normalized map and six agreed summaries.

    Summary order: normalized entropy, center x, center y, sigma x, sigma y,
    spatial spread.
    """
    if attention is None:
        return _unavailable("missing")
    values = np.asarray(attention, dtype=np.float32)
    if values.shape != (ATTENTION_SIDE, ATTENTION_SIDE):
        return _unavailable(f"unexpected shape {values.shape}")
    if not np.isfinite(values).all():
        return _unavailable("non-finite value")
    if float(values.min()) < NEGATIVE_TOLERANCE:
        return _unavailable("meaningful negative value")
    values = np.maximum(values, 0.0)
    mass = float(values.sum(dtype=np.float64))
    if mass <= MIN_TOTAL_MASS:
        return _unavailable("zero mass")

    probability = (values / mass).astype(np.float32)
    positive = probability[probability > 0]
    entropy = float(-(positive * np.log(positive)).sum(dtype=np.float64))
    normalized_entropy = entropy / float(np.log(ATTENTION_CELLS))

    # CHANGE for SEG Pipeline: locate each visual token at the center of its
    # equal-width spatial cell instead of stretching token centers to the edges.
    axis = (
        (np.arange(ATTENTION_SIDE, dtype=np.float32) + np.float32(0.5))
        / np.float32(ATTENTION_SIDE)
    )
    x_grid, y_grid = np.meshgrid(axis, axis)
    center_x = float((probability * x_grid).sum(dtype=np.float64))
    center_y = float((probability * y_grid).sum(dtype=np.float64))
    variance_x = float((probability * (x_grid - center_x) ** 2).sum(dtype=np.float64))
    variance_y = float((probability * (y_grid - center_y) ** 2).sum(dtype=np.float64))
    sigma_x = float(np.sqrt(max(variance_x, 0.0)))
    sigma_y = float(np.sqrt(max(variance_y, 0.0)))
    spread = float(np.sqrt(variance_x + variance_y))

    summaries = np.asarray(
        [
            normalized_entropy,
            center_x,
            center_y,
            sigma_x,
            sigma_y,
            spread,
        ],
        dtype=np.float32,
    )
    return AttentionFeatures(probability, summaries, True)


def summarize_attention_batch(
    maps: np.ndarray | None,
    declared_available: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Summarize an aligned map batch for routing inputs.

    Returns flattened normalized maps ``[N, 196]``, summaries ``[N, 6]``, and
    float availability flags ``[N]``. Unavailable maps are zero-filled but
    remain distinguishable through the flag.
    """
    if maps is None:
        count = 0 if declared_available is None else len(declared_available)
        return (
            np.zeros((count, ATTENTION_CELLS), dtype=np.float32),
            np.zeros((count, SPATIAL_SUMMARY_COUNT), dtype=np.float32),
            np.zeros(count, dtype=np.float32),
        )
    flat, summaries, available = [], [], []
    for index, attention in enumerate(maps):
        if declared_available is not None and not bool(declared_available[index]):
            result = _unavailable("not declared available")
        else:
            result = summarize_attention(attention)
        flat.append(result.normalized_map.reshape(-1))
        summaries.append(result.summaries)
        available.append(float(result.available))
    return (
        np.stack(flat).astype(np.float32),
        np.stack(summaries).astype(np.float32),
        np.asarray(available, dtype=np.float32),
    )


# CHANGE for SEG Pipeline: summarize only target-supporting attribution while
# preserving the caller's original signed map unchanged.
def summarize_positive_attribution(
    signed_attribution: np.ndarray | None,
) -> AttentionFeatures:
    """Compute the six spatial summaries after temporarily clamping negatives to zero."""
    if signed_attribution is None:
        return _unavailable("missing")
    signed = np.asarray(signed_attribution, dtype=np.float32)
    if signed.shape != (ATTENTION_SIDE, ATTENTION_SIDE):
        return _unavailable(f"unexpected shape {signed.shape}")
    if not np.isfinite(signed).all():
        return _unavailable("non-finite value")
    positive_only = np.maximum(signed, 0.0)
    return summarize_attention(positive_only)


# CHANGE for SEG Pipeline: batch the positive-only attribution summary contract
# for sparse TRIDENT persistence and normalized dataset loading.
def summarize_positive_attribution_batch(
    signed_maps: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return positive-only normalized maps, six summaries, and availability."""
    if signed_maps is None:
        return (
            np.zeros((0, ATTENTION_CELLS), dtype=np.float32),
            np.zeros((0, len(SPATIAL_SUMMARY_NAMES)), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
        )
    maps = np.asarray(signed_maps, dtype=np.float32)
    if maps.ndim != 3:
        raise ValueError(f"signed attribution batch must be rank 3, got {maps.shape}")
    if maps.shape[0] == 0:
        return (
            np.zeros((0, ATTENTION_CELLS), dtype=np.float32),
            np.zeros((0, len(SPATIAL_SUMMARY_NAMES)), dtype=np.float32),
            np.zeros(0, dtype=np.float32),
        )
    results = [summarize_positive_attribution(item) for item in maps]
    return (
        np.stack([item.normalized_map.reshape(-1) for item in results]).astype(np.float32),
        np.stack([item.summaries for item in results]).astype(np.float32),
        np.asarray([float(item.available) for item in results], dtype=np.float32),
    )

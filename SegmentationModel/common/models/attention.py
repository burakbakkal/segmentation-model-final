"""Stable validation and summarization of optional 14x14 CONCH attention."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import CONCH_ATTENTION_SIDE, SPATIAL_SUMMARY_COUNT

ATTENTION_SIDE = CONCH_ATTENTION_SIDE
ATTENTION_CELLS = ATTENTION_SIDE * ATTENTION_SIDE
NEGATIVE_TOLERANCE = -1e-6
MIN_TOTAL_MASS = 1e-12
# Stable column order written to every CONCH-enabled inference HDF5.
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
    """Six validated attention summaries and an explicit availability state."""

    summaries: np.ndarray
    available: bool


def _unavailable() -> AttentionFeatures:
    return AttentionFeatures(
        summaries=np.zeros(SPATIAL_SUMMARY_COUNT, dtype=np.float32),
        available=False,
    )


def summarize_attention(attention: np.ndarray | None) -> AttentionFeatures:
    """Return six agreed summaries for one valid CONCH attention map.

    Summary order: normalized entropy, center x, center y, sigma x, sigma y,
    spatial spread.
    """
    if attention is None:
        return _unavailable()
    values = np.asarray(attention, dtype=np.float32)
    if values.shape != (ATTENTION_SIDE, ATTENTION_SIDE):
        return _unavailable()
    if not np.isfinite(values).all():
        return _unavailable()
    if float(values.min()) < NEGATIVE_TOLERANCE:
        return _unavailable()
    values = np.maximum(values, 0.0)
    mass = float(values.sum(dtype=np.float64))
    if mass <= MIN_TOTAL_MASS:
        return _unavailable()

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
    return AttentionFeatures(summaries, True)


def summarize_attention_batch(
    maps: np.ndarray | None,
    declared_available: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Summarize an aligned map batch for routing inputs.

    Returns summaries ``[N, 6]`` and float availability flags ``[N]``.
    Unavailable maps are zero-filled but remain distinguishable through the flag.
    """
    if maps is None:
        count = 0 if declared_available is None else len(declared_available)
        return (
            np.zeros((count, SPATIAL_SUMMARY_COUNT), dtype=np.float32),
            np.zeros(count, dtype=np.float32),
        )
    summaries, available = [], []
    for index, attention in enumerate(maps):
        if declared_available is not None and not bool(declared_available[index]):
            result = _unavailable()
        else:
            result = summarize_attention(attention)
        summaries.append(result.summaries)
        available.append(float(result.available))
    return (
        np.stack(summaries).astype(np.float32),
        np.asarray(available, dtype=np.float32),
    )

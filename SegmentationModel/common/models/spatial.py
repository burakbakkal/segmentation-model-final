"""Exact adjacent-neighbor lookup for WSI patch grids."""

from __future__ import annotations

from typing import Sequence

import numpy as np


NEIGHBOR_OFFSETS = {
    "top": (0, -1),
    "bottom": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
    "top-left": (-1, -1),
    "top-right": (1, -1),
    "bottom-left": (-1, 1),
    "bottom-right": (1, 1),
}


def adjacent_neighbor_indices(
    coordinates: np.ndarray,
    patch_size: int = 224,
    group_ids: Sequence[str] | None = None,
) -> list[dict[str, int | None]]:
    """Find exact neighbors without crossing source-image boundaries."""
    coordinates = np.asarray(coordinates, dtype=np.int64)
    grids = coordinates // patch_size
    if group_ids is None:
        groups = ["__single_group__"] * len(grids)
    else:
        groups = [str(value) for value in group_ids]
        if len(groups) != len(grids):
            raise ValueError("group_ids must contain one value per coordinate")
    lookup = {
        (group, int(grid[0]), int(grid[1])): index
        for index, (group, grid) in enumerate(zip(groups, grids))
    }
    if len(lookup) != len(grids):
        raise ValueError(
            "Duplicate patch grid coordinates within one neighbor group are not allowed"
        )
    result = []
    for group, (grid_x, grid_y) in zip(groups, grids):
        neighbors: dict[str, int | None] = {}
        for name, (dx, dy) in NEIGHBOR_OFFSETS.items():
            neighbors[name] = lookup.get(
                (group, int(grid_x) + dx, int(grid_y) + dy)
            )
        result.append(neighbors)
    return result

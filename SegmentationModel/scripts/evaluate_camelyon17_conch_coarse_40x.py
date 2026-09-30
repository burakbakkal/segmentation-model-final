#!/usr/bin/env python3
"""Evaluate raw-CONCH coarse tumor labels on native CAMELYON17 masks.

Only retained patches whose saved ``coarse_segmentation_label`` equals the
configured tumor output value are read from the reference mask. Because this
run uses a non-overlapping TRIDENT grid, confusion counts can be accumulated
exactly without decoding the complete native WSI canvas again.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import openslide


def _metrics(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    def divide(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    return {
        "dice": divide(2 * tp, 2 * tp + fp + fn),
        "iou": divide(tp, tp + fp + fn),
        "precision": divide(tp, tp + fp),
        "recall": divide(tp, tp + fn),
    }


def _text(value: object) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _evaluate_one(task: tuple[str, str, int, int, int]) -> dict[str, Any]:
    h5_text, gt_text, gt_tumor_count, patch_extent, tumor_value = task
    started = time.monotonic()
    h5_path = Path(h5_text)
    with h5py.File(h5_path, "r") as handle:
        coordinates = np.asarray(handle["coords"], dtype=np.int64)
        grid = np.asarray(handle["grid_coords"], dtype=np.int64)
        labels = np.asarray(handle["coarse_segmentation_label"], dtype=np.int64)
        relative_path = _text(handle.attrs["wsi_relative_path"])

    if coordinates.shape != (len(labels), 2) or grid.shape != (len(labels), 2):
        raise ValueError(f"coordinate/label mismatch in {h5_path}")
    # Adjacent retained cells must not overlap at native resolution.
    lookup = {tuple(map(int, cell)): coordinates[index] for index, cell in enumerate(grid)}
    for (gx, gy), (x, y) in lookup.items():
        right = lookup.get((gx + 1, gy))
        below = lookup.get((gx, gy + 1))
        if right is not None and int(right[0]) < int(x) + patch_extent:
            raise ValueError(f"overlapping horizontal coarse patches in {h5_path}")
        if below is not None and int(below[1]) < int(y) + patch_extent:
            raise ValueError(f"overlapping vertical coarse patches in {h5_path}")

    slide = openslide.OpenSlide(gt_text)
    try:
        width, height = map(int, slide.dimensions)
        tp = predicted_tumor_count = 0
        for x_value, y_value in coordinates[labels == tumor_value]:
            x, y = int(x_value), int(y_value)
            read_width = max(0, min(patch_extent, width - x))
            read_height = max(0, min(patch_extent, height - y))
            if read_width == 0 or read_height == 0:
                continue
            region = np.asarray(slide.read_region((x, y), 0, (read_width, read_height)))
            tp += int(np.count_nonzero(region[..., 0] > 0))
            predicted_tumor_count += read_width * read_height
    finally:
        slide.close()

    fp = predicted_tumor_count - tp
    fn = int(gt_tumor_count) - tp
    if fn < 0:
        raise ValueError(f"intersection exceeds GT tumor count in {h5_path}")
    return {
        "wsi": Path(relative_path).stem,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "predicted_tumor_pixels": predicted_tumor_count,
        "ground_truth_tumor_pixels": int(gt_tumor_count),
        "metrics": _metrics(tp, fp, fn),
        "seconds": time.monotonic() - started,
    }


def _mean(values: list[float | None]) -> float | None:
    usable = [float(value) for value in values if value is not None]
    return sum(usable) / len(usable) if usable else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5-directory", type=Path, required=True)
    parser.add_argument("--reference-directory", type=Path, required=True)
    parser.add_argument("--fine-evaluation-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--patch-extent-40x", type=int, default=448)
    parser.add_argument("--tumor-output-value", type=int, default=2)
    args = parser.parse_args()

    previous = json.loads(args.fine_evaluation_json.read_text(encoding="utf-8"))
    gt_counts = {
        str(row["wsi"]): int(row["tp"]) + int(row["fn"])
        for row in previous["per_wsi"]
    }
    tasks = []
    for h5_path in sorted(args.h5_directory.glob("*.h5")):
        with h5py.File(h5_path, "r") as handle:
            relative_path = _text(handle.attrs["wsi_relative_path"])
        stem = Path(relative_path).stem
        gt_path = args.reference_directory / f"{stem}_mask.tif"
        tasks.append(
            (
                str(h5_path), str(gt_path), gt_counts[stem],
                args.patch_extent_40x, args.tumor_output_value,
            )
        )

    rows = []
    context = mp.get_context("spawn")
    with context.Pool(args.workers) as pool:
        for index, row in enumerate(pool.imap_unordered(_evaluate_one, tasks), 1):
            rows.append(row)
            print(
                f"[{index}/{len(tasks)}] {row['wsi']}: "
                f"precision={row['metrics']['precision']:.6f}, "
                f"recall={row['metrics']['recall']:.6f}",
                flush=True,
            )
    rows.sort(key=lambda row: row["wsi"])
    totals = {key: sum(int(row[key]) for row in rows) for key in ("tp", "fp", "fn")}
    result = {
        "method": "raw CONCH coarse segmentation only",
        "resolution": "native level-0 (~40x patch geometry)",
        "wsi_count": len(rows),
        "pooled_pixel_counts": totals,
        "pooled_global_metrics": _metrics(**totals),
        "per_image_mean_metrics": {
            metric: _mean([row["metrics"][metric] for row in rows])
            for metric in ("dice", "iou", "precision", "recall")
        },
        "per_wsi": rows,
    }
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "per_wsi"}, indent=2))


if __name__ == "__main__":
    main()

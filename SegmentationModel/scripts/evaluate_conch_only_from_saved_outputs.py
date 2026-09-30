#!/usr/bin/env python3
"""Recover exact CONCH-only metrics from saved hybrid segmentation outputs.

This evaluator does not rerun tissue detection, tiling, CONCH, routing, or
VISTA-Path.  For ordinary image datasets it reconstructs the coarse label map
directly from the per-WSI HDF5 file.  For very large CAMELYON masks it starts
from the already-saved hybrid confusion matrix and replaces counts only in
TIFF tiles touched by a VISTA-Path crop.  The latter avoids decoding complete
whole-slide masks a second time.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from PIL import Image

from evaluate_all_processed_datasets import (
    METRICS,
    _canonical_reference,
    _configs,
    _confusion_from_arrays,
    _read_first_channel,
    _strip_hash,
    _summarize_dataset,
    _write_per_class_csv,
    _write_summary_csv,
)

Image.MAX_IMAGE_PIXELS = None


def _grid_step(coordinates: np.ndarray, fallback: int) -> tuple[int, int]:
    """Return the integer grid stride along x and y."""

    result: list[int] = []
    for axis in (0, 1):
        unique = np.unique(coordinates[:, axis])
        differences = np.diff(unique)
        differences = differences[differences > 0]
        if not len(differences):
            result.append(fallback)
            continue
        step = int(differences[0])
        for value in differences[1:]:
            step = math.gcd(step, int(value))
        result.append(step or fallback)
    return result[0], result[1]


def _load_coarse_geometry(
    h5_path: Path,
    *,
    use_40x_coordinates: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """Load coordinates, coarse labels, fine rows, and inferred patch size."""

    with h5py.File(h5_path, "r") as handle:
        coordinates = np.asarray(
            handle["coords" if use_40x_coordinates else "level_coords"],
            dtype=np.int64,
        )
        labels = np.asarray(handle["coarse_segmentation_label"], dtype=np.uint8)
        fine_indices = np.asarray(
            handle["indices_of_fine_segmented_patches"], dtype=np.int64
        )
    fallback = 448 if use_40x_coordinates else 224
    step = _grid_step(coordinates, fallback)
    return coordinates, labels, fine_indices, step


def _paint_coarse_array(
    shape: tuple[int, int],
    coordinates: np.ndarray,
    labels: np.ndarray,
    patch_size: tuple[int, int],
) -> np.ndarray:
    """Recreate the zero-overlap coarse categorical mask."""

    height, width = shape
    patch_width, patch_height = patch_size
    output = np.zeros((height, width), dtype=np.uint8)
    for (x, y), label in zip(coordinates, labels):
        x, y = int(x), int(y)
        right = min(width, x + patch_width)
        bottom = min(height, y + patch_height)
        if x < right and y < bottom and right > 0 and bottom > 0:
            output[max(0, y) : bottom, max(0, x) : right] = label
    return output


def _evaluate_array_conch_task(task: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    prediction_path = Path(task["prediction"])
    reference, reference_rule = _canonical_reference(
        task["dataset"], prediction_path, task["reference_roots"]
    )
    final_prediction = _read_first_channel(prediction_path)
    coordinates, labels, _, patch_size = _load_coarse_geometry(
        Path(task["h5"]), use_40x_coordinates=task["use_40x_coordinates"]
    )
    coarse = _paint_coarse_array(
        final_prediction.shape, coordinates, labels, patch_size
    )
    original_prediction_shape = list(coarse.shape)
    resized = coarse.shape != reference.shape
    if resized:
        coarse = np.asarray(
            Image.fromarray(coarse, mode="L").resize(
                (reference.shape[1], reference.shape[0]),
                Image.Resampling.NEAREST,
            )
        )
    confusion = _confusion_from_arrays(
        coarse, reference, task["class_count"], task["ignore_value"]
    )
    return {
        "image": _strip_hash(prediction_path),
        "confusion": confusion.tolist(),
        "reference_shape": list(reference.shape),
        "original_prediction_shape": original_prediction_shape,
        "prediction_resized_to_reference": resized,
        "reference_rule": reference_rule,
        "recovery_method": "coarse labels and coordinates reconstructed from saved HDF5",
        "seconds": time.monotonic() - started,
    }


def _touched_fine_tiles(
    coordinates: np.ndarray,
    fine_indices: np.ndarray,
    patch_size: tuple[int, int],
    width: int,
    height: int,
    *,
    tile_size: int,
    fine_context_size: int,
) -> set[tuple[int, int]]:
    """Return every output tile that the saved fine overlay could modify."""

    patch_width, patch_height = patch_size
    tiles: set[tuple[int, int]] = set()
    tile_columns = math.ceil(width / tile_size)
    tile_rows = math.ceil(height / tile_size)
    for patch_index in fine_indices:
        patch_x, patch_y = map(int, coordinates[int(patch_index)])
        context_x = patch_x + (patch_width - fine_context_size) // 2
        context_y = patch_y + (patch_height - fine_context_size) // 2
        if (
            context_x >= width
            or context_y >= height
            or context_x + fine_context_size <= 0
            or context_y + fine_context_size <= 0
        ):
            continue
        first_column = max(0, context_x // tile_size)
        last_column = min(
            tile_columns - 1,
            (context_x + fine_context_size - 1) // tile_size,
        )
        first_row = max(0, context_y // tile_size)
        last_row = min(
            tile_rows - 1,
            (context_y + fine_context_size - 1) // tile_size,
        )
        for tile_y in range(first_row, last_row + 1):
            for tile_x in range(first_column, last_column + 1):
                tiles.add((tile_y, tile_x))
    return tiles


def _coarse_tile(
    *,
    left: int,
    top: int,
    read_width: int,
    read_height: int,
    coordinate_to_label: dict[tuple[int, int], int],
    patch_size: tuple[int, int],
    x_residue: int,
    y_residue: int,
) -> np.ndarray:
    """Recreate one coarse mask tile using the sparse tissue-patch grid."""

    patch_width, patch_height = patch_size
    right, bottom = left + read_width, top + read_height
    tile = np.zeros((read_height, read_width), dtype=np.uint8)
    first_x = x_residue + ((left - patch_width + 1 - x_residue) // patch_width) * patch_width
    first_y = y_residue + ((top - patch_height + 1 - y_residue) // patch_height) * patch_height
    for patch_y in range(first_y, bottom, patch_height):
        for patch_x in range(first_x, right, patch_width):
            label = coordinate_to_label.get((patch_x, patch_y))
            if label is None:
                continue
            x0, x1 = max(left, patch_x), min(right, patch_x + patch_width)
            y0, y1 = max(top, patch_y), min(bottom, patch_y + patch_height)
            if x0 < x1 and y0 < y1:
                tile[y0 - top : y1 - top, x0 - left : x1 - left] = label
    return tile


def _evaluate_camelyon_conch_task(task: dict[str, Any]) -> dict[str, Any]:
    """Adjust a saved hybrid confusion matrix only in fine-touched tiles."""

    import openslide

    started = time.monotonic()
    prediction_path = Path(task["prediction"])
    stem = _strip_hash(prediction_path)
    reference_path = Path(task["reference_root"]) / f"{stem}_mask.tif"
    coordinates, labels, fine_indices, patch_size = _load_coarse_geometry(
        Path(task["h5"]), use_40x_coordinates=True
    )
    saved_row = json.loads(Path(task["hybrid_checkpoint"]).read_text(encoding="utf-8"))
    confusion = np.asarray(saved_row["confusion"], dtype=np.int64)
    final_slide = openslide.OpenSlide(str(prediction_path))
    reference_slide = openslide.OpenSlide(str(reference_path))
    changed_pixels = 0
    examined_pixels = 0
    try:
        if final_slide.dimensions != reference_slide.dimensions:
            raise ValueError(
                f"{stem}: prediction {final_slide.dimensions} != "
                f"reference {reference_slide.dimensions}"
            )
        width, height = final_slide.dimensions
        tile_size = int(task["tile_size"])
        fine_context_size = int(task["fine_context_size_40x"])
        touched_tiles = _touched_fine_tiles(
            coordinates,
            fine_indices,
            patch_size,
            width,
            height,
            tile_size=tile_size,
            fine_context_size=fine_context_size,
        )
        coordinate_to_label = {
            (int(x), int(y)): int(label)
            for (x, y), label in zip(coordinates, labels)
        }
        x_residue = int(coordinates[0, 0] % patch_size[0])
        y_residue = int(coordinates[0, 1] % patch_size[1])
        delta = np.zeros_like(confusion)
        for tile_y, tile_x in sorted(touched_tiles):
            left, top = tile_x * tile_size, tile_y * tile_size
            read_width = min(tile_size, width - left)
            read_height = min(tile_size, height - top)
            final = np.asarray(
                final_slide.read_region((left, top), 0, (read_width, read_height))
            )[..., 0]
            reference = np.asarray(
                reference_slide.read_region((left, top), 0, (read_width, read_height))
            )[..., 0]
            coarse = _coarse_tile(
                left=left,
                top=top,
                read_width=read_width,
                read_height=read_height,
                coordinate_to_label=coordinate_to_label,
                patch_size=patch_size,
                x_residue=x_residue,
                y_residue=y_residue,
            )
            if np.any(final > 2) or np.any(reference > 2) or np.any(coarse > 2):
                raise ValueError(f"{stem}: categorical value outside 0..2")
            old = np.bincount(
                reference.ravel() * 3 + final.ravel(), minlength=9
            ).reshape(3, 3)
            new = np.bincount(
                reference.ravel() * 3 + coarse.ravel(), minlength=9
            ).reshape(3, 3)
            delta += new - old
            changed_pixels += int(np.count_nonzero(final != coarse))
            examined_pixels += int(final.size)
        confusion += delta
        if np.any(confusion < 0):
            raise RuntimeError(f"{stem}: negative recovered confusion count")
    finally:
        final_slide.close()
        reference_slide.close()
    return {
        "image": stem,
        "confusion": confusion.tolist(),
        "reference_shape": saved_row["reference_shape"],
        "original_prediction_shape": saved_row["original_prediction_shape"],
        "prediction_resized_to_reference": False,
        "reference_rule": saved_row["reference_rule"],
        "recovery_method": "saved hybrid confusion adjusted only in fine-touched 512-pixel TIFF tiles",
        "fine_touched_tiles": len(touched_tiles),
        "pixels_examined_for_delta": examined_pixels,
        "pixels_changed_by_fine_segmentation": changed_pixels,
        "seconds": time.monotonic() - started,
    }


def _write_comparison_csv(
    path: Path,
    conch_summaries: list[dict[str, Any]],
    hybrid_report: Path,
) -> None:
    hybrid = json.loads(hybrid_report.read_text(encoding="utf-8"))
    hybrid_by_dataset = {row["dataset"]: row for row in hybrid["datasets"]}
    fields = ["dataset", "method", *METRICS]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for conch in conch_summaries:
            hybrid_row = hybrid_by_dataset[conch["dataset"]]
            for method, summary in (
                ("CONCH only", conch),
                ("CONCH + VISTA-Path", hybrid_row),
            ):
                macro = summary["pooled_target_class_macro"]
                writer.writerow(
                    {"dataset": conch["dataset"], "method": method, **macro}
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--datasets-root", type=Path, required=True)
    parser.add_argument("--hybrid-report-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--datasets", nargs="*")
    args = parser.parse_args()

    args.output_directory.mkdir(parents=True, exist_ok=True)
    configs = _configs(args.processed_root, args.datasets_root)
    if args.datasets:
        wanted = set(args.datasets)
        configs = [row for row in configs if row["dataset"] in wanted]
    reference_roots = {
        "BCSS": str(args.datasets_root / "BCSS/raw/bcss_0p25mpp/masks"),
    }
    summaries: list[dict[str, Any]] = []
    overall_started = time.monotonic()
    context = mp.get_context("spawn")
    for config in configs:
        prediction_directory = Path(config["prediction_dir"])
        predictions = sorted(prediction_directory.glob("*.tif"))
        h5_directory = (
            args.processed_root
            / config["dataset"]
            / "20x_224px_0px_overlap"
            / "segmentation_pipeline_outputs"
            / "h5_files_per_wsi"
        )
        h5_by_stem = {_strip_hash(path): path for path in h5_directory.glob("*.h5")}
        checkpoint_directory = (
            args.output_directory / ".per_image_checkpoints" / config["dataset"]
        )
        checkpoint_directory.mkdir(parents=True, exist_ok=True)
        rows: list[dict[str, Any]] = []
        completed: set[str] = set()
        for checkpoint in sorted(checkpoint_directory.glob("*.json")):
            row = json.loads(checkpoint.read_text(encoding="utf-8"))
            rows.append(row)
            completed.add(row["image"])
        tasks: list[dict[str, Any]] = []
        for prediction in predictions:
            stem = _strip_hash(prediction)
            if stem in completed:
                continue
            if stem not in h5_by_stem:
                raise FileNotFoundError(f"missing HDF5 for {config['dataset']} {stem}")
            task = {
                "dataset": config["dataset"],
                "prediction": str(prediction),
                "h5": str(h5_by_stem[stem]),
                "class_count": len(config["classes"]) - 1,
                "ignore_value": config.get("ignore_value"),
                "reference_roots": reference_roots,
                "reference_root": config.get("reference_root"),
                "use_40x_coordinates": config["resolution"].startswith("0.25"),
                "tile_size": 512,
                "fine_context_size_40x": 1024,
            }
            if config["kind"] == "camelyon":
                hybrid_checkpoint = (
                    args.hybrid_report_directory
                    / ".per_image_checkpoints"
                    / config["dataset"]
                    / f"{stem}.json"
                )
                if not hybrid_checkpoint.is_file():
                    raise FileNotFoundError(hybrid_checkpoint)
                task["hybrid_checkpoint"] = str(hybrid_checkpoint)
            tasks.append(task)
        worker = (
            _evaluate_camelyon_conch_task
            if config["kind"] == "camelyon"
            else _evaluate_array_conch_task
        )
        started = time.monotonic()
        pool = context.Pool(processes=min(args.workers, len(tasks))) if tasks else None
        try:
            iterator = pool.imap_unordered(worker, tasks) if pool else ()
            for index, row in enumerate(iterator, start=len(completed) + 1):
                rows.append(row)
                (checkpoint_directory / f"{row['image']}.json").write_text(
                    json.dumps(row), encoding="utf-8"
                )
                detail = (
                    f" changed={row.get('pixels_changed_by_fine_segmentation', 0):,}"
                    if config["kind"] == "camelyon"
                    else ""
                )
                print(
                    f"[{config['dataset']} {index}/{len(predictions)}] "
                    f"{row['image']} {row['seconds']:.1f}s{detail}",
                    flush=True,
                )
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        rows.sort(key=lambda row: row["image"])
        summary = _summarize_dataset(config, rows)
        summary["wall_seconds"] = time.monotonic() - started
        summary["recovery_method"] = (
            "No model inference. CAMELYON counts are recovered by replacing only "
            "fine-touched TIFF-tile counts in the saved hybrid confusion matrices; "
            "smaller masks are reconstructed directly from saved coarse HDF5 labels."
        )
        summaries.append(summary)
        (args.output_directory / f"{config['dataset']}_segmentation_metrics.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(
            f"COMPLETED {config['dataset']}: images={len(rows)} "
            f"macro_dice={summary['pooled_target_class_macro']['dice']:.6f} "
            f"wall={summary['wall_seconds']:.1f}s",
            flush=True,
        )

    combined = {
        "evaluation_name": "zero-overlap CONCH-only coarse segmentation",
        "model_stages_rerun": [],
        "recovery_method": (
            "Recovered from saved HDF5 coarse labels and saved hybrid confusion "
            "matrices; CONCH and VISTA-Path were not rerun."
        ),
        "primary_aggregation": "macro average of exact pooled metrics across target classes",
        "metric_formulas": {
            "dice": "2TP/(2TP+FP+FN)",
            "iou": "TP/(TP+FP+FN)",
            "precision": "TP/(TP+FP)",
            "recall": "TP/(TP+FN)",
        },
        "total_wall_seconds": time.monotonic() - overall_started,
        "datasets": summaries,
    }
    combined_path = args.output_directory / "all_datasets_segmentation_metrics.json"
    combined_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    _write_summary_csv(
        args.output_directory / "all_datasets_segmentation_metrics_summary.csv",
        summaries,
    )
    _write_per_class_csv(
        args.output_directory / "all_datasets_per_class_metrics.csv", summaries
    )
    hybrid_report = args.hybrid_report_directory / "all_datasets_segmentation_metrics.json"
    _write_comparison_csv(
        args.output_directory / "conch_only_vs_conch_plus_vistapath.csv",
        summaries,
        hybrid_report,
    )
    print(f"ALL DATASETS COMPLETED in {combined['total_wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

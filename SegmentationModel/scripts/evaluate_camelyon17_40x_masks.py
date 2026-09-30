#!/usr/bin/env python3
"""Evaluate native-resolution CAMELYON17 tumor masks without loading a WSI at once.

Both the pipeline prediction and the prepared CAMELYON17 reference mask are
categorical (0=background, 1=normal tissue, 2=tumor).  Evaluation therefore
treats value 2 as tumor in both files and every other value as non-tumor.
Counts are accumulated from level-0 image chunks and are sufficient to derive
metrics for both classes exactly.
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

import numpy as np
import openslide


def _ratio(numerator: int, denominator: int) -> float | None:
    """Return a metric value, or ``None`` when its denominator is zero."""

    return numerator / denominator if denominator else None


def _class_metrics(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    return {
        "dice": _ratio(2 * tp, 2 * tp + fp + fn),
        "iou": _ratio(tp, tp + fp + fn),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
    }


def _mean(values: list[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(value)]
    return sum(finite) / len(finite) if finite else None


def _prediction_stem(path: Path) -> str:
    return path.stem.split("--", 1)[0]


def _evaluate_one(task: tuple[str, str, int, int, int]) -> dict[str, Any]:
    prediction_text, reference_text, chunk_size, tumor_value, reference_tumor_value = task
    prediction_path = Path(prediction_text)
    reference_path = Path(reference_text)
    started = time.monotonic()

    prediction = openslide.OpenSlide(str(prediction_path))
    reference = openslide.OpenSlide(str(reference_path))
    try:
        if prediction.dimensions != reference.dimensions:
            raise ValueError(
                f"dimension mismatch: prediction={prediction.dimensions}, "
                f"reference={reference.dimensions}"
            )
        width, height = prediction.dimensions
        tp = fp = fn = tn = 0
        for y in range(0, height, chunk_size):
            read_height = min(chunk_size, height - y)
            for x in range(0, width, chunk_size):
                read_width = min(chunk_size, width - x)
                predicted_rgba = np.asarray(
                    prediction.read_region((x, y), 0, (read_width, read_height))
                )
                reference_rgba = np.asarray(
                    reference.read_region((x, y), 0, (read_width, read_height))
                )
                predicted_tumor = predicted_rgba[..., 0] == tumor_value
                reference_tumor = reference_rgba[..., 0] == reference_tumor_value
                intersection = int(np.count_nonzero(predicted_tumor & reference_tumor))
                predicted_count = int(np.count_nonzero(predicted_tumor))
                reference_count = int(np.count_nonzero(reference_tumor))
                pixels = read_width * read_height
                tp += intersection
                fp += predicted_count - intersection
                fn += reference_count - intersection
                tn += pixels - predicted_count - reference_count + intersection
    finally:
        prediction.close()
        reference.close()

    tumor = _class_metrics(tp, fp, fn)
    non_tumor = _class_metrics(tn, fn, fp)
    image_macro = {
        metric: _mean([tumor[metric], non_tumor[metric]])
        for metric in ("dice", "iou", "precision", "recall")
    }
    return {
        "wsi": _prediction_stem(prediction_path),
        "prediction_path": str(prediction_path),
        "reference_path": str(reference_path),
        "width": width,
        "height": height,
        "pixels": width * height,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "tumor": tumor,
        "non_tumor": non_tumor,
        "class_macro": image_macro,
        "seconds": time.monotonic() - started,
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "wsi", "width", "height", "pixels", "tp", "fp", "fn", "tn",
        "tumor_dice", "tumor_iou", "tumor_precision", "tumor_recall",
        "non_tumor_dice", "non_tumor_iou", "non_tumor_precision",
        "non_tumor_recall", "macro_dice", "macro_iou", "macro_precision",
        "macro_recall", "seconds",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flattened: dict[str, Any] = {key: row[key] for key in fields if key in row}
            for prefix in ("tumor", "non_tumor"):
                for metric, value in row[prefix].items():
                    flattened[f"{prefix}_{metric}"] = value
            for metric, value in row["class_macro"].items():
                flattened[f"macro_{metric}"] = value
            writer.writerow(flattened)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-directory", type=Path, required=True)
    parser.add_argument("--reference-directory", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--tumor-output-value", type=int, default=2)
    parser.add_argument("--reference-tumor-value", type=int, default=2)
    args = parser.parse_args()

    predictions = sorted(args.prediction_directory.glob("*.tif"))
    tasks: list[tuple[str, str, int, int, int]] = []
    for prediction_path in predictions:
        stem = _prediction_stem(prediction_path)
        reference_path = args.reference_directory / f"{stem}_mask.tif"
        if not reference_path.is_file():
            raise FileNotFoundError(reference_path)
        tasks.append(
            (
                str(prediction_path),
                str(reference_path),
                args.chunk_size,
                args.tumor_output_value,
                args.reference_tumor_value,
            )
        )
    if not tasks:
        raise RuntimeError(f"No prediction TIFFs found in {args.prediction_directory}")

    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    context = mp.get_context("spawn")
    with context.Pool(processes=args.workers) as pool:
        for index, row in enumerate(pool.imap_unordered(_evaluate_one, tasks), start=1):
            rows.append(row)
            print(
                f"[{index}/{len(tasks)}] {row['wsi']}: "
                f"tumor Dice={row['tumor']['dice']:.6f}, "
                f"IoU={row['tumor']['iou']:.6f}, {row['seconds']:.1f}s",
                flush=True,
            )
    rows.sort(key=lambda item: item["wsi"])

    total = {key: sum(int(row[key]) for row in rows) for key in ("tp", "fp", "fn", "tn")}
    pooled = {
        "tumor": _class_metrics(total["tp"], total["fp"], total["fn"]),
        "non_tumor": _class_metrics(total["tn"], total["fn"], total["fp"]),
    }
    pooled["class_macro"] = {
        metric: _mean([pooled["tumor"][metric], pooled["non_tumor"][metric]])
        for metric in ("dice", "iou", "precision", "recall")
    }
    per_image_class = {
        class_name: {
            metric: _mean([row[class_name][metric] for row in rows])
            for metric in ("dice", "iou", "precision", "recall")
        }
        for class_name in ("tumor", "non_tumor")
    }
    per_image_class_macro = {
        metric: _mean([row["class_macro"][metric] for row in rows])
        for metric in ("dice", "iou", "precision", "recall")
    }
    result = {
        "evaluation": {
            "resolution": "native level-0 (~40x)",
            "prediction_mapping": {"tumor": args.tumor_output_value, "non_tumor": "all other values"},
            "reference_mapping": {
                "tumor": args.reference_tumor_value,
                "non_tumor": "all other values",
            },
            "evaluation_domain": "complete native WSI canvas",
            "undefined_metric_policy": "exclude undefined class/image values from means",
            "wsi_count": len(rows),
            "total_pixels": sum(int(row["pixels"]) for row in rows),
            "elapsed_seconds": time.monotonic() - started,
        },
        "pooled_pixel_counts": total,
        "pooled_global_metrics": pooled,
        "per_image_mean_metrics_by_class": per_image_class,
        "per_image_mean_class_macro_metrics": per_image_class_macro,
        "per_wsi": rows,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _write_csv(args.output_csv, rows)
    print(json.dumps({key: value for key, value in result.items() if key != "per_wsi"}, indent=2))


if __name__ == "__main__":
    main()

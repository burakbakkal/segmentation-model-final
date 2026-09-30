#!/usr/bin/env python3
"""Evaluate saved zero-overlap segmentation TIFFs for the retained datasets.

The evaluator computes exact pooled pixel counts and derives Dice, IoU,
precision, and recall for every configured target class.  The primary
``target_class_macro`` result is the unweighted mean of those pooled per-class
metrics; the reserved background label is reported separately and is not part
of that macro.  Per-image target-class macro statistics are also retained.

CAMELYON16 and CAMELYON17 are streamed in chunks at native level 0 (about 40x)
so that complete slides never have to fit in memory.  The smaller datasets are
read as arrays.  Categorical predictions whose dimensions differ slightly from
the reference grid are resized with nearest-neighbor interpolation, and every
such alignment is recorded in the output report.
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
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


METRICS = ("dice", "iou", "precision", "recall")

BCSS_RETAINED_RAW_VALUES = (
    1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21
)


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _metrics(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    return {
        "dice": _ratio(2 * tp, 2 * tp + fp + fn),
        "iou": _ratio(tp, tp + fp + fn),
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
    }


def _finite_mean(values: list[float | None]) -> float | None:
    finite = [float(x) for x in values if x is not None and math.isfinite(x)]
    return float(np.mean(finite)) if finite else None


def _finite_median(values: list[float | None]) -> float | None:
    finite = [float(x) for x in values if x is not None and math.isfinite(x)]
    return float(np.median(finite)) if finite else None


def _strip_hash(path: Path) -> str:
    return path.stem.split("--", 1)[0]


def _read_first_channel(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        array = np.asarray(opened)
    if array.ndim == 3:
        array = array[..., 0]
    return np.asarray(array)


def _remap_bcss_labels(labels: np.ndarray, *, preserve_background: bool) -> np.ndarray:
    """Map original BCSS IDs to contiguous evaluation IDs 1..19."""
    remap = np.full(256, 255, dtype=np.uint8)
    if preserve_background:
        remap[0] = 0
    for output_value, raw_value in enumerate(BCSS_RETAINED_RAW_VALUES, start=1):
        remap[raw_value] = output_value
    return remap[np.asarray(labels, dtype=np.uint8)]


def _canonical_reference(dataset: str, prediction: Path, roots: dict[str, str]) -> tuple[np.ndarray, str]:
    stem = _strip_hash(prediction)
    root = Path(roots[dataset])
    if dataset == "BCSS":
        reference_name = stem.replace("MPP-0.5000", "MPP-0.2500") + ".png"
        raw = _read_first_channel(root / reference_name)
        return (
            _remap_bcss_labels(raw, preserve_background=False),
            "raw values 0,7,15 ignored; retained values remapped to 1..19",
        )
    raise ValueError(f"Unsupported array dataset: {dataset}")


def _confusion_from_arrays(
    prediction: np.ndarray,
    reference: np.ndarray,
    class_count: int,
    ignore_value: int | None,
) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.int64)
    reference = np.asarray(reference, dtype=np.int64)
    valid = np.ones(reference.shape, dtype=bool)
    if ignore_value is not None:
        valid &= reference != ignore_value
    valid &= (reference >= 0) & (reference <= class_count)
    if np.any((prediction[valid] < 0) | (prediction[valid] > class_count)):
        values = np.unique(prediction[valid][(prediction[valid] < 0) | (prediction[valid] > class_count)])
        raise ValueError(f"prediction contains invalid labels: {values.tolist()}")
    encoded = reference[valid] * (class_count + 1) + prediction[valid]
    return np.bincount(encoded, minlength=(class_count + 1) ** 2).reshape(
        class_count + 1, class_count + 1
    )


def _evaluate_array_task(task: dict[str, Any]) -> dict[str, Any]:
    started = time.monotonic()
    prediction_path = Path(task["prediction"])
    reference, reference_rule = _canonical_reference(
        task["dataset"], prediction_path, task["reference_roots"]
    )
    prediction = _read_first_channel(prediction_path)
    if task["dataset"] == "BCSS":
        prediction = _remap_bcss_labels(prediction, preserve_background=True)
    original_prediction_shape = list(prediction.shape)
    resized = prediction.shape != reference.shape
    if resized:
        prediction = np.asarray(
            Image.fromarray(prediction.astype(np.uint8)).resize(
                (reference.shape[1], reference.shape[0]), Image.Resampling.NEAREST
            )
        )
    confusion = _confusion_from_arrays(
        prediction, reference, task["class_count"], task["ignore_value"]
    )
    return {
        "image": _strip_hash(prediction_path),
        "confusion": confusion.tolist(),
        "reference_shape": list(reference.shape),
        "original_prediction_shape": original_prediction_shape,
        "prediction_resized_to_reference": resized,
        "reference_rule": reference_rule,
        "seconds": time.monotonic() - started,
    }


def _evaluate_camelyon_task(task: dict[str, Any]) -> dict[str, Any]:
    import openslide

    started = time.monotonic()
    prediction_path = Path(task["prediction"])
    stem = _strip_hash(prediction_path)
    reference_path = Path(task["reference_root"]) / f"{stem}_mask.tif"
    prediction = openslide.OpenSlide(str(prediction_path))
    reference = openslide.OpenSlide(str(reference_path))
    try:
        if prediction.dimensions != reference.dimensions:
            raise ValueError(
                f"{stem}: prediction {prediction.dimensions} != reference {reference.dimensions}"
            )
        width, height = prediction.dimensions
        confusion = np.zeros((3, 3), dtype=np.int64)
        chunk = int(task["chunk_size"])
        for y in range(0, height, chunk):
            read_height = min(chunk, height - y)
            for x in range(0, width, chunk):
                read_width = min(chunk, width - x)
                pred = np.asarray(
                    prediction.read_region((x, y), 0, (read_width, read_height))
                )[..., 0]
                ref = np.asarray(
                    reference.read_region((x, y), 0, (read_width, read_height))
                )[..., 0]
                if np.any(pred > 2) or np.any(ref > 2):
                    raise ValueError(f"{stem}: values outside categorical range 0..2")
                confusion += np.bincount(ref.ravel() * 3 + pred.ravel(), minlength=9).reshape(3, 3)
    finally:
        prediction.close()
        reference.close()
    return {
        "image": stem,
        "confusion": confusion.tolist(),
        "reference_shape": [height, width],
        "original_prediction_shape": [height, width],
        "prediction_resized_to_reference": False,
        "reference_rule": "categorical 0=background, 1=normal tissue, 2=tumor",
        "seconds": time.monotonic() - started,
    }


def _class_counts(confusion: np.ndarray, value: int) -> dict[str, int]:
    tp = int(confusion[value, value])
    fp = int(confusion[:, value].sum() - tp)
    fn = int(confusion[value, :].sum() - tp)
    return {"tp": tp, "fp": fp, "fn": fn}


def _summarize_dataset(config: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    confusion = sum((np.asarray(row["confusion"], dtype=np.int64) for row in rows))
    names = config["classes"]
    per_class: dict[str, Any] = {}
    for value, name in enumerate(names):
        counts = _class_counts(confusion, value)
        per_class[name] = {"mask_value": value, **counts, **_metrics(**counts)}
    target_names = names[1:]
    target_macro = {
        metric: _finite_mean([per_class[name][metric] for name in target_names])
        for metric in METRICS
    }
    image_macros: dict[str, list[float | None]] = {metric: [] for metric in METRICS}
    for row in rows:
        image_confusion = np.asarray(row["confusion"], dtype=np.int64)
        image_class_metrics = []
        for value in range(1, len(names)):
            image_class_metrics.append(_metrics(**_class_counts(image_confusion, value)))
        for metric in METRICS:
            image_macros[metric].append(
                _finite_mean([class_result[metric] for class_result in image_class_metrics])
            )
    positive_name = config.get("positive_class")
    return {
        "dataset": config["dataset"],
        "evaluation_resolution": config["resolution"],
        "evaluated_images": len(rows),
        "target_classes": target_names,
        "background_policy": (
            "mask value 0 is reported separately and excluded from the primary target-class macro; "
            "background pixels remain in one-vs-rest counts unless the dataset marks them as ignore"
        ),
        "ignore_policy": config.get("ignore_policy", "no ignored reference pixels"),
        "prediction_alignment": {
            "images_resized_with_nearest_neighbor": sum(
                bool(row["prediction_resized_to_reference"]) for row in rows
            ),
            "reason": config.get("alignment_note", "prediction and reference grids normally match"),
        },
        "confusion_matrix_rows_reference_columns_prediction": confusion.tolist(),
        "pooled_per_class": per_class,
        "pooled_target_class_macro": target_macro,
        "requested_positive_class": (
            {"class_name": positive_name, **per_class[positive_name]}
            if positive_name else None
        ),
        "per_image_target_class_macro": {
            metric: {
                "mean": _finite_mean(values),
                "median": _finite_median(values),
            }
            for metric, values in image_macros.items()
        },
        "total_valid_reference_pixels": int(confusion.sum()),
        "elapsed_worker_seconds": float(sum(row["seconds"] for row in rows)),
        "per_image": rows,
    }


def _write_summary_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    fields = [
        "dataset", "evaluation_resolution", "evaluated_images",
        "macro_dice", "macro_iou", "macro_precision", "macro_recall",
        "positive_class", "positive_dice", "positive_iou", "positive_precision",
        "positive_recall", "resized_prediction_count",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            macro = summary["pooled_target_class_macro"]
            positive = summary["requested_positive_class"]
            writer.writerow({
                "dataset": summary["dataset"],
                "evaluation_resolution": summary["evaluation_resolution"],
                "evaluated_images": summary["evaluated_images"],
                **{f"macro_{metric}": macro[metric] for metric in METRICS},
                "positive_class": positive["class_name"] if positive else "",
                **{f"positive_{metric}": positive[metric] if positive else "" for metric in METRICS},
                "resized_prediction_count": summary["prediction_alignment"]["images_resized_with_nearest_neighbor"],
            })


def _write_per_class_csv(path: Path, summaries: list[dict[str, Any]]) -> None:
    fields = ["dataset", "class_name", "mask_value", "tp", "fp", "fn", *METRICS]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for summary in summaries:
            for name, result in summary["pooled_per_class"].items():
                writer.writerow({"dataset": summary["dataset"], "class_name": name, **result})


def _configs(root: Path, datasets: Path) -> list[dict[str, Any]]:
    output = lambda dataset, resolution: str(
        root / dataset / "20x_224px_0px_overlap" / "segmentation_pipeline_outputs"
        / f"tif_masks_{resolution}"
    )
    return [
        {
            "dataset": "CAMELYON16", "resolution": "native level-0 (~40x)",
            "prediction_dir": output("CAMELYON16", "40x"),
            "reference_root": str(datasets / "CAMELYON16/raw/CAMELYON16/masks"),
            "classes": ["background", "normal tissue", "tumor"], "positive_class": "tumor",
            "kind": "camelyon",
        },
        {
            "dataset": "CAMELYON17", "resolution": "native level-0 (~40x)",
            "prediction_dir": output("CAMELYON17", "40x"),
            "reference_root": str(datasets / "CAMELYON17/raw/masks"),
            "classes": ["background", "normal tissue", "tumor"], "positive_class": "tumor",
            "kind": "camelyon",
        },
        {
            "dataset": "BCSS", "resolution": "0.25 mpp reference grid (~40x)",
            "prediction_dir": output("BCSS", "40x"),
            "classes": ["background", "tumor", "stroma", "lymphocytic infiltrate", "necrosis or debris",
                        "glandular secretions", "blood", "metaplasia NOS", "fat", "plasma cells",
                        "other immune infiltrate", "mucoid material", "normal acinus or duct", "lymphatics",
                        "nerve", "skin adnexa", "blood vessel", "angioinvasion", "ductal carcinoma in situ",
                        "other tissue"],
            "positive_class": "tumor", "kind": "array", "ignore_value": 255,
            "ignore_policy": "raw BCSS values 0, 7, and 15 are excluded from every metric",
            "alignment_note": (
                "saved BCSS 40x TIFF dimensions equal the 20x TIFF dimensions; categorical predictions "
                "are nearest-neighbor resized to the genuine 0.25-mpp reference grid"
            ),
        },
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-root", type=Path, required=True)
    parser.add_argument("--datasets-root", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--datasets", nargs="*")
    args = parser.parse_args()

    args.output_directory.mkdir(parents=True, exist_ok=True)
    all_configs = _configs(args.processed_root, args.datasets_root)
    if args.datasets:
        wanted = set(args.datasets)
        all_configs = [config for config in all_configs if config["dataset"] in wanted]
        missing = wanted - {config["dataset"] for config in all_configs}
        if missing:
            raise ValueError(f"unknown datasets: {sorted(missing)}")

    reference_roots = {
        "BCSS": str(args.datasets_root / "BCSS/raw/bcss_0p25mpp/masks"),
    }
    summaries = []
    overall_started = time.monotonic()
    context = mp.get_context("spawn")
    for config in all_configs:
        predictions = sorted(Path(config["prediction_dir"]).glob("*.tif"))
        if not predictions:
            raise FileNotFoundError(f"no TIFF predictions in {config['prediction_dir']}")
        checkpoint_directory = args.output_directory / ".per_image_checkpoints" / config["dataset"]
        checkpoint_directory.mkdir(parents=True, exist_ok=True)
        rows = []
        completed_names: set[str] = set()
        for checkpoint_path in sorted(checkpoint_directory.glob("*.json")):
            row = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            rows.append(row)
            completed_names.add(str(row["image"]))
        tasks = []
        for path in predictions:
            if _strip_hash(path) in completed_names:
                continue
            task = {
                "dataset": config["dataset"], "prediction": str(path),
                "class_count": len(config["classes"]) - 1,
                "ignore_value": config.get("ignore_value"), "reference_roots": reference_roots,
                "reference_root": config.get("reference_root"), "chunk_size": args.chunk_size,
            }
            tasks.append(task)
        worker = _evaluate_camelyon_task if config["kind"] == "camelyon" else _evaluate_array_task
        started = time.monotonic()
        if tasks:
            pool_size = min(args.workers, len(tasks))
            pool_context = context.Pool(processes=pool_size)
        else:
            pool_context = None
        try:
            iterator = pool_context.imap_unordered(worker, tasks) if pool_context else ()
            for new_index, row in enumerate(iterator, start=1):
                rows.append(row)
                checkpoint_path = checkpoint_directory / f"{row['image']}.json"
                checkpoint_path.write_text(json.dumps(row), encoding="utf-8")
                index = len(completed_names) + new_index
                print(
                    f"[{config['dataset']} {index}/{len(predictions)}] {row['image']} "
                    f"{row['seconds']:.1f}s resized={row['prediction_resized_to_reference']}",
                    flush=True,
                )
        finally:
            if pool_context is not None:
                pool_context.close()
                pool_context.join()
        rows.sort(key=lambda item: item["image"])
        summary = _summarize_dataset(config, rows)
        summary["wall_seconds"] = time.monotonic() - started
        summaries.append(summary)
        dataset_json = args.output_directory / f"{config['dataset']}_segmentation_metrics.json"
        dataset_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"COMPLETED {config['dataset']}: images={len(rows)} "
            f"macro_dice={summary['pooled_target_class_macro']['dice']:.6f} "
            f"wall={summary['wall_seconds']:.1f}s",
            flush=True,
        )
    combined = {
        "evaluation_name": "zero-overlap CONCH plus VISTA-Path segmentation",
        "primary_aggregation": "macro average of exact pooled metrics across target classes",
        "metric_formulas": {
            "dice": "2TP/(2TP+FP+FN)", "iou": "TP/(TP+FP+FN)",
            "precision": "TP/(TP+FP)", "recall": "TP/(TP+FN)",
        },
        "background_macro_policy": "reserved background is reported per class but excluded from target-class macro",
        "total_wall_seconds": time.monotonic() - overall_started,
        "datasets": summaries,
    }
    (args.output_directory / "all_datasets_segmentation_metrics.json").write_text(
        json.dumps(combined, indent=2), encoding="utf-8"
    )
    _write_summary_csv(args.output_directory / "all_datasets_segmentation_metrics_summary.csv", summaries)
    _write_per_class_csv(args.output_directory / "all_datasets_per_class_metrics.csv", summaries)
    print(f"ALL DATASETS COMPLETED in {combined['total_wall_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

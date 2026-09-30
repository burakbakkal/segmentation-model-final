#!/usr/bin/env python3
"""Evaluate pooled CAMELYON17 segmentation performance at native 40x.

Both prediction and reference masks must use the official CAMELYON17 label
encoding: 0=background, 1=normal tissue, and 2=tumor. Counts are pooled over
all matched WSIs before metrics are calculated. The macro result is the
unweighted average of the pooled normal-tissue and tumor metrics; background
is part of the evaluation canvas but is not a target class.

The masks are read in level-0 chunks with OpenSlide, so a complete WSI mask is
never loaded into RAM.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import math
import multiprocessing as mp
from pathlib import Path
from typing import Any

import numpy as np
import openslide


METRIC_NAMES = ("Dice", "IoU", "Precision", "Recall")
LABEL_NAMES = {0: "background", 1: "normal tissue", 2: "tumor"}
TARGET_CLASSES = ((1, "normal tissue"), (2, "tumor"))
SUPPORTED_SUFFIXES = (".tif", ".tiff")


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predicted-masks",
        type=Path,
        required=True,
        help="Directory containing the pipeline's predicted 40x TIFF masks.",
    )
    parser.add_argument(
        "--ground-truth-masks",
        type=Path,
        required=True,
        help="Directory containing the official CAMELYON17 40x TIFF masks.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=4096,
        help="Width and height of each level-0 mask chunk (default: 4096).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of WSIs evaluated concurrently (default: 1).",
    )
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be at least 1")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    return args


def _mask_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Mask directory does not exist: {directory}")
    paths = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(f"No TIF/TIFF masks were found in {directory}")
    return paths


def _prediction_stem(path: Path) -> str:
    """Remove the optional pipeline run suffix from a prediction filename."""

    return path.stem.split("--", 1)[0]


def _ground_truth_stem(path: Path) -> str:
    stem = path.stem
    return stem[:-5] if stem.endswith("_mask") else stem


def _ground_truth_index(directory: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in _mask_files(directory):
        stem = _ground_truth_stem(path)
        if stem in index:
            raise ValueError(
                f"Multiple ground-truth masks map to slide {stem!r}: "
                f"{index[stem]} and {path}"
            )
        index[stem] = path
    return index


def _match_masks(
    predicted_directory: Path,
    ground_truth_directory: Path,
) -> list[tuple[Path, Path]]:
    predictions = _mask_files(predicted_directory)
    references = _ground_truth_index(ground_truth_directory)
    seen: dict[str, Path] = {}
    pairs: list[tuple[Path, Path]] = []
    for prediction in predictions:
        stem = _prediction_stem(prediction)
        if stem in seen:
            raise ValueError(
                f"Multiple predictions map to slide {stem!r}: "
                f"{seen[stem]} and {prediction}"
            )
        seen[stem] = prediction
        reference = references.get(stem)
        if reference is None:
            raise FileNotFoundError(
                f"No CAMELYON17 ground-truth mask matches {prediction.name}; "
                f"expected a file whose stem is {stem!r} or {stem + '_mask'!r}"
            )
        pairs.append((prediction, reference))
    return pairs


def _validate_chunk(labels: np.ndarray, *, kind: str, path: Path) -> None:
    invalid_mask = labels > max(LABEL_NAMES)
    if np.any(invalid_mask):
        invalid = np.unique(labels[invalid_mask])
        raise ValueError(
            f"{kind} mask {path} contains unsupported labels: {invalid.tolist()}; "
            "expected only 0 (background), 1 (normal tissue), and 2 (tumor)"
        )


def _evaluate_one(task: tuple[str, str, int]) -> dict[str, Any]:
    prediction_text, reference_text, chunk_size = task
    prediction_path = Path(prediction_text)
    reference_path = Path(reference_text)
    prediction = openslide.OpenSlide(str(prediction_path))
    reference = openslide.OpenSlide(str(reference_path))
    try:
        if prediction.dimensions != reference.dimensions:
            raise ValueError(
                f"40x dimension mismatch for {prediction_path.name}: "
                f"prediction={prediction.dimensions}, "
                f"ground truth={reference.dimensions}. The evaluator does not "
                "resize masks."
            )
        width, height = prediction.dimensions
        confusion = np.zeros((3, 3), dtype=np.int64)
        for y in range(0, height, chunk_size):
            read_height = min(chunk_size, height - y)
            for x in range(0, width, chunk_size):
                read_width = min(chunk_size, width - x)
                predicted = np.asarray(
                    prediction.read_region(
                        (x, y), 0, (read_width, read_height)
                    )
                )[..., 0]
                ground_truth = np.asarray(
                    reference.read_region(
                        (x, y), 0, (read_width, read_height)
                    )
                )[..., 0]
                _validate_chunk(
                    predicted,
                    kind="Prediction",
                    path=prediction_path,
                )
                _validate_chunk(
                    ground_truth,
                    kind="Ground-truth",
                    path=reference_path,
                )
                encoded = (
                    ground_truth.astype(np.int64, copy=False).ravel() * 3
                    + predicted.astype(np.int64, copy=False).ravel()
                )
                confusion += np.bincount(encoded, minlength=9).reshape(3, 3)
    finally:
        prediction.close()
        reference.close()

    return {
        "slide": _prediction_stem(prediction_path),
        "prediction": str(prediction_path),
        "ground_truth": str(reference_path),
        "width": width,
        "height": height,
        "confusion": confusion,
    }


def _divide(numerator: int, denominator: int) -> float:
    # Both requested target classes remain in the macro average even if a
    # denominator is zero.
    return float(numerator / denominator) if denominator else 0.0


def _class_result(confusion: np.ndarray, label: int) -> dict[str, int | float]:
    true_positive = int(confusion[label, label])
    false_positive = int(confusion[:, label].sum() - true_positive)
    false_negative = int(confusion[label, :].sum() - true_positive)
    return {
        "tp": true_positive,
        "fp": false_positive,
        "fn": false_negative,
        "Dice": _divide(
            2 * true_positive,
            2 * true_positive + false_positive + false_negative,
        ),
        "IoU": _divide(
            true_positive,
            true_positive + false_positive + false_negative,
        ),
        "Precision": _divide(
            true_positive,
            true_positive + false_positive,
        ),
        "Recall": _divide(
            true_positive,
            true_positive + false_negative,
        ),
    }


def _write_summary(
    path: Path,
    *,
    predicted_directory: Path,
    ground_truth_directory: Path,
    slide_count: int,
    total_pixels: int,
    macro: dict[str, float],
    tumor: dict[str, int | float],
) -> None:
    lines = [
        "CAMELYON17 40x pooled segmentation performance",
        "================================================",
        f"Predicted masks: {predicted_directory}",
        f"Ground-truth masks: {ground_truth_directory}",
        f"Evaluated slides: {slide_count}",
        f"Evaluated pixels: {total_pixels}",
        "Label encoding: 0=background, 1=normal tissue, 2=tumor",
        "Evaluation domain: complete native 40x mask canvas",
        "Background participates in pooled confusion counts but is not a "
        "target class in the macro average.",
        "Zero-denominator metric policy: 0.0",
        "",
        "Macro average across normal tissue and tumor",
        "(each class metric is calculated from dataset-pooled TP/FP/FN)",
    ]
    lines.extend(f"{metric}: {macro[metric]:.6f}" for metric in METRIC_NAMES)
    lines.extend(
        [
            "",
            "Tumor only (label 2; dataset-pooled)",
            f"TP: {int(tumor['tp'])}",
            f"FP: {int(tumor['fp'])}",
            f"FN: {int(tumor['fn'])}",
        ]
    )
    lines.extend(
        f"{metric}: {float(tumor[metric]):.6f}" for metric in METRIC_NAMES
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    try:
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _accumulate_results(
    results: Iterable[dict[str, Any]],
    confusion: np.ndarray,
    *,
    task_count: int,
) -> None:
    for index, result in enumerate(results, start=1):
        confusion += result["confusion"]
        print(
            f"[{index:03d}/{task_count}] {result['slide']} "
            f"({result['width']} x {result['height']})",
            flush=True,
        )


def main() -> int:
    args = _parse_arguments()
    predicted_directory = args.predicted_masks.expanduser().resolve()
    ground_truth_directory = args.ground_truth_masks.expanduser().resolve()
    pairs = _match_masks(predicted_directory, ground_truth_directory)
    tasks = [
        (str(prediction), str(reference), args.chunk_size)
        for prediction, reference in pairs
    ]
    confusion = np.zeros((3, 3), dtype=np.int64)

    if args.workers == 1:
        _accumulate_results(
            map(_evaluate_one, tasks),
            confusion,
            task_count=len(tasks),
        )
    else:
        context = mp.get_context("spawn")
        with context.Pool(processes=args.workers) as pool:
            _accumulate_results(
                pool.imap_unordered(_evaluate_one, tasks),
                confusion,
                task_count=len(tasks),
            )

    per_class = {
        name: _class_result(confusion, label)
        for label, name in TARGET_CLASSES
    }
    macro = {
        metric: float(
            math.fsum(float(result[metric]) for result in per_class.values())
            / len(TARGET_CLASSES)
        )
        for metric in METRIC_NAMES
    }
    tumor = per_class["tumor"]
    summary_path = (
        Path(__file__).resolve().parent
        / "performance_summaries"
        / "performance_summary.txt"
    )
    _write_summary(
        summary_path,
        predicted_directory=predicted_directory,
        ground_truth_directory=ground_truth_directory,
        slide_count=len(pairs),
        total_pixels=int(confusion.sum()),
        macro=macro,
        tumor=tumor,
    )
    print(f"\nPerformance summary written to: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

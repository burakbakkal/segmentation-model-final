#!/usr/bin/env python3
"""Evaluate pooled 19-class BCSS segmentation performance at 40x.

Predictions and references use the original BCSS label values. Ground-truth
pixels labelled 0 (outside ROI), 7 (exclude), or 15 (undetermined) are omitted
from every metric. Counts are pooled over all matched images before metrics are
calculated. The macro result is the unweighted average of the 19 pooled
per-class results; background is not a target class.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Iterable

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

METRIC_NAMES = ("Dice", "IoU", "Precision", "Recall")
IGNORED_GROUND_TRUTH_VALUES = (0, 7, 15)
TARGET_CLASSES = (
    (1, "tumor"),
    (2, "stroma"),
    (3, "lymphocytic infiltrate"),
    (4, "necrosis or debris"),
    (5, "glandular secretions"),
    (6, "blood"),
    (8, "metaplasia NOS"),
    (9, "fat"),
    (10, "plasma cells"),
    (11, "other immune infiltrate"),
    (12, "mucoid material"),
    (13, "normal acinus or duct"),
    (14, "lymphatics"),
    (16, "nerve"),
    (17, "skin adnexa"),
    (18, "blood vessel"),
    (19, "angioinvasion"),
    (20, "ductal carcinoma in situ"),
    (21, "other tissue"),
)
SUPPORTED_SUFFIXES = (".png", ".tif", ".tiff")


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--predicted-masks",
        type=Path,
        required=True,
        help="Directory containing the pipeline's predicted 40x masks.",
    )
    parser.add_argument(
        "--ground-truth-masks",
        type=Path,
        required=True,
        help="Directory containing the official BCSS 40x mask PNGs.",
    )
    parser.add_argument(
        "--chunk-rows",
        type=int,
        default=1024,
        help="Rows processed at once while accumulating confusion counts.",
    )
    args = parser.parse_args()
    if args.chunk_rows < 1:
        parser.error("--chunk-rows must be at least 1")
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
        raise FileNotFoundError(
            f"No PNG/TIF/TIFF masks were found in {directory}"
        )
    return paths


def _canonical_stem(path: Path) -> str:
    return path.stem.split("--", 1)[0]


def _reference_stems(prediction: Path) -> tuple[str, ...]:
    stem = _canonical_stem(prediction)
    candidates = [stem]
    converted = stem.replace("MPP-0.5000", "MPP-0.2500")
    if converted != stem:
        candidates.append(converted)
    return tuple(candidates)


def _reference_index(directory: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in _mask_files(directory):
        stem = _canonical_stem(path)
        if stem in index:
            raise ValueError(
                f"Multiple ground-truth masks have the same stem {stem!r}: "
                f"{index[stem]} and {path}"
            )
        index[stem] = path
    return index


def _match_reference(prediction: Path, index: dict[str, Path]) -> Path:
    for stem in _reference_stems(prediction):
        reference = index.get(stem)
        if reference is not None:
            return reference
    raise FileNotFoundError(
        f"No corresponding BCSS 40x ground-truth mask for {prediction.name}; "
        f"tried stems {_reference_stems(prediction)}"
    )


def _read_label_mask(path: Path) -> np.ndarray:
    with Image.open(path) as opened:
        labels = np.asarray(opened)
    if labels.ndim == 3:
        channels = labels[..., :3]
        if not (
            np.array_equal(channels[..., 0], channels[..., 1])
            and np.array_equal(channels[..., 0], channels[..., 2])
        ):
            raise ValueError(f"Expected a categorical mask, found RGB colors: {path}")
        labels = channels[..., 0]
    if labels.ndim != 2:
        raise ValueError(f"Expected a two-dimensional mask at {path}, got {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"Expected integer mask labels at {path}, got {labels.dtype}")
    return np.asarray(labels)


def _validate_values(
    labels: np.ndarray,
    allowed: Iterable[int],
    *,
    kind: str,
    path: Path,
) -> None:
    allowed_values = np.asarray(tuple(allowed), dtype=np.int64)
    present = np.unique(labels.astype(np.int64, copy=False))
    invalid = present[~np.isin(present, allowed_values)]
    if invalid.size:
        raise ValueError(
            f"{kind} mask {path} contains unsupported labels: {invalid.tolist()}"
        )


def _resize_prediction(prediction: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    return np.asarray(
        Image.fromarray(prediction.astype(np.uint8, copy=False)).resize(
            (width, height), Image.Resampling.NEAREST
        )
    )


def _mapping_table(*, ground_truth: bool) -> np.ndarray:
    table = np.full(256, 255, dtype=np.uint8)
    if not ground_truth:
        table[0] = 0
    for contiguous_value, (raw_value, _) in enumerate(TARGET_CLASSES, start=1):
        table[raw_value] = contiguous_value
    return table


def _accumulate_confusion(
    confusion: np.ndarray,
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    *,
    chunk_rows: int,
) -> int:
    prediction_map = _mapping_table(ground_truth=False)
    ground_truth_map = _mapping_table(ground_truth=True)
    ignored_pixels = 0
    class_count_with_background = len(TARGET_CLASSES) + 1
    for y in range(0, ground_truth.shape[0], chunk_rows):
        stop = min(y + chunk_rows, ground_truth.shape[0])
        pred = prediction_map[prediction[y:stop].astype(np.uint8, copy=False)]
        truth = ground_truth_map[ground_truth[y:stop].astype(np.uint8, copy=False)]
        valid = truth != 255
        ignored_pixels += int(valid.size - np.count_nonzero(valid))
        encoded = (
            truth[valid].astype(np.int64) * class_count_with_background
            + pred[valid].astype(np.int64)
        )
        confusion += np.bincount(
            encoded,
            minlength=class_count_with_background**2,
        ).reshape(class_count_with_background, class_count_with_background)
    return ignored_pixels


def _divide(numerator: int, denominator: int) -> float:
    # All 19 classes participate in the macro average. Undefined zero-denominator
    # metrics therefore contribute zero instead of silently dropping a class.
    return float(numerator / denominator) if denominator else 0.0


def _class_result(confusion: np.ndarray, class_value: int) -> dict[str, int | float]:
    true_positive = int(confusion[class_value, class_value])
    false_positive = int(confusion[:, class_value].sum() - true_positive)
    false_negative = int(confusion[class_value, :].sum() - true_positive)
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
    image_count: int,
    resized_count: int,
    valid_pixels: int,
    ignored_pixels: int,
    macro: dict[str, float],
    tumor: dict[str, int | float],
) -> None:
    lines = [
        "BCSS 40x pooled segmentation performance",
        "==========================================",
        f"Predicted masks: {predicted_directory}",
        f"Ground-truth masks: {ground_truth_directory}",
        f"Evaluated images: {image_count}",
        f"Predictions resized with nearest-neighbor interpolation: {resized_count}",
        f"Evaluated ground-truth pixels: {valid_pixels}",
        f"Ignored ground-truth pixels: {ignored_pixels}",
        "Ignored ground-truth labels: 0 (outside ROI), 7 (exclude), "
        "15 (undetermined)",
        "Prediction encoding: original BCSS values 1-6, 8-14, 16-21; "
        "0 is background",
        "Zero-denominator metric policy: 0.0",
        "",
        "Macro average across all 19 target classes",
        "(each class metric is calculated from dataset-pooled TP/FP/FN)",
    ]
    lines.extend(f"{metric}: {macro[metric]:.6f}" for metric in METRIC_NAMES)
    lines.extend(
        [
            "",
            "Tumor only (raw BCSS label 1; dataset-pooled)",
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


def main() -> int:
    args = _parse_arguments()
    predicted_directory = args.predicted_masks.expanduser().resolve()
    ground_truth_directory = args.ground_truth_masks.expanduser().resolve()
    predictions = _mask_files(predicted_directory)
    references = _reference_index(ground_truth_directory)
    allowed_predictions = (0, *(value for value, _ in TARGET_CLASSES))
    allowed_ground_truth = (*IGNORED_GROUND_TRUTH_VALUES, *(value for value, _ in TARGET_CLASSES))
    confusion = np.zeros((len(TARGET_CLASSES) + 1, len(TARGET_CLASSES) + 1), dtype=np.int64)
    resized_count = 0
    ignored_pixels = 0

    for index, prediction_path in enumerate(predictions, start=1):
        reference_path = _match_reference(prediction_path, references)
        prediction = _read_label_mask(prediction_path)
        ground_truth = _read_label_mask(reference_path)
        _validate_values(
            prediction,
            allowed_predictions,
            kind="Prediction",
            path=prediction_path,
        )
        _validate_values(
            ground_truth,
            allowed_ground_truth,
            kind="Ground-truth",
            path=reference_path,
        )
        resized = prediction.shape != ground_truth.shape
        if resized:
            prediction = _resize_prediction(prediction, ground_truth.shape)
            resized_count += 1
        ignored_pixels += _accumulate_confusion(
            confusion,
            prediction,
            ground_truth,
            chunk_rows=args.chunk_rows,
        )
        print(
            f"[{index:03d}/{len(predictions)}] {prediction_path.name} -> "
            f"{reference_path.name}{' (resized)' if resized else ''}",
            flush=True,
        )

    per_class = {
        name: _class_result(confusion, contiguous_value)
        for contiguous_value, (_, name) in enumerate(TARGET_CLASSES, start=1)
    }
    macro = {
        metric: float(
            math.fsum(float(result[metric]) for result in per_class.values())
            / len(TARGET_CLASSES)
        )
        for metric in METRIC_NAMES
    }
    tumor = per_class["tumor"]
    valid_pixels = int(confusion.sum())
    summary_path = Path(__file__).resolve().parent / "performance_summaries/performance_summary.txt"
    _write_summary(
        summary_path,
        predicted_directory=predicted_directory,
        ground_truth_directory=ground_truth_directory,
        image_count=len(predictions),
        resized_count=resized_count,
        valid_pixels=valid_pixels,
        ignored_pixels=ignored_pixels,
        macro=macro,
        tumor=tumor,
    )
    print(f"\nPerformance summary written to: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

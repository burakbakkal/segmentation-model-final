"""Patch and pixel-level multiclass metrics with ignored pixels."""

from __future__ import annotations

from typing import Any

import numpy as np


def multiclass_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    class_count: int,
    ignore_index: int = -1,
) -> dict[str, Any]:
    """Compute accuracy plus per-class and macro Dice/IoU/precision/recall."""
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target must have identical shape")
    valid = target != ignore_index
    per_class = []
    for class_index in range(class_count):
        pred = (prediction == class_index) & valid
        truth = (target == class_index) & valid
        intersection = int((pred & truth).sum())
        pred_count = int(pred.sum())
        truth_count = int(truth.sum())
        union = int((pred | truth).sum())
        dice = (2 * intersection / (pred_count + truth_count)) if pred_count + truth_count else 1.0
        iou = (intersection / union) if union else 1.0
        precision = (intersection / pred_count) if pred_count else float(truth_count == 0)
        recall = (intersection / truth_count) if truth_count else float(pred_count == 0)
        per_class.append(
            {"class_index": class_index, "dice": dice, "iou": iou, "precision": precision, "recall": recall}
        )
    return {
        "valid_pixels": int(valid.sum()),
        "accuracy": float((prediction[valid] == target[valid]).mean()) if valid.any() else 0.0,
        "macro_dice": float(np.mean([item["dice"] for item in per_class])),
        "macro_iou": float(np.mean([item["iou"] for item in per_class])),
        "per_class": per_class,
    }

#!/usr/bin/env python3
import json
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path("/tmp/bcss_vistapath_current_official_20x_19class_spaces_nobbox_20260922")
PRED_DIR = ROOT / "official_20x"
GT_DIR = Path("/tmp/datasets/BCSS/raw/bcss_0p5mpp/masks")

CLASSES = [
    (1, 1, "tumor"),
    (2, 2, "stroma"),
    (3, 3, "lymphocytic infiltrate"),
    (4, 4, "necrosis or debris"),
    (5, 5, "glandular secretions"),
    (6, 6, "blood"),
    (8, 7, "metaplasia NOS"),
    (9, 8, "fat"),
    (10, 9, "plasma cells"),
    (11, 10, "other immune infiltrate"),
    (12, 11, "mucoid material"),
    (13, 12, "normal acinus or duct"),
    (14, 13, "lymphatics"),
    (16, 14, "nerve"),
    (17, 15, "skin adnexa"),
    (18, 16, "blood vessel"),
    (19, 17, "angioinvasion"),
    (20, 18, "dcis"),
    (21, 19, "other tissue"),
]
IGNORED_GT_LABELS = (0, 7, 15)


def metric(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def main() -> None:
    gt_paths = sorted(GT_DIR.glob("*.png"))
    pred_paths = sorted(PRED_DIR.glob("*.png"))
    pred_by_name = {p.name: p for p in pred_paths}
    missing = [p.name for p in gt_paths if p.name not in pred_by_name]
    extras = sorted(set(pred_by_name) - {p.name for p in gt_paths})
    if missing or extras or len(gt_paths) != 151:
        raise RuntimeError(
            f"Pairing failure: gt={len(gt_paths)} pred={len(pred_paths)} "
            f"missing={missing[:5]} extras={extras[:5]}"
        )

    remap = np.zeros(256, dtype=np.uint8)
    for gt_label, pred_label, _ in CLASSES:
        remap[gt_label] = pred_label

    confusion = np.zeros((20, 20), dtype=np.int64)
    ignored_pixels = 0
    valid_pixels = 0
    for index, gt_path in enumerate(gt_paths, start=1):
        gt = np.asarray(Image.open(gt_path), dtype=np.uint8)
        pred = np.asarray(Image.open(pred_by_name[gt_path.name]), dtype=np.uint8)
        if gt.shape != pred.shape:
            raise RuntimeError(f"Shape mismatch for {gt_path.name}: gt={gt.shape}, pred={pred.shape}")
        if pred.max(initial=0) > 19:
            raise RuntimeError(f"Unexpected prediction label in {gt_path.name}: max={pred.max()}")

        valid = ~np.isin(gt, IGNORED_GT_LABELS)
        ignored_pixels += int((~valid).sum())
        valid_pixels += int(valid.sum())
        gt_mapped = remap[gt]
        if np.any(gt_mapped[valid] == 0):
            unexpected = np.unique(gt[valid][gt_mapped[valid] == 0]).tolist()
            raise RuntimeError(f"Unmapped valid GT labels in {gt_path.name}: {unexpected}")

        pair_ids = gt_mapped[valid].astype(np.int64) * 20 + pred[valid].astype(np.int64)
        confusion += np.bincount(pair_ids, minlength=400).reshape(20, 20)
        if index % 25 == 0 or index == len(gt_paths):
            print(f"Evaluated {index}/{len(gt_paths)}")

    per_class = []
    for gt_label, pred_label, name in CLASSES:
        tp = int(confusion[pred_label, pred_label])
        fn = int(confusion[pred_label, :].sum() - tp)
        fp = int(confusion[:, pred_label].sum() - tp)
        row = {
            "name": name,
            "ground_truth_label": gt_label,
            "prediction_label": pred_label,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "ground_truth_pixels": tp + fn,
            "predicted_pixels": tp + fp,
            "dice": metric(2 * tp, 2 * tp + fp + fn),
            "iou": metric(tp, tp + fp + fn),
            "precision": metric(tp, tp + fp),
            "recall": metric(tp, tp + fn),
        }
        per_class.append(row)

    metric_names = ("dice", "iou", "precision", "recall")
    pooled_macro = {
        name: float(np.mean([row[name] for row in per_class])) for name in metric_names
    }
    tumor = {key: value for key, value in per_class[0].items()}
    result = {
        "aggregation": "pooled confusion counts across all images, then per-class metrics; macro is the unweighted mean across 19 target classes",
        "images": len(gt_paths),
        "ignored_ground_truth_labels": list(IGNORED_GT_LABELS),
        "ignored_pixels": ignored_pixels,
        "valid_evaluation_pixels": valid_pixels,
        "classes": per_class,
        "pooled_macro_19_classes": pooled_macro,
        "pooled_tumor": tumor,
        "confusion_matrix_rows_gt_columns_pred_labels_0_to_19": confusion.tolist(),
    }
    out_path = ROOT / "pooled_evaluation_19class_ignore_0_7_15.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"pooled_macro_19_classes": pooled_macro, "pooled_tumor": tumor}, indent=2))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

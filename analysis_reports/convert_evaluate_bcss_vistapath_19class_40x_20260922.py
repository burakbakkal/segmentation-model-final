#!/usr/bin/env python3
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path("/tmp/bcss_vistapath_current_official_20x_19class_spaces_nobbox_20260922")
PRED_20_DIR = ROOT / "official_20x"
PRED_40_DIR = ROOT / "official_40x_nearest_from_20x"
GT_40_DIR = Path("/tmp/datasets/BCSS/raw/bcss_0p25mpp/masks")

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


def paired_40x_name(name_20x: str) -> str:
    suffix = "MPP-0.5000.png"
    if not name_20x.endswith(suffix):
        raise RuntimeError(f"Unexpected 20x filename: {name_20x}")
    return name_20x[: -len(suffix)] + "MPP-0.2500.png"


def main() -> None:
    pred_20_paths = sorted(PRED_20_DIR.glob("*.png"))
    gt_40_paths = sorted(GT_40_DIR.glob("*.png"))
    if len(pred_20_paths) != 151 or len(gt_40_paths) != 151:
        raise RuntimeError(
            f"Expected 151 masks at each resolution, got pred20={len(pred_20_paths)} "
            f"and gt40={len(gt_40_paths)}"
        )

    gt_by_name = {p.name: p for p in gt_40_paths}
    pairs = []
    for pred_20_path in pred_20_paths:
        name_40x = paired_40x_name(pred_20_path.name)
        if name_40x not in gt_by_name:
            raise RuntimeError(f"No paired 40x ground truth for {pred_20_path.name}")
        pairs.append((pred_20_path, gt_by_name[name_40x]))

    PRED_40_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(PRED_40_DIR.glob("*.png"))
    if existing:
        raise RuntimeError(
            f"Refusing to overwrite {len(existing)} existing 40x predictions in {PRED_40_DIR}"
        )

    conversion_started = time.perf_counter()
    conversion_manifest = []
    for index, (pred_20_path, gt_40_path) in enumerate(pairs, start=1):
        with Image.open(pred_20_path) as pred_20_image, Image.open(gt_40_path) as gt_40_image:
            source_size = pred_20_image.size
            target_size = gt_40_image.size
            pred_40_image = pred_20_image.resize(target_size, resample=Image.Resampling.NEAREST)
            pred_40_path = PRED_40_DIR / gt_40_path.name
            pred_40_image.save(pred_40_path)

        conversion_manifest.append(
            {
                "source_prediction": str(pred_20_path),
                "output_prediction": str(pred_40_path),
                "paired_ground_truth": str(gt_40_path),
                "source_width": source_size[0],
                "source_height": source_size[1],
                "target_width": target_size[0],
                "target_height": target_size[1],
                "scale_x": target_size[0] / source_size[0],
                "scale_y": target_size[1] / source_size[1],
                "interpolation": "nearest-neighbour",
            }
        )
        if index % 25 == 0 or index == len(pairs):
            print(f"Converted {index}/{len(pairs)}")

    conversion_seconds = time.perf_counter() - conversion_started
    (ROOT / "conversion_20x_to_40x_nearest_manifest.json").write_text(
        json.dumps(
            {
                "images": len(conversion_manifest),
                "conversion_seconds": conversion_seconds,
                "items": conversion_manifest,
            },
            indent=2,
        )
        + "\n"
    )

    remap = np.zeros(256, dtype=np.uint8)
    for gt_label, pred_label, _ in CLASSES:
        remap[gt_label] = pred_label

    confusion = np.zeros((20, 20), dtype=np.int64)
    ignored_pixels = 0
    valid_pixels = 0
    evaluation_started = time.perf_counter()
    for index, (_, gt_40_path) in enumerate(pairs, start=1):
        pred_40_path = PRED_40_DIR / gt_40_path.name
        gt = np.asarray(Image.open(gt_40_path), dtype=np.uint8)
        pred = np.asarray(Image.open(pred_40_path), dtype=np.uint8)
        if gt.shape != pred.shape:
            raise RuntimeError(f"Shape mismatch for {gt_40_path.name}: gt={gt.shape}, pred={pred.shape}")
        if pred.max(initial=0) > 19:
            raise RuntimeError(f"Unexpected prediction label in {pred_40_path.name}: max={pred.max()}")

        valid = ~np.isin(gt, IGNORED_GT_LABELS)
        ignored_pixels += int((~valid).sum())
        valid_pixels += int(valid.sum())
        gt_mapped = remap[gt]
        if np.any(gt_mapped[valid] == 0):
            unexpected = np.unique(gt[valid][gt_mapped[valid] == 0]).tolist()
            raise RuntimeError(f"Unmapped valid GT labels in {gt_40_path.name}: {unexpected}")

        pair_ids = gt_mapped[valid].astype(np.int64) * 20 + pred[valid].astype(np.int64)
        confusion += np.bincount(pair_ids, minlength=400).reshape(20, 20)
        if index % 25 == 0 or index == len(pairs):
            print(f"Evaluated {index}/{len(pairs)}")

    evaluation_seconds = time.perf_counter() - evaluation_started
    per_class = []
    for gt_label, pred_label, name in CLASSES:
        tp = int(confusion[pred_label, pred_label])
        fn = int(confusion[pred_label, :].sum() - tp)
        fp = int(confusion[:, pred_label].sum() - tp)
        per_class.append(
            {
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
        )

    metric_names = ("dice", "iou", "precision", "recall")
    pooled_macro = {
        name: float(np.mean([row[name] for row in per_class])) for name in metric_names
    }
    result = {
        "aggregation": "pooled confusion counts across all images, then per-class metrics; macro is the unweighted mean across 19 target classes",
        "conversion": "20x predictions resized directly to each paired official 40x ground-truth mask dimensions with nearest-neighbour interpolation",
        "images": len(pairs),
        "ignored_ground_truth_labels": list(IGNORED_GT_LABELS),
        "ignored_pixels": ignored_pixels,
        "valid_evaluation_pixels": valid_pixels,
        "conversion_seconds": conversion_seconds,
        "evaluation_seconds": evaluation_seconds,
        "classes": per_class,
        "pooled_macro_19_classes": pooled_macro,
        "pooled_tumor": dict(per_class[0]),
        "confusion_matrix_rows_gt_columns_pred_labels_0_to_19": confusion.tolist(),
    }
    out_path = ROOT / "pooled_evaluation_40x_nearest_19class_ignore_0_7_15.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"pooled_macro_19_classes": pooled_macro, "pooled_tumor": per_class[0]}, indent=2))
    print(f"Conversion seconds: {conversion_seconds:.3f}")
    print(f"Evaluation seconds: {evaluation_seconds:.3f}")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()

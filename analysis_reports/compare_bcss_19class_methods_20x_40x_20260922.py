#!/usr/bin/env python3
"""Like-for-like pooled 20x/native-high-resolution comparison for BCSS methods."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import tifffile


GT20 = Path("/tmp/datasets/BCSS/raw/bcss_0p5mpp/masks")
GT40 = Path("/tmp/datasets/BCSS/raw/bcss_0p25mpp/masks")
METHODS = {
    "CONCH only": {
        "root": Path("/tmp/bcss_conch_only_19class_20x_224px_zero_overlap_20260922/predicted_masks_20x"),
        "suffix": ".tif",
        "prediction_labels": "original",
    },
    "VISTA-Path only": {
        "root": Path("/tmp/bcss_vistapath_current_official_20x_19class_spaces_nobbox_20260922/official_20x"),
        "suffix": ".png",
        "prediction_labels": "compact",
    },
    "CONCH + VISTA-Path": {
        "root": Path("/tmp/bcss_hybrid_current_19class_rule_dn3_or_tumor10_cap25_20260922/20x_224px_0px_overlap/segmentation_pipeline_outputs/tif_masks_20x"),
        "suffix": ".tif",
        "prediction_labels": "original",
    },
}
CLASSES = (
    (1, "tumor"), (2, "stroma"), (3, "lymphocytic infiltrate"),
    (4, "necrosis or debris"), (5, "glandular secretions"), (6, "blood"),
    (8, "metaplasia NOS"), (9, "fat"), (10, "plasma cells"),
    (11, "other immune infiltrate"), (12, "mucoid material"),
    (13, "normal acinus or duct"), (14, "lymphatics"), (16, "nerve"),
    (17, "skin adnexa"), (18, "blood vessel"), (19, "angioinvasion"),
    (20, "dcis"), (21, "other tissue"),
)
IGNORED = (0, 7, 15)
REMAP = np.zeros(256, dtype=np.uint8)
for compact, (original, _) in enumerate(CLASSES, 1):
    REMAP[original] = compact


def load_prediction(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".tif", ".tiff"}:
        return np.asarray(tifffile.imread(path), dtype=np.uint8)
    return np.asarray(Image.open(path), dtype=np.uint8)


def resize_nearest(array: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(
        Image.fromarray(array, mode="L").resize(size, Image.Resampling.NEAREST),
        dtype=np.uint8,
    )


def add(counts: np.ndarray, gt_original: np.ndarray, pred_compact: np.ndarray) -> int:
    valid = ~np.isin(gt_original, np.asarray(IGNORED, dtype=np.uint8))
    gt = REMAP[gt_original[valid]]
    pred = pred_compact[valid]
    if np.any(gt == 0):
        raise RuntimeError("Unmapped valid ground-truth label")
    for cls in range(1, 20):
        gp, pp = gt == cls, pred == cls
        counts[cls - 1, 0] += np.count_nonzero(gp & pp)
        counts[cls - 1, 1] += np.count_nonzero(~gp & pp)
        counts[cls - 1, 2] += np.count_nonzero(gp & ~pp)
    return int(valid.sum())


def summarize(counts: np.ndarray, valid: int) -> dict:
    rows = []
    for compact, ((original, name), (tp, fp, fn)) in enumerate(zip(CLASSES, counts, strict=True), 1):
        tp, fp, fn = int(tp), int(fp), int(fn)
        rows.append({
            "compact_label": compact, "original_label": original, "class_name": name,
            "tp": tp, "fp": fp, "fn": fn, "ground_truth_pixels": tp + fn,
            "dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
            "iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
        })
    keys = ("dice", "iou", "precision", "recall")
    return {
        "valid_pixels": valid,
        "macro_all_19_classes": {k: float(np.mean([r[k] for r in rows])) for k in keys},
        "tumor_only": rows[0],
        "per_class": rows,
    }


def main() -> None:
    output = {
        "aggregation": "pooled pixel confusion counts; unweighted macro over all 19 requested classes",
        "ignored_ground_truth_labels": list(IGNORED),
        "40x_policy": "nearest-neighbor resize each categorical 20x prediction directly to the exact paired official high-resolution BCSS ground-truth dimensions",
        "methods": {},
    }
    gt20_paths = sorted(GT20.glob("*.png"))
    if len(gt20_paths) != 151:
        raise RuntimeError(f"Expected 151 ground truths, got {len(gt20_paths)}")
    for method, config in METHODS.items():
        c20 = np.zeros((19, 3), dtype=np.int64)
        c40 = np.zeros_like(c20)
        v20 = v40 = 0
        for index, gt20_path in enumerate(gt20_paths, 1):
            stem20 = gt20_path.stem
            pred_path = config["root"] / (stem20 + config["suffix"])
            gt40_path = GT40 / (stem20.replace("MPP-0.5000", "MPP-0.2500") + ".png")
            pred20 = load_prediction(pred_path)
            if config["prediction_labels"] == "original":
                pred20 = REMAP[pred20]
            gt20 = np.asarray(Image.open(gt20_path), dtype=np.uint8)
            gt40 = np.asarray(Image.open(gt40_path), dtype=np.uint8)
            if pred20.shape != gt20.shape:
                raise RuntimeError(f"{method} shape mismatch for {stem20}")
            pred40 = resize_nearest(pred20, (gt40.shape[1], gt40.shape[0]))
            v20 += add(c20, gt20, pred20)
            v40 += add(c40, gt40, pred40)
            if index % 50 == 0 or index == 151:
                print(f"{method}: {index}/151", flush=True)
        output["methods"][method] = {
            "20x": summarize(c20, v20),
            "40x": summarize(c40, v40),
        }
    target = Path("/tmp/bcss_19class_three_method_comparison_20x_40x_20260922.json")
    target.write_text(json.dumps(output, indent=2) + "\n")
    concise = {
        method: {
            resolution: {"macro": result["macro_all_19_classes"], "tumor": result["tumor_only"]}
            for resolution, result in resolutions.items()
        }
        for method, resolutions in output["methods"].items()
    }
    print(json.dumps(concise, indent=2))
    print(target)


if __name__ == "__main__":
    main()

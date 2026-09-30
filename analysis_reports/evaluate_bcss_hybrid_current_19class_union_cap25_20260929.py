#!/usr/bin/env python3
"""Evaluate the 2026-09-29 four-rule BCSS hybrid run at 20x and 40x."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


ROOT = Path(
    "/tmp/bcss_hybrid_current_19class_union_dn5_attn09770_"
    "ent01057_tumor00001_cap25_context1024_20260929"
)
OUTPUT = ROOT / "20x_224px_0px_overlap" / "segmentation_pipeline_outputs"
PRED20 = OUTPUT / "png_masks_20x"
H5_ROOT = OUTPUT / "h5_files_per_wsi"
TIMING_ROOT = OUTPUT / "timings_per_parent"
GT20 = Path("/tmp/datasets/BCSS/raw/bcss_0p5mpp/masks")
GT40 = Path("/tmp/datasets/BCSS/raw/bcss_0p25mpp/masks")

CLASSES = (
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
    (20, "dcis"),
    (21, "other tissue"),
)
IGNORED = (0, 7, 15)


def read_png(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image, dtype=np.uint8, copy=True)


def resize_nearest(array: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.asarray(
        Image.fromarray(array, mode="L").resize(size, Image.Resampling.NEAREST),
        dtype=np.uint8,
    )


def add_counts(counts: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> int:
    valid = ~np.isin(gt, np.asarray(IGNORED, dtype=np.uint8))
    g, p = gt[valid], pred[valid]
    for row, (label, _) in enumerate(CLASSES):
        gp, pp = g == label, p == label
        counts[row, 0] += np.count_nonzero(gp & pp)
        counts[row, 1] += np.count_nonzero(~gp & pp)
        counts[row, 2] += np.count_nonzero(gp & ~pp)
    return int(valid.sum())


def metric(tp: int, fp: int, fn: int) -> dict[str, float]:
    return {
        "dice": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


def summarize(counts: np.ndarray, valid_pixels: int) -> dict:
    rows = []
    for (label, name), (tp, fp, fn) in zip(CLASSES, counts, strict=True):
        tp, fp, fn = int(tp), int(fp), int(fn)
        rows.append(
            {
                "class_id": label,
                "class_name": name,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "ground_truth_pixels": tp + fn,
                "predicted_pixels": tp + fp,
                **metric(tp, fp, fn),
            }
        )
    keys = ("dice", "iou", "precision", "recall")
    return {
        "valid_evaluated_pixels": valid_pixels,
        "macro_all_19_target_classes": {
            key: float(np.mean([row[key] for row in rows])) for key in keys
        },
        "macro_gt_present_classes": {
            key: float(np.mean([row[key] for row in rows if row["ground_truth_pixels"]]))
            for key in keys
        },
        "tumor_only": rows[0],
        "per_class": rows,
    }


def timing_summary() -> dict:
    records = []
    for path in sorted(TIMING_ROOT.glob("*.json")):
        if path.name.lower() != "readme.json":
            records.append(json.loads(path.read_text()))
    keys = (
        "total_processing_seconds",
        "tissue_detection_seconds",
        "tiling_seconds",
        "encoding_seconds",
        "coarse_segmentation_seconds",
        "fine_segmentation_seconds",
        "mask_generation_seconds",
        "output_writing_seconds",
    )
    result = {"images": len(records)}
    for key in keys:
        values = np.asarray(
            [float(row[key]) for row in records if row.get(key) is not None],
            dtype=np.float64,
        )
        if values.size:
            result[key] = {
                "mean": float(values.mean()),
                "median": float(np.median(values)),
                "sum": float(values.sum()),
            }
    return result


def routing_summary() -> dict:
    routed, retained, fine = [], [], []
    all_prompts = True
    names_expected = [name for _, name in CLASSES]
    for path in sorted(H5_ROOT.glob("*.h5")):
        with h5py.File(path, "r") as handle:
            retained.append(int(len(handle["coords"])))
            indices = np.asarray(handle["indices_of_all_routed_patches"])
            routed.append(int(len(indices)))
            fine.append(int(len(handle["indices_of_fine_segmented_patches"])))
            names = [
                item.decode() if isinstance(item, bytes) else str(item)
                for item in handle["target_classes_names"][:]
            ]
            all_prompts &= names == names_expected
            candidate_names = handle["names_of_fine_segmented_classes_per_patch"][:]
            for index in indices:
                text = candidate_names[int(index)]
                if isinstance(text, bytes):
                    text = text.decode()
                try:
                    decoded = json.loads(str(text))
                except json.JSONDecodeError:
                    all_prompts = False
                    continue
                all_prompts &= decoded == names_expected
    values = np.asarray(routed, dtype=np.int64)
    return {
        "images": len(routed),
        "retained_patches_total": int(sum(retained)),
        "routed_patches_total": int(values.sum()),
        "fine_segmented_patches_total": int(sum(fine)),
        "routed_patches_mean": float(values.mean()),
        "routed_patches_median": float(np.median(values)),
        "routed_patches_min": int(values.min()),
        "routed_patches_max": int(values.max()),
        "images_reaching_cap_25": int(np.count_nonzero(values == 25)),
        "every_routed_patch_has_all_19_prompts": bool(all_prompts),
    }


def main() -> None:
    counts20 = np.zeros((len(CLASSES), 3), dtype=np.int64)
    counts40 = np.zeros_like(counts20)
    valid20 = valid40 = 0
    predictions = sorted(PRED20.glob("*.png"))
    if len(predictions) != 151:
        raise RuntimeError(f"Expected 151 predictions, found {len(predictions)}")

    for index, pred_path in enumerate(predictions, 1):
        name20 = pred_path.name
        name40 = name20.replace("MPP-0.5000", "MPP-0.2500")
        pred20 = read_png(pred_path)
        gt20 = read_png(GT20 / name20)
        gt40 = read_png(GT40 / name40)
        if pred20.shape != gt20.shape:
            raise RuntimeError(f"20x mismatch: {name20}: {pred20.shape}, {gt20.shape}")

        pred40 = resize_nearest(pred20, (gt40.shape[1], gt40.shape[0]))
        valid20 += add_counts(counts20, gt20, pred20)
        valid40 += add_counts(counts40, gt40, pred40)
        if index % 25 == 0 or index == 151:
            print(f"evaluated {index}/151", flush=True)

    report = {
        "method": "CONCH + current VISTA-Path",
        "dataset": "official BCSS",
        "selection_rule": (
            "disagreeing neighbors >= 5 OR normalized attention entropy <= 0.9770 "
            "OR normalized softmax entropy >= 0.1057 OR tumor softmax probability "
            ">= 0.0001; overall maximum 25 patches per image"
        ),
        "vistapath": {
            "execution_mode": "batched-official",
            "bounding_boxes": False,
            "prompts_per_routed_crop": 19,
            "context_pixels_at_20x": 1024,
            "crop_write_policy": "full 1024x1024 categorical result",
            "threshold": "official adaptive Otsu per class per crop",
            "merge": "official largest-mask-first; smaller masks overwrite larger masks",
            "empty_pixels": "official background label 0",
        },
        "ignored_ground_truth_labels": list(IGNORED),
        "routing": routing_summary(),
        "timings": timing_summary(),
        "evaluations": {
            "20x_inference_evaluated_at_20x": summarize(counts20, valid20),
            "20x_inference_nearest_resized_to_exact_40x_gt_dimensions": summarize(
                counts40, valid40
            ),
        },
        "40x_alignment": (
            "Each complete 20x categorical prediction was nearest-neighbor resized "
            "directly to the dimensions of its paired official high-resolution BCSS mask."
        ),
    }
    target = ROOT / "pooled_evaluation_20x_and_40x.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                name: {
                    "macro": value["macro_all_19_target_classes"],
                    "tumor": value["tumor_only"],
                }
                for name, value in report["evaluations"].items()
            },
            indent=2,
        )
    )
    print(json.dumps({"routing": report["routing"], "timings": report["timings"]}, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pooled 20x/40x evaluation for BCSS VISTA-Path-only 224px inference."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

import compare_bcss_19class_methods_20x_40x_20260922 as common


ROOT = Path(
    "/tmp/bcss_vistapath_current_official_20x_224_nooverlap_"
    "19class_spaces_nobbox_20260929"
)
PRED20 = ROOT / "official_20x"


def read_png(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image, dtype=np.uint8, copy=True)


def main() -> None:
    gt20_paths = sorted(common.GT20.glob("*.png"))
    pred_paths = sorted(PRED20.glob("*.png"))
    if len(gt20_paths) != 151 or len(pred_paths) != 151:
        raise RuntimeError(
            f"Expected 151 masks at each side, got gt={len(gt20_paths)} "
            f"pred={len(pred_paths)}"
        )

    pred_by_name = {path.name: path for path in pred_paths}
    counts20 = np.zeros((19, 3), dtype=np.int64)
    counts40 = np.zeros_like(counts20)
    valid20 = valid40 = 0

    for index, gt20_path in enumerate(gt20_paths, 1):
        pred_path = pred_by_name.get(gt20_path.name)
        if pred_path is None:
            raise RuntimeError(f"Missing prediction for {gt20_path.name}")
        gt40_path = common.GT40 / (
            gt20_path.stem.replace("MPP-0.5000", "MPP-0.2500") + ".png"
        )
        pred20 = read_png(pred_path)
        gt20 = read_png(gt20_path)
        gt40 = read_png(gt40_path)
        if pred20.shape != gt20.shape:
            raise RuntimeError(
                f"Shape mismatch for {gt20_path.name}: "
                f"prediction={pred20.shape}, ground_truth={gt20.shape}"
            )
        if pred20.max(initial=0) > 19:
            raise RuntimeError(
                f"Unexpected compact prediction label for {pred_path}: {pred20.max()}"
            )

        pred40 = common.resize_nearest(pred20, (gt40.shape[1], gt40.shape[0]))
        valid20 += common.add(counts20, gt20, pred20)
        valid40 += common.add(counts40, gt40, pred40)
        if index % 25 == 0 or index == 151:
            print(f"evaluated {index}/151", flush=True)

    report = {
        "method": "current official VISTA-Path only",
        "dataset": "official BCSS",
        "inference": {
            "magnification": "20x (0.5 MPP)",
            "crop_size": 224,
            "overlap": 0,
            "bounding_boxes": False,
            "class_prompts": [name for _, name in common.CLASSES],
            "class_count": 19,
            "checkpoint": "/tmp/vistapath_current_checkpoints/pytorch_model.bin",
            "official_inference_script": True,
            "wall_seconds_four_gpus": int((ROOT / "wall_seconds.txt").read_text()),
        },
        "aggregation": (
            "pooled pixel confusion counts; unweighted macro over all 19 target classes"
        ),
        "ignored_ground_truth_labels": list(common.IGNORED),
        "40x_policy": (
            "nearest-neighbor resize each categorical 20x prediction directly to the "
            "exact paired official high-resolution BCSS ground-truth dimensions"
        ),
        "evaluations": {
            "20x_inference_evaluated_at_20x": common.summarize(counts20, valid20),
            "20x_inference_nearest_resized_to_exact_40x_gt_dimensions": common.summarize(
                counts40, valid40
            ),
        },
    }
    target = ROOT / "pooled_evaluation_20x_and_40x_19class_ignore_0_7_15.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                name: {
                    "macro": value["macro_all_19_classes"],
                    "tumor": value["tumor_only"],
                }
                for name, value in report["evaluations"].items()
            },
            indent=2,
        )
    )
    print(target)


if __name__ == "__main__":
    main()

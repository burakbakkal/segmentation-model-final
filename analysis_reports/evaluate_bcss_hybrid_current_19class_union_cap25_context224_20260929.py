#!/usr/bin/env python3
"""Evaluate the direct-224 variant of the 2026-09-29 BCSS hybrid run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import evaluate_bcss_hybrid_current_19class_union_cap25_20260929 as common


ROOT = Path(
    "/tmp/bcss_hybrid_current_19class_union_dn5_attn09770_"
    "ent01057_tumor00001_cap25_context224_20260929"
)
OUTPUT = ROOT / "20x_224px_0px_overlap" / "segmentation_pipeline_outputs"


def configure_common_paths() -> None:
    common.ROOT = ROOT
    common.OUTPUT = OUTPUT
    common.PRED20 = OUTPUT / "png_masks_20x"
    common.H5_ROOT = OUTPUT / "h5_files_per_wsi"
    common.TIMING_ROOT = OUTPUT / "timings_per_parent"


def main() -> None:
    configure_common_paths()
    counts20 = np.zeros((len(common.CLASSES), 3), dtype=np.int64)
    counts40 = np.zeros_like(counts20)
    valid20 = valid40 = 0
    predictions = sorted(common.PRED20.glob("*.png"))
    if len(predictions) != 151:
        raise RuntimeError(f"Expected 151 predictions, found {len(predictions)}")

    for index, pred_path in enumerate(predictions, 1):
        name20 = pred_path.name
        name40 = name20.replace("MPP-0.5000", "MPP-0.2500")
        pred20 = common.read_png(pred_path)
        gt20 = common.read_png(common.GT20 / name20)
        gt40 = common.read_png(common.GT40 / name40)
        if pred20.shape != gt20.shape:
            raise RuntimeError(f"20x mismatch: {name20}: {pred20.shape}, {gt20.shape}")

        pred40 = common.resize_nearest(pred20, (gt40.shape[1], gt40.shape[0]))
        valid20 += common.add_counts(counts20, gt20, pred20)
        valid40 += common.add_counts(counts40, gt40, pred40)
        if index % 25 == 0 or index == 151:
            print(f"evaluated {index}/151", flush=True)

    report = {
        "method": "CONCH + current VISTA-Path, direct 224x224 routed patches",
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
            "context_pixels_at_20x": 224,
            "crop_write_policy": "full 224x224 categorical result",
            "threshold": "official adaptive Otsu per class per crop",
            "merge": "official largest-mask-first; smaller masks overwrite larger masks",
            "empty_pixels": "official background label 0",
        },
        "ignored_ground_truth_labels": list(common.IGNORED),
        "routing": common.routing_summary(),
        "timings": common.timing_summary(),
        "evaluations": {
            "20x_inference_evaluated_at_20x": common.summarize(counts20, valid20),
            "20x_inference_nearest_resized_to_exact_40x_gt_dimensions": common.summarize(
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

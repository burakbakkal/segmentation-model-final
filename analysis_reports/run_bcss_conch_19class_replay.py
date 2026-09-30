#!/usr/bin/env python3
"""Re-score saved 20x BCSS CONCH embeddings with the official 19-class ontology.

This script does not mutate the source experiment.  It encodes a new ordered
CONCH prompt set once, applies it to the already-computed normalized image
embeddings, writes new categorical masks/HDF5 files, and computes pooled
one-vs-rest metrics while excluding BCSS labels 0, 7 and 15 pixel-for-pixel.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import tifffile
import torch

from SegmentationModel.common.models.similarity import (
    FrozenConchService,
    target_probabilities_from_cosines,
)
from SegmentationModel.inference.targets import STANDARD_CONCH_TEMPLATES


CLASS_ITEMS = (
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
IGNORED_GT_LABELS = (0, 7, 15)


def prompt_payload() -> dict:
    return {
        "classnames": {
            name: {"aliases": [name]} for _, name in CLASS_ITEMS
        },
        "templates": list(STANDARD_CONCH_TEMPLATES),
        "output_mask": {
            "value_to_class": {
                "0": "background",
                **{str(label): name for label, name in CLASS_ITEMS},
            }
        },
        "visualization": {
            "class_colors_rgb": {
                name: [int((53 * label) % 256), int((97 * label) % 256), int((193 * label) % 256)]
                for label, name in CLASS_ITEMS
            }
        },
    }


def replace_mpp(stem: str, source: str, target: str) -> str:
    if source not in stem:
        raise ValueError(f"Expected {source!r} in {stem!r}")
    return stem.replace(source, target)


def nearest_resize(array: np.ndarray, width: int, height: int) -> np.ndarray:
    return np.asarray(
        Image.fromarray(array, mode="L").resize(
            (int(width), int(height)), resample=Image.Resampling.NEAREST
        ),
        dtype=np.uint8,
    )


def reconstruct(
    coords: np.ndarray,
    labels: np.ndarray,
    width: int,
    height: int,
    patch_size: int,
    scale: int,
) -> np.ndarray:
    canvas = np.zeros((height * scale, width * scale), dtype=np.uint8)
    extent = patch_size * scale
    for (x, y), label in zip(coords, labels, strict=True):
        left, top = int(x) * scale, int(y) * scale
        right = min(left + extent, canvas.shape[1])
        bottom = min(top + extent, canvas.shape[0])
        if right > left and bottom > top:
            canvas[top:bottom, left:right] = np.uint8(label)
    return canvas


def update_counts(
    counts: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
) -> int:
    valid = ~np.isin(gt, np.asarray(IGNORED_GT_LABELS, dtype=np.uint8))
    gt_valid = gt[valid]
    pred_valid = pred[valid]
    for row, (class_id, _) in enumerate(CLASS_ITEMS):
        gt_positive = gt_valid == class_id
        pred_positive = pred_valid == class_id
        counts[row, 0] += np.count_nonzero(gt_positive & pred_positive)
        counts[row, 1] += np.count_nonzero(~gt_positive & pred_positive)
        counts[row, 2] += np.count_nonzero(gt_positive & ~pred_positive)
    return int(valid.sum())


def ratios(tp: int, fp: int, fn: int) -> dict[str, float]:
    return {
        "dice": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
        "iou": float(tp / (tp + fp + fn)) if tp + fp + fn else 0.0,
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
    }


def summarize(counts: np.ndarray, valid_pixels: int) -> dict:
    per_class = []
    for (class_id, name), (tp, fp, fn) in zip(CLASS_ITEMS, counts, strict=True):
        metric = ratios(int(tp), int(fp), int(fn))
        per_class.append(
            {
                "class_id": class_id,
                "class_name": name,
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "ground_truth_pixels": int(tp + fn),
                "predicted_pixels": int(tp + fp),
                **metric,
            }
        )
    macro = {
        key: float(np.mean([item[key] for item in per_class]))
        for key in ("dice", "iou", "precision", "recall")
    }
    return {
        "valid_evaluated_pixels": int(valid_pixels),
        "ignored_ground_truth_labels": list(IGNORED_GT_LABELS),
        "macro_all_19_target_classes": macro,
        "tumor_only": per_class[0],
        "per_class": per_class,
    }


def write_per_class_csv(path: Path, summaries: dict[str, dict]) -> None:
    fields = [
        "evaluation",
        "class_id",
        "class_name",
        "tp",
        "fp",
        "fn",
        "ground_truth_pixels",
        "predicted_pixels",
        "dice",
        "iou",
        "precision",
        "recall",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for evaluation, summary in summaries.items():
            for row in summary["per_class"]:
                writer.writerow({"evaluation": evaluation, **row})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-h5-dir", type=Path, required=True)
    parser.add_argument("--images-20x", type=Path, required=True)
    parser.add_argument("--masks-20x", type=Path, required=True)
    parser.add_argument("--masks-40x", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--patch-size", type=int, default=224)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    mask20_out = args.output / "predicted_masks_20x"
    mask40_out = args.output / "predicted_masks_40x_nominal_2x"
    h5_out = args.output / "h5_files_per_wsi"
    for directory in (mask20_out, mask40_out, h5_out):
        directory.mkdir()

    prompt_path = args.output / "prompt_set.json"
    prompt_path.write_text(json.dumps(prompt_payload(), indent=2) + "\n", encoding="utf-8")

    model_started = time.perf_counter()
    conch = FrozenConchService.from_checkpoint(args.checkpoint, device=args.device)
    names, text_embeddings = conch.encode_prompt_config(prompt_path)
    expected_names = tuple(name for _, name in CLASS_ITEMS)
    if names != expected_names:
        raise RuntimeError(f"Prompt order mismatch: {names!r}")
    logit_scale = conch.logit_scale().detach().float().cpu()
    text_cpu = text_embeddings.detach().float().cpu()
    np.save(args.output / "text_embeddings.npy", text_cpu.numpy())
    model_seconds = time.perf_counter() - model_started
    del conch
    torch.cuda.empty_cache()

    output_labels = np.asarray([label for label, _ in CLASS_ITEMS], dtype=np.uint8)
    counts20 = np.zeros((len(CLASS_ITEMS), 3), dtype=np.int64)
    counts40 = np.zeros_like(counts20)
    valid20 = valid40 = 0
    source_files = sorted(args.source_h5_dir.glob("*.h5"))
    if not source_files:
        raise FileNotFoundError(f"No HDF5 files in {args.source_h5_dir}")

    rows = []
    for index, source_h5 in enumerate(source_files, start=1):
        item_started = time.perf_counter()
        with h5py.File(source_h5, "r") as source:
            projected = torch.from_numpy(
                np.asarray(source["features_projected_to_text_space"], dtype=np.float32)
            )
            coords = np.asarray(source["coords"], dtype=np.int64)
            parent_name = str(source.attrs["parent_file_name"])
        image_path = args.images_20x / parent_name
        gt20_path = args.masks_20x / parent_name
        gt40_name = replace_mpp(parent_name, "MPP-0.5000", "MPP-0.2500")
        gt40_path = args.masks_40x / gt40_name
        for required in (image_path, gt20_path, gt40_path):
            if not required.is_file():
                raise FileNotFoundError(required)

        cosines = FrozenConchService.cosine(projected, text_cpu)
        probabilities = target_probabilities_from_cosines(cosines, logit_scale)
        winning_columns = torch.argmax(probabilities, dim=1).numpy()
        patch_labels = output_labels[winning_columns]

        with Image.open(image_path) as image:
            width20, height20 = image.size
        pred20 = reconstruct(
            coords, patch_labels, width20, height20, args.patch_size, scale=1
        )
        pred40 = reconstruct(
            coords, patch_labels, width20, height20, args.patch_size, scale=2
        )
        gt20 = np.asarray(Image.open(gt20_path), dtype=np.uint8)
        gt40_native = np.asarray(Image.open(gt40_path), dtype=np.uint8)
        if gt20.shape != pred20.shape:
            raise RuntimeError(f"20x shape mismatch for {parent_name}: {gt20.shape} vs {pred20.shape}")
        # Literal 224 -> 448 prediction blocks are kept on the nominal 0.25-MPP
        # canvas.  Native BCSS 40x ROIs are commonly 0.30 MPP, so their labels
        # are aligned to that nominal canvas with categorical nearest-neighbor.
        gt40 = nearest_resize(gt40_native, pred40.shape[1], pred40.shape[0])

        valid20 += update_counts(counts20, gt20, pred20)
        valid40 += update_counts(counts40, gt40, pred40)
        stem = Path(parent_name).stem
        tifffile.imwrite(mask20_out / f"{stem}.tif", pred20, compression="deflate")
        tifffile.imwrite(
            mask40_out / f"{replace_mpp(stem, 'MPP-0.5000', 'MPP-0.2500')}.tif",
            pred40,
            compression="deflate",
        )
        with h5py.File(h5_out / source_h5.name, "w") as target:
            target.create_dataset("coords", data=coords, compression="gzip")
            target.create_dataset(
                "target_classes_cosine_similarities",
                data=cosines.numpy().astype(np.float32),
                compression="gzip",
            )
            target.create_dataset(
                "target_classes_softmax_probabilities",
                data=probabilities.numpy().astype(np.float32),
                compression="gzip",
            )
            target.create_dataset(
                "coarse_segmentation_label", data=patch_labels, compression="gzip"
            )
            string_dtype = h5py.string_dtype(encoding="utf-8")
            target.create_dataset(
                "target_classes_names",
                data=np.asarray(expected_names, dtype=object),
                dtype=string_dtype,
            )
            target.attrs["source_embedding_h5"] = str(source_h5)
            target.attrs["parent_file_name"] = parent_name
            target.attrs["patch_size_20x"] = args.patch_size
            target.attrs["patch_overlap_20x"] = 0
            target.attrs["selection_policy"] = "highest 19-class CONCH softmax probability"
            target.attrs["output_mask_value_to_class_json"] = json.dumps(
                {0: "background", **dict(CLASS_ITEMS)}
            )
        rows.append(
            {
                "image": parent_name,
                "retained_patches": int(len(coords)),
                "width_20x": width20,
                "height_20x": height20,
                "native_width_40x": int(gt40_native.shape[1]),
                "native_height_40x": int(gt40_native.shape[0]),
                "nominal_width_40x": int(pred40.shape[1]),
                "nominal_height_40x": int(pred40.shape[0]),
                "seconds": time.perf_counter() - item_started,
            }
        )
        if index % 10 == 0 or index == len(source_files):
            print(f"processed {index}/{len(source_files)}", flush=True)

    summaries = {
        "20x_inference_evaluated_at_20x": summarize(counts20, valid20),
        "20x_inference_224_to_448_evaluated_at_40x": summarize(counts40, valid40),
    }
    total_seconds = time.perf_counter() - started
    report = {
        "method": "CONCH only",
        "dataset": "official BCSS",
        "image_magnification": "20x / 0.5 MPP",
        "patch_size": 224,
        "overlap": 0,
        "tissue_filter_reused": "HEST 0.4 from source CONCH run",
        "patch_assignment": "highest softmax probability among all 19 prompts",
        "prompt_ensemble_templates": list(STANDARD_CONCH_TEMPLATES),
        "class_id_to_prompt": {str(label): name for label, name in CLASS_ITEMS},
        "ignored_ground_truth_labels": list(IGNORED_GT_LABELS),
        "source_embedding_h5_dir": str(args.source_h5_dir),
        "conch_checkpoint": str(args.checkpoint),
        "number_of_images": len(source_files),
        "total_retained_patches": int(sum(row["retained_patches"] for row in rows)),
        "text_model_load_and_encoding_seconds": model_seconds,
        "replay_mask_and_evaluation_seconds": total_seconds - model_seconds,
        "total_seconds": total_seconds,
        "40x_alignment": (
            "Each 224x224 prediction block was expanded literally to 448x448 on a "
            "nominal 0.25-MPP canvas. The official native BCSS 40x ground-truth "
            "mask was nearest-neighbor aligned to that canvas because most source "
            "ROIs are natively approximately 0.30 MPP rather than 0.25 MPP."
        ),
        "evaluations": summaries,
    }
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    write_per_class_csv(args.output / "per_class_metrics.csv", summaries)
    with (args.output / "per_image_runtime.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({key: {"macro": value["macro_all_19_target_classes"], "tumor": value["tumor_only"]} for key, value in summaries.items()}, indent=2))


if __name__ == "__main__":
    main()

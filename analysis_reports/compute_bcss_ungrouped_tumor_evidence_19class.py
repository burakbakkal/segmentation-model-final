#!/usr/bin/env python3
"""Compute BCSS patch evidence statistics for original tumor label 1 only."""

import csv
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


Image.MAX_IMAGE_PIXELS = None

RUN = Path("/tmp/bcss_conch_only_19class_20x_224px_zero_overlap_20260922")
H5_ROOT = RUN / "h5_files_per_wsi"
IMAGE_ROOT = Path("/tmp/datasets/BCSS/raw/bcss_0p5mpp/images")
MASK_ROOT = Path("/tmp/datasets/BCSS/raw/bcss_0p25mpp/masks")
OUT = RUN / "evidence_statistics_ungrouped_tumor_label1"

PATCH_SIZE = 224
NEIGHBOR_OFFSETS = (
    (-1, -1),
    (0, -1),
    (1, -1),
    (-1, 0),
    (1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
)


def decode_names(values):
    return [value.decode() if isinstance(value, bytes) else str(value) for value in values]


def normalized_entropy(probabilities):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    class_count = probabilities.shape[1]
    clipped = np.clip(probabilities, np.finfo(np.float64).tiny, 1.0)
    return -np.sum(probabilities * np.log(clipped), axis=1) / np.log(class_count)


def disagreement_counts(grid, top1):
    lookup = {(int(gx), int(gy)): i for i, (gx, gy) in enumerate(grid)}
    result = np.zeros(len(grid), dtype=np.int64)
    for patch_index, (gx, gy) in enumerate(grid):
        gx, gy = int(gx), int(gy)
        for dx, dy in NEIGHBOR_OFFSETS:
            neighbor = lookup.get((gx + dx, gy + dy))
            if neighbor is not None and top1[neighbor] != top1[patch_index]:
                result[patch_index] += 1
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    h5_paths = sorted(H5_ROOT.glob("*.h5"))
    records = []

    for image_index, h5_path in enumerate(h5_paths, 1):
        stem = h5_path.stem.split("--", 1)[0]
        image_path = IMAGE_ROOT / f"{stem}.png"
        mask_path = MASK_ROOT / f"{stem.replace('MPP-0.5000', 'MPP-0.2500')}.png"

        with Image.open(image_path) as opened:
            image_width, image_height = opened.size
        with Image.open(mask_path) as opened:
            raw_mask = np.asarray(opened)
        if raw_mask.ndim == 3:
            raw_mask = raw_mask[..., 0]
        mask_height, mask_width = raw_mask.shape
        tumor = raw_mask == 1
        scale_x = mask_width / image_width
        scale_y = mask_height / image_height

        with h5py.File(h5_path, "r") as handle:
            coordinates = np.asarray(handle["coords"], dtype=np.int64)
            names = decode_names(handle["target_classes_names"][:])
            probabilities = np.asarray(
                handle["target_classes_softmax_probabilities"], dtype=np.float64
            )
            source_h5_path = Path(handle.attrs["source_embedding_h5"])

        with h5py.File(source_h5_path, "r") as source:
            source_coordinates = np.asarray(source["level_coords"], dtype=np.int64)
            grid = np.asarray(source["grid_coords"], dtype=np.int64)
            attention_entropy = np.asarray(source["attention_entropy"], dtype=np.float64)

        if not np.array_equal(coordinates, source_coordinates):
            raise RuntimeError(f"Coordinate order mismatch for {stem}")
        if len(coordinates) != len(grid) or len(grid) != len(attention_entropy):
            raise RuntimeError(f"Patch-level array length mismatch for {stem}")

        tumor_probability = probabilities[:, names.index("tumor")]
        softmax_entropy = normalized_entropy(probabilities)
        top1 = probabilities.argmax(axis=1)
        disagreements = disagreement_counts(grid, top1)

        for patch_index, (x, y) in enumerate(coordinates):
            left = max(0, int(np.floor(float(x) * scale_x)))
            top = max(0, int(np.floor(float(y) * scale_y)))
            right = min(mask_width, int(np.ceil(float(x + PATCH_SIZE) * scale_x)))
            bottom = min(mask_height, int(np.ceil(float(y + PATCH_SIZE) * scale_y)))
            crop = tumor[top:bottom, left:right]
            ratio = float(crop.mean()) if crop.size else 0.0
            records.append(
                {
                    "image": stem,
                    "patch_index": patch_index,
                    "tumor_ratio": ratio,
                    "tumor_softmax_probability": float(tumor_probability[patch_index]),
                    "attention_entropy": float(attention_entropy[patch_index]),
                    "disagreeing_neighbors": int(disagreements[patch_index]),
                    "softmax_entropy": float(softmax_entropy[patch_index]),
                }
            )

        print(f"[{image_index}/{len(h5_paths)}] {stem}", flush=True)

    edges = [0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.0]
    labels = [
        "1-5%",
        ">5-10%",
        ">10-20%",
        ">20-30%",
        ">30-40%",
        ">40-50%",
        ">50-60%",
        ">60-70%",
        ">70-80%",
        ">80-90%",
        ">90-100%",
    ]
    rows = []
    for bin_index, label in enumerate(labels):
        lower, upper = edges[bin_index], edges[bin_index + 1]
        selected = [
            row
            for row in records
            if (row["tumor_ratio"] >= lower if bin_index == 0 else row["tumor_ratio"] > lower)
            and row["tumor_ratio"] <= upper
        ]

        def median(key):
            return float(np.median([row[key] for row in selected])) if selected else None

        rows.append(
            {
                "tumor_ratio_bin": label,
                "number_of_patches": len(selected),
                "tumor_softmax_median": median("tumor_softmax_probability"),
                "attention_entropy_median": median("attention_entropy"),
                "disagreeing_neighbors_median": median("disagreeing_neighbors"),
                "softmax_entropy_median": median("softmax_entropy"),
            }
        )

    report = {
        "tumor_definition": "original BCSS label 1 only; labels 19 (angioinvasion) and 20 (DCIS) excluded",
        "conch_class_space": "latest ungrouped 19-class prompt set",
        "patch_size_at_20x": [PATCH_SIZE, PATCH_SIZE],
        "ratio_reference": "official 0.25 MPP BCSS mask mapped from each 20x patch",
        "ratio_denominator": "all pixels in the mapped patch area",
        "disagreement_definition": "available 8-neighbors whose 19-class raw top-1 differs from the center patch",
        "softmax_entropy_definition": "-sum(p*ln(p))/ln(19)",
        "total_retained_patches": len(records),
        "tumor_ratio_at_least_one_percent": sum(row["number_of_patches"] for row in rows),
        "bins": rows,
    }
    json_path = OUT / "BCSS_ungrouped_tumor_label1_evidence_statistics.json"
    csv_path = OUT / "BCSS_ungrouped_tumor_label1_evidence_statistics.csv"
    json_path.write_text(json.dumps(report, indent=2))
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

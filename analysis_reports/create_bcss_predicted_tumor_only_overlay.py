#!/usr/bin/env python3
"""Highlight predicted BCSS tumor label 1 from the latest DN>=5 hybrid run."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import tifffile


STEM = "TCGA-AQ-A54N-DX1_xmin32440_ymin26558_MPP-0.5000"
IMAGE = Path(f"/tmp/datasets/BCSS/raw/bcss_0p5mpp/images/{STEM}.png")
PREDICTION = Path(
    "/tmp/bcss_hybrid_current_19class_rule_dn5_cap25_20260922/"
    "20x_224px_0px_overlap/segmentation_pipeline_outputs/tif_masks_20x/"
    f"{STEM}.tif"
)
OVERLAY_OUTPUT = Path(f"/tmp/{STEM}_latest_hybrid_predicted_tumor_label1_overlay.png")
BINARY_OUTPUT = Path(f"/tmp/{STEM}_latest_hybrid_predicted_tumor_label1_binary.png")


def get_font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def add_header(image: Image.Image, subtitle: str, percentage: float) -> Image.Image:
    title_font = get_font(24)
    body_font = get_font(18)
    lines = (
        f"Predicted tumor location: {STEM}.png",
        subtitle,
        f"Predicted tumor area: {percentage:.2f}% of the complete image",
        "Prediction from current CONCH + VISTA-Path, DN>=5, cap 25",
        f"Displayed image size: {image.width} x {image.height} px",
    )
    margin, gap = 14, 6
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    heights = [
        probe.textbbox((0, 0), line, font=title_font if i == 0 else body_font)[3]
        for i, line in enumerate(lines)
    ]
    widths = [
        int(probe.textlength(line, font=title_font if i == 0 else body_font))
        for i, line in enumerate(lines)
    ]
    header_height = margin * 2 + sum(heights) + gap * (len(lines) - 1)
    canvas = Image.new(
        "RGB",
        (max(image.width, max(widths) + 2 * margin), header_height + image.height),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    y = margin
    for i, (line, height) in enumerate(zip(lines, heights)):
        draw.text((margin, y), line, fill="black", font=title_font if i == 0 else body_font)
        y += height + gap
    canvas.paste(image, (0, header_height))
    return canvas


def main():
    source_full = Image.open(IMAGE).convert("RGB")
    prediction_full = np.asarray(tifffile.imread(PREDICTION), dtype=np.uint8)
    if prediction_full.shape != (source_full.height, source_full.width):
        raise RuntimeError(
            f"Prediction/source mismatch: {prediction_full.shape} vs "
            f"{(source_full.height, source_full.width)}"
        )
    percentage = float(np.mean(prediction_full == 1) * 100.0)

    source_full.thumbnail((1000, 1000), resample=Image.Resampling.LANCZOS)
    prediction = np.asarray(
        Image.fromarray(prediction_full, mode="L").resize(
            source_full.size, Image.Resampling.NEAREST
        ),
        dtype=np.uint8,
    )
    source = np.asarray(source_full, dtype=np.uint8)
    tumor = prediction == 1

    red = np.empty_like(source)
    red[:] = (255, 0, 0)
    blended = np.rint(
        source.astype(np.float32) * 0.45 + red.astype(np.float32) * 0.55
    ).astype(np.uint8)
    overlay = source.copy()
    overlay[tumor] = blended[tumor]

    binary = np.full_like(source, 255)
    binary[tumor] = (220, 0, 0)

    add_header(
        Image.fromarray(overlay, mode="RGB"),
        "Red overlay = pixels predicted as label 1 (tumor)",
        percentage,
    ).save(OVERLAY_OUTPUT, optimize=True)
    add_header(
        Image.fromarray(binary, mode="RGB"),
        "Red = predicted tumor; white = every other prediction",
        percentage,
    ).save(BINARY_OUTPUT, optimize=True)
    print(f"predicted_tumor_pixels={int(np.count_nonzero(prediction_full == 1))}")
    print(f"predicted_tumor_percentage={percentage:.12f}")
    print(OVERLAY_OUTPUT)
    print(BINARY_OUTPUT)


if __name__ == "__main__":
    main()

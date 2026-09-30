#!/usr/bin/env python3
"""Highlight predicted BCSS necrosis-or-debris label 4 in the latest run."""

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
OVERLAY_OUTPUT = Path(f"/tmp/{STEM}_latest_hybrid_predicted_necrosis_or_debris_label4_overlay.png")
BINARY_OUTPUT = Path(f"/tmp/{STEM}_latest_hybrid_predicted_necrosis_or_debris_label4_binary.png")
COLOR = (212, 132, 4)


def get_font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def add_header(image: Image.Image, subtitle: str, percentage: float) -> Image.Image:
    title_font = get_font(24)
    body_font = get_font(18)
    lines = (
        f"Predicted necrosis or debris: {STEM}.png",
        subtitle,
        f"Predicted label-4 area: {percentage:.2f}% of the complete image",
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
        raise RuntimeError("Prediction and image dimensions do not match")
    selected_full = prediction_full == 4
    percentage = float(np.mean(selected_full) * 100.0)

    source_full.thumbnail((1000, 1000), resample=Image.Resampling.LANCZOS)
    prediction = np.asarray(
        Image.fromarray(prediction_full, mode="L").resize(
            source_full.size, Image.Resampling.NEAREST
        ),
        dtype=np.uint8,
    )
    source = np.asarray(source_full, dtype=np.uint8)
    selected = prediction == 4
    solid = np.empty_like(source)
    solid[:] = COLOR
    blended = np.rint(
        source.astype(np.float32) * 0.35 + solid.astype(np.float32) * 0.65
    ).astype(np.uint8)
    overlay = source.copy()
    overlay[selected] = blended[selected]

    binary = np.full_like(source, 255)
    binary[selected] = COLOR

    add_header(
        Image.fromarray(overlay, mode="RGB"),
        "Orange overlay = pixels predicted as label 4",
        percentage,
    ).save(OVERLAY_OUTPUT, optimize=True)
    add_header(
        Image.fromarray(binary, mode="RGB"),
        "Orange = predicted necrosis or debris; white = all other predictions",
        percentage,
    ).save(BINARY_OUTPUT, optimize=True)
    print(f"predicted_label4_pixels={int(np.count_nonzero(selected_full))}")
    print(f"predicted_label4_percentage={percentage:.12f}")
    print(OVERLAY_OUTPUT)
    print(BINARY_OUTPUT)


if __name__ == "__main__":
    main()

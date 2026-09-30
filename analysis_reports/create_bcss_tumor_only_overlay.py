#!/usr/bin/env python3
"""Highlight original BCSS tumor label 1 for one ROI image."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


STEM = "TCGA-AQ-A54N-DX1_xmin32440_ymin26558_MPP-0.5000"
IMAGE = Path(f"/tmp/datasets/BCSS/raw/bcss_0p5mpp/images/{STEM}.png")
MASK = Path(f"/tmp/datasets/BCSS/raw/bcss_0p5mpp/masks/{STEM}.png")
OVERLAY_OUTPUT = Path(f"/tmp/{STEM}_ground_truth_tumor_label1_overlay.png")
BINARY_OUTPUT = Path(f"/tmp/{STEM}_ground_truth_tumor_label1_binary.png")


def get_font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def add_header(image: Image.Image, subtitle: str) -> Image.Image:
    title_font = get_font(24)
    body_font = get_font(18)
    lines = (
        f"Ground-truth tumor location: {STEM}.png",
        subtitle,
        "Tumor means original BCSS label 1 only; angioinvasion and DCIS are excluded",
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
    source = Image.open(IMAGE).convert("RGB")
    labels = Image.open(MASK).convert("L")
    source.thumbnail((1000, 1000), resample=Image.Resampling.LANCZOS)
    labels = labels.resize(source.size, resample=Image.Resampling.NEAREST)

    source_array = np.asarray(source, dtype=np.uint8)
    label_array = np.asarray(labels, dtype=np.uint8)
    tumor = label_array == 1

    red = np.empty_like(source_array)
    red[:] = (255, 0, 0)
    blended = np.rint(source_array.astype(np.float32) * 0.45 + red.astype(np.float32) * 0.55).astype(np.uint8)
    overlay = source_array.copy()
    overlay[tumor] = blended[tumor]

    binary = np.full_like(source_array, 255)
    binary[tumor] = (220, 0, 0)

    add_header(
        Image.fromarray(overlay, mode="RGB"),
        "Red overlay = ground-truth tumor pixels",
    ).save(OVERLAY_OUTPUT, optimize=True)
    add_header(
        Image.fromarray(binary, mode="RGB"),
        "Red = tumor; white = everything else",
    ).save(BINARY_OUTPUT, optimize=True)
    print(OVERLAY_OUTPUT)
    print(BINARY_OUTPUT)


if __name__ == "__main__":
    main()

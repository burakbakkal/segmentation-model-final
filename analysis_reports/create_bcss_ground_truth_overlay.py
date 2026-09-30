#!/usr/bin/env python3
"""Create a BCSS ground-truth overlay matching the 19-class hybrid colors."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


STEM = "TCGA-AQ-A54N-DX1_xmin32440_ymin26558_MPP-0.5000"
IMAGE = Path(f"/tmp/datasets/BCSS/raw/bcss_0p5mpp/images/{STEM}.png")
MASK = Path(f"/tmp/datasets/BCSS/raw/bcss_0p5mpp/masks/{STEM}.png")
OUTPUT = Path(f"/tmp/{STEM}_ground_truth_overlay.png")
COLOR_OUTPUT = Path(f"/tmp/{STEM}_ground_truth_only_colors.png")

OUTPUT_VALUES = (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21)
COLORS = (
    (53, 97, 193),
    (106, 194, 130),
    (159, 35, 67),
    (212, 132, 4),
    (9, 229, 197),
    (62, 70, 134),
    (168, 8, 8),
    (221, 105, 201),
    (18, 202, 138),
    (71, 43, 75),
    (124, 140, 12),
    (177, 237, 205),
    (230, 78, 142),
    (80, 16, 16),
    (133, 113, 209),
    (186, 210, 146),
    (239, 51, 83),
    (36, 148, 20),
    (89, 245, 213),
)


def font(name: str, size: int):
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


def add_header(image: Image.Image) -> Image.Image:
    title_font = font("DejaVuSans.ttf", 24)
    body_font = font("DejaVuSans.ttf", 18)
    lines = (
        f"Ground-truth mask overlay: {STEM}.png",
        "Official BCSS labels at 20x (0.5 MPP)",
        "Labels 0 (outside ROI), 7 (exclude), and 15 (undetermined) are not colored",
        f"Size of image: {image.width} x {image.height} px",
    )
    margin = 14
    gap = 6
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    heights = [
        probe.textbbox((0, 0), line, font=title_font if index == 0 else body_font)[3]
        for index, line in enumerate(lines)
    ]
    widths = [
        int(probe.textlength(line, font=title_font if index == 0 else body_font))
        for index, line in enumerate(lines)
    ]
    header_height = margin * 2 + sum(heights) + gap * (len(lines) - 1)
    canvas = Image.new("RGB", (max(image.width, max(widths) + 2 * margin), header_height + image.height), "white")
    draw = ImageDraw.Draw(canvas)
    y = margin
    for index, (line, height) in enumerate(zip(lines, heights)):
        draw.text((margin, y), line, fill="black", font=title_font if index == 0 else body_font)
        y += height + gap
    canvas.paste(image, (0, header_height))
    return canvas


def main():
    source = Image.open(IMAGE).convert("RGB")
    labels = Image.open(MASK)
    if labels.mode != "L":
        labels = labels.convert("L")

    # Match the prediction visualization: the longer source side becomes 1000 px.
    source.thumbnail((1000, 1000), resample=Image.Resampling.LANCZOS)
    labels = labels.resize(source.size, resample=Image.Resampling.NEAREST)
    source_array = np.asarray(source, dtype=np.uint8)
    label_array = np.asarray(labels, dtype=np.uint8)

    colors = np.full((*label_array.shape, 3), 255, dtype=np.uint8)
    evaluated = np.zeros(label_array.shape, dtype=bool)
    for value, color in zip(OUTPUT_VALUES, COLORS):
        selected = label_array == value
        colors[selected] = color
        evaluated |= selected

    blended = np.rint(source_array.astype(np.float32) * 0.5 + colors.astype(np.float32) * 0.5).astype(np.uint8)
    overlay = source_array.copy()
    overlay[evaluated] = blended[evaluated]

    add_header(Image.fromarray(overlay, mode="RGB")).save(OUTPUT, optimize=True)
    add_header(Image.fromarray(colors, mode="RGB")).save(COLOR_OUTPUT, optimize=True)
    print(OUTPUT)
    print(COLOR_OUTPUT)


if __name__ == "__main__":
    main()

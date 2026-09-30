#!/usr/bin/env python3
"""Show non-tumor BCSS labels occupying more than five percent of one ROI."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


STEM = "TCGA-AQ-A54N-DX1_xmin32440_ymin26558_MPP-0.5000"
IMAGE = Path(f"/tmp/datasets/BCSS/raw/bcss_0p5mpp/images/{STEM}.png")
MASK = Path(f"/tmp/datasets/BCSS/raw/bcss_0p5mpp/masks/{STEM}.png")
OVERLAY_OUTPUT = Path(f"/tmp/{STEM}_ground_truth_non_tumor_classes_above5_overlay.png")
COLOR_OUTPUT = Path(f"/tmp/{STEM}_ground_truth_non_tumor_classes_above5_colors.png")

CLASSES = (
    (4, "necrosis or debris", (212, 132, 4), 10.224028204452525),
    (10, "plasma cells", (18, 202, 138), 6.1304684824341615),
)


def get_font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def add_header(image: Image.Image, subtitle: str) -> Image.Image:
    title_font = get_font(24)
    body_font = get_font(18)
    lines = (
        f"Ground-truth non-tumor classes above 5%: {STEM}.png",
        subtitle,
        "Orange: label 4, necrosis or debris (10.22%)",
        "Green: label 10, plasma cells (6.13%)",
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
    overlay = source_array.copy()
    colors_only = np.full_like(source_array, 255)

    for value, _, color, _ in CLASSES:
        selected = label_array == value
        solid = np.empty_like(source_array)
        solid[:] = color
        blended = np.rint(
            source_array.astype(np.float32) * 0.35
            + solid.astype(np.float32) * 0.65
        ).astype(np.uint8)
        overlay[selected] = blended[selected]
        colors_only[selected] = color

    add_header(
        Image.fromarray(overlay, mode="RGB"),
        "Only the two qualifying original BCSS labels are highlighted",
    ).save(OVERLAY_OUTPUT, optimize=True)
    add_header(
        Image.fromarray(colors_only, mode="RGB"),
        "White represents every other label",
    ).save(COLOR_OUTPUT, optimize=True)
    print(OVERLAY_OUTPUT)
    print(COLOR_OUTPUT)


if __name__ == "__main__":
    main()

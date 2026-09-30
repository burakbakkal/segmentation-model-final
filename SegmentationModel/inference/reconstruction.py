"""Reconstruct parent-level label maps from coarse and fine patch outputs."""

from __future__ import annotations

from math import ceil
from pathlib import Path
from typing import Mapping, Sequence
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps, PngImagePlugin

from ..common.config import TissueClass, tissue_output_values
from ..common.models.vistapath import (
    merge_vistapath_probability_maps,
    resize_vistapath_probability_maps,
)


def reconstruct_label_map(
    coordinates: np.ndarray,
    coarse_class_indices: np.ndarray,
    fine_masks: Mapping[int, np.ndarray] | None = None,
    patch_size: int = 224,
    patch_extents: np.ndarray | None = None,
    parent_width: int | None = None,
    parent_height: int | None = None,
    background_index: int = 0,
    coarse_class_scores: np.ndarray | None = None,
    coarse_class_output_values: np.ndarray | None = None,
    downsample: float = 1,
    fine_context_size: int | None = None,
    fine_segmentation_empty_area_use_coarse_label: bool = False,
) -> np.ndarray:
    """Paint coarse labels, then overlay fine crops in stored patch order.

    ``downsample`` may be fractional and affects only the reconstructed
    overview; full-resolution native model masks remain preserved in the
    parent HDF5 output. When per-class coarse scores are supplied, each tile's
    scores are painted uniformly over its footprint, scores from overlapping
    tiles are averaged per class, and the highest averaged score wins. This is
    CONCH's published overlap-merging procedure. Without scores, coarse patch
    overlaps retain the legacy nearest-center ownership rule. Fine crops are a
    separate overlay:
    each is centered on its routed patch and a later stored patch overwrites
    every earlier fine prediction in their intersection. When coarse fallback
    is enabled for a legacy sentinel mask, negative fine-mask pixels restore a
    coarse prediction. Current hybrid masks resolve empty pixels to the routed
    patch's raw CONCH label before this function is called.
    """
    coordinates = np.asarray(coordinates, dtype=np.int64)
    coarse = np.asarray(coarse_class_indices, dtype=np.int32)
    if coordinates.shape != (len(coarse), 2):
        raise ValueError("coordinates and coarse labels must have the same row count")
    if patch_extents is None:
        extents = np.full((len(coarse), 2), patch_size, dtype=np.int64)
    else:
        extents = np.asarray(patch_extents, dtype=np.int64)
        if extents.shape != (len(coarse), 2) or np.any(extents <= 0):
            raise ValueError("patch_extents must have shape [patches, 2] and be positive")
    if downsample < 1:
        raise ValueError("downsample must be at least one")
    inferred_width = (
        int(np.max(coordinates[:, 0] + extents[:, 0])) if len(coordinates) else 0
    )
    inferred_height = (
        int(np.max(coordinates[:, 1] + extents[:, 1])) if len(coordinates) else 0
    )
    source_width = parent_width or inferred_width
    source_height = parent_height or inferred_height
    width = ceil(source_width / downsample)
    height = ceil(source_height / downsample)
    label_map = np.full((height, width), background_index, dtype=np.int16)
    fine_masks = fine_masks or {}
    if (coarse_class_scores is None) != (coarse_class_output_values is None):
        raise ValueError(
            "coarse_class_scores and coarse_class_output_values must be supplied together"
        )
    if coarse_class_scores is not None:
        class_scores = np.asarray(coarse_class_scores, dtype=np.float32)
        class_output_values = np.asarray(
            coarse_class_output_values, dtype=np.int16
        )
        if class_scores.ndim != 2 or class_scores.shape[0] != len(coarse):
            raise ValueError("coarse_class_scores must have shape [patches, classes]")
        if class_output_values.shape != (class_scores.shape[1],):
            raise ValueError(
                "coarse_class_output_values must have one value per score class"
            )
        if not np.all(np.isfinite(class_scores)):
            raise ValueError("coarse_class_scores must contain only finite values")
        score_sums = np.zeros(
            (class_scores.shape[1], height, width), dtype=np.float32
        )
        coverage = np.zeros((height, width), dtype=np.uint32)
        for index, ((source_x, source_y), (extent_width, extent_height)) in enumerate(
            zip(coordinates, extents)
        ):
            source_x, source_y = int(source_x), int(source_y)
            extent_width, extent_height = int(extent_width), int(extent_height)
            x = max(0, int(source_x // downsample))
            y = max(0, int(source_y // downsample))
            right = min(ceil((source_x + extent_width) / downsample), width)
            bottom = min(ceil((source_y + extent_height) / downsample), height)
            if right <= x or bottom <= y:
                continue
            score_sums[:, y:bottom, x:right] += class_scores[index, :, None, None]
            coverage[y:bottom, x:right] += 1
        covered = coverage > 0
        if np.any(covered):
            averaged_scores = score_sums[:, covered] / coverage[covered][None, :]
            winning_classes = np.argmax(averaged_scores, axis=0)
            label_map[covered] = class_output_values[winning_classes]
    else:
        ownership = np.full((height, width), -np.inf, dtype=np.float32)
        for (x, y), coarse_index, (extent_width, extent_height) in zip(
            coordinates, coarse, extents
        ):
            source_x, source_y = int(x), int(y)
            extent_width, extent_height = int(extent_width), int(extent_height)
            x = int(source_x // downsample)
            y = int(source_y // downsample)
            right = min(ceil((source_x + extent_width) / downsample), width)
            bottom = min(ceil((source_y + extent_height) / downsample), height)
            if right <= x or bottom <= y:
                continue
            physical_columns = np.clip(
                np.arange(x, right, dtype=np.int64) * downsample - source_x,
                0,
                extent_width - 1,
            )
            physical_rows = np.clip(
                np.arange(y, bottom, dtype=np.int64) * downsample - source_y,
                0,
                extent_height - 1,
            )
            column_distance = (
                physical_columns.astype(np.float32) - (extent_width - 1) / 2.0
            )
            row_distance = (
                physical_rows.astype(np.float32) - (extent_height - 1) / 2.0
            )
            patch_weight = -(
                row_distance[:, None] ** 2 + column_distance[None, :] ** 2
            )
            current_ownership = ownership[y:bottom, x:right]
            replace = patch_weight > current_ownership
            label_region = label_map[y:bottom, x:right]
            label_region[replace] = int(coarse_index)
            current_ownership[replace] = patch_weight[replace]

    for index, patch_value in fine_masks.items():
        index = int(index)
        patch = np.asarray(patch_value, dtype=np.int16)
        if patch.ndim != 2 or min(patch.shape) < 1:
            raise ValueError(f"Fine mask {index} has invalid shape {patch.shape}")
        source_x, source_y = map(int, coordinates[index])
        extent_width, extent_height = map(int, extents[index])
        context_width = int(fine_context_size or extent_width)
        context_height = int(fine_context_size or extent_height)
        if context_width < 1 or context_height < 1:
            raise ValueError("fine_context_size must be positive")
        context_left = source_x + (extent_width - context_width) // 2
        context_top = source_y + (extent_height - context_height) // 2
        if patch.shape != (context_height, context_width):
            patch = np.asarray(
                Image.fromarray(patch).resize(
                    (context_width, context_height),
                    resample=Image.Resampling.NEAREST,
                ),
                dtype=np.int16,
            )
        left = max(0, ceil(context_left / downsample))
        top = max(0, ceil(context_top / downsample))
        right = min(width, ceil((context_left + context_width) / downsample))
        bottom = min(height, ceil((context_top + context_height) / downsample))
        if right <= left or bottom <= top:
            continue
        # ``downsample`` is commonly fractional because visualization size is
        # constrained by its longest side. Convert mapped source coordinates
        # back to integer pixel indices before using them for NumPy indexing.
        source_columns = np.clip(
            np.floor(
                np.arange(left, right, dtype=np.float64) * downsample
                - context_left
            ).astype(np.int64),
            0,
            context_width - 1,
        )
        source_rows = np.clip(
            np.floor(
                np.arange(top, bottom, dtype=np.float64) * downsample
                - context_top
            ).astype(np.int64),
            0,
            context_height - 1,
        )
        mapped_patch = patch[np.ix_(source_rows, source_columns)]
        label_region = label_map[top:bottom, left:right]
        if fine_segmentation_empty_area_use_coarse_label:
            label_region[:] = int(coarse[index])
            valid = mapped_patch >= 0
            label_region[valid] = mapped_patch[valid]
        else:
            label_region[:] = mapped_patch
    return label_map


def render_color_map(
    label_map: np.ndarray,
    tissue_classes: Sequence[TissueClass],
    background_color: tuple[int, int, int] = (255, 255, 255),
    background_output_value: int = 0,
) -> Image.Image:
    """Render configured target values and the reserved background value.

    Background is not included in the target-class list or CONCH prompt set.
    """
    labels = np.asarray(label_map)
    rgb = np.empty((*labels.shape, 3), dtype=np.uint8)
    rgb[:] = background_color
    for output_value, tissue_class in zip(
        tissue_output_values(tissue_classes), tissue_classes
    ):
        rgb[labels == output_value] = tissue_class.color
    return Image.fromarray(rgb, mode="RGB")


def save_fine_segmented_patch_image(
    patch_image: Image.Image,
    label_mask: np.ndarray,
    tissue_classes: Sequence[TissueClass],
    fine_segmented_class_names: Sequence[str],
    output_path: str | Path,
    *,
    wsi_file_name: str,
    level0_coordinate: tuple[int, int],
    level_coordinate: tuple[int, int],
    background_output_value: int = 0,
) -> None:
    """Save an RGB patch beside its colored fine mask and class legend."""
    patch = patch_image.convert("RGB")
    labels = np.asarray(label_mask, dtype=np.uint8)
    if labels.ndim != 2:
        raise ValueError("Fine patch label mask must be two-dimensional")
    if (labels.shape[1], labels.shape[0]) != patch.size:
        labels = np.asarray(
            Image.fromarray(labels, mode="L").resize(
                patch.size,
                resample=Image.Resampling.NEAREST,
            ),
            dtype=np.uint8,
        )
    colored_mask = render_color_map(
        labels,
        tissue_classes,
        background_output_value=background_output_value,
    )

    try:
        title_font = ImageFont.truetype("DejaVuSans.ttf", 20)
        body_font = ImageFont.truetype("DejaVuSans.ttf", 15)
    except OSError:
        title_font = ImageFont.load_default()
        body_font = ImageFont.load_default()

    margin = 14
    image_gap = 14
    line_gap = 5
    panel_width = patch.width * 2 + image_gap
    information_lines = (
        f"WSI file name: {wsi_file_name}",
        (
            f"40x-coordinate: x={int(level0_coordinate[0])}, "
            f"y={int(level0_coordinate[1])}    |    "
            f"20x-coordinate: x={int(level_coordinate[0])}, "
            f"y={int(level_coordinate[1])}"
        ),
        "Left: original RGB patch    |    Right: colored fine-segmentation mask",
    )
    probe = Image.new("RGB", (1, 1))
    probe_draw = ImageDraw.Draw(probe)
    line_heights = [
        probe_draw.textbbox(
            (0, 0),
            line,
            font=title_font if index == 0 else body_font,
        )[3]
        for index, line in enumerate(information_lines)
    ]
    text_width = max(
        int(
            probe_draw.textlength(
                line,
                font=title_font if index == 0 else body_font,
            )
        )
        for index, line in enumerate(information_lines)
    )
    class_by_name = {item.name: item for item in tissue_classes}
    unknown = [name for name in fine_segmented_class_names if name not in class_by_name]
    if unknown:
        raise ValueError(f"Unknown fine-segmented class names: {unknown}")
    output_values = tissue_output_values(tissue_classes)
    output_value_by_name = {
        item.name: int(value)
        for item, value in zip(tissue_classes, output_values)
    }
    legend_items = [
        ((255, 255, 255), f"{int(background_output_value)}: background")
    ]
    legend_items.extend(
        (
            tuple(class_by_name[name].color),
            f"{output_value_by_name[name]}: {name}",
        )
        for name in fine_segmented_class_names
    )
    body_height = probe_draw.textbbox((0, 0), "Ag", font=body_font)[3]
    swatch_size = max(14, body_height)
    legend_title = "Color legend:"
    legend_title_width = int(
        probe_draw.textlength(legend_title, font=body_font)
    )
    legend_item_gap = 18
    legend_item_widths = [
        swatch_size
        + 6
        + int(probe_draw.textlength(text, font=body_font))
        for _, text in legend_items
    ]
    legend_width = (
        legend_title_width
        + 12
        + sum(legend_item_widths)
        + legend_item_gap * max(0, len(legend_items) - 1)
    )
    legend_gap = 10
    header_height = (
        margin
        + sum(line_heights)
        + line_gap * (len(line_heights) - 1)
        + legend_gap
        + swatch_size
        + margin
    )
    canvas_width = max(
        panel_width + 2 * margin,
        text_width + 2 * margin,
        legend_width + 2 * margin,
    )
    canvas_height = header_height + patch.height + margin
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)

    y = margin
    for index, (line, line_height) in enumerate(zip(information_lines, line_heights)):
        draw.text(
            (margin, y),
            line,
            fill="black",
            font=title_font if index == 0 else body_font,
        )
        y += line_height + line_gap

    legend_y = y + legend_gap - line_gap
    draw.text((margin, legend_y), legend_title, fill="black", font=body_font)
    legend_x = margin + legend_title_width + 12
    for color, text in legend_items:
        draw.rectangle(
            (
                legend_x,
                legend_y,
                legend_x + swatch_size,
                legend_y + swatch_size,
            ),
            fill=color,
            outline="black",
        )
        draw.text(
            (legend_x + swatch_size + 6, legend_y),
            text,
            fill="black",
            font=body_font,
        )
        legend_x += (
            swatch_size
            + 6
            + int(probe_draw.textlength(text, font=body_font))
            + legend_item_gap
        )

    images_x = (canvas_width - panel_width) // 2
    canvas.paste(patch, (images_x, header_height))
    canvas.paste(colored_mask, (images_x + patch.width + image_gap, header_height))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", optimize=True)


def save_overview_visualizations(
    label_map: np.ndarray,
    tissue_classes: Sequence[TissueClass],
    color_path: str | Path,
    overlay_path: str | Path,
    *,
    trident_thumbnail_path: str | Path | None = None,
    trident_contour_path: str | Path | None = None,
    trident_patch_visualization_path: str | Path | None = None,
    merged_path: str | Path | None = None,
    wsi_file_name: str | None = None,
    original_wsi_size: tuple[int, int] | None = None,
    retained_patch_count: int | None = None,
    source_mpp: float | None = None,
    source_magnification: float | None = None,
    patch_size: int = 224,
    overlap: int = 0,
    target_mpp: float = 0.5,
    target_magnification: float = 20.0,
    source_wsi_path: str | Path | None = None,
    overlay_opacity: float = 0.5,
    background_output_value: int = 0,
) -> None:
    """Write class-color, overlay, and optional five-panel overview PNGs.

    When available, both PNGs use the exact dimensions of modified TRIDENT's
    thumbnail below one shared information panel. This keeps them small enough
    for ordinary image viewers.
    """
    if not 0 <= overlay_opacity <= 1:
        raise ValueError("overlay_opacity must be between zero and one")
    labels = np.asarray(label_map, dtype=np.uint8)
    base: Image.Image | None = None
    thumbnail_path = (
        Path(trident_thumbnail_path) if trident_thumbnail_path is not None else None
    )
    if thumbnail_path is not None and thumbnail_path.is_file():
        base = Image.open(thumbnail_path).convert("RGB")
    elif source_wsi_path is not None and Path(source_wsi_path).is_file():
        source_path = Path(source_wsi_path)
        try:
            import openslide

            with openslide.OpenSlide(str(source_path)) as slide:
                base = slide.get_thumbnail((labels.shape[1], labels.shape[0])).convert(
                    "RGB"
                )
        except (ImportError, OSError):
            try:
                base = Image.open(source_path).convert("RGB")
                base.thumbnail((labels.shape[1], labels.shape[0]))
            except OSError:
                base = None
    if base is None:
        # Preserve a deterministic output for prepared datasets whose original
        # WSI is unavailable. Raw-WSI inference always supplies the TRIDENT
        # thumbnail and therefore uses the real slide here.
        base = Image.new("RGB", (labels.shape[1], labels.shape[0]), "white")

    target_size = base.size
    if (labels.shape[1], labels.shape[0]) != target_size:
        labels = np.asarray(
            Image.fromarray(labels, mode="L").resize(
                target_size, resample=Image.Resampling.NEAREST
            ),
            dtype=np.uint8,
        )
    colors = render_color_map(
        labels,
        tissue_classes,
        background_output_value=background_output_value,
    )
    base_array = np.asarray(base, dtype=np.float32)
    color_array = np.asarray(colors, dtype=np.float32)
    blended = np.rint(
        base_array * (1.0 - overlay_opacity) + color_array * overlay_opacity
    ).astype(np.uint8)
    overlay_array = np.asarray(base, dtype=np.uint8).copy()
    tissue = labels != int(background_output_value)
    overlay_array[tissue] = blended[tissue]

    try:
        title_font = ImageFont.truetype("DejaVuSans.ttf", 24)
        body_font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except OSError:
        title_font = ImageFont.load_default()
        body_font = ImageFont.load_default()
    margin = 14

    def scalar_text(value: float | None) -> str:
        return "unavailable" if value is None else f"{float(value):g}"

    width_text = (
        str(int(original_wsi_size[0]))
        if original_wsi_size is not None
        else "unavailable"
    )
    height_text = (
        str(int(original_wsi_size[1]))
        if original_wsi_size is not None
        else "unavailable"
    )
    patch_count_text = (
        str(int(retained_patch_count))
        if retained_patch_count is not None
        else "unavailable"
    )
    base_information_lines = (
        f"WSI file name: {wsi_file_name or 'unknown'}",
        (
            f"{patch_count_text} patches    |    "
            f"source-width={width_text}, source-height={height_text}"
        ),
        (
            f"source-mpp={scalar_text(source_mpp)}, "
            f"source-mag={scalar_text(source_magnification)}    |"
        ),
        (
            f"target-mpp={scalar_text(target_mpp)}, "
            f"target-mag={scalar_text(target_magnification)}"
        ),
        f"patch-size={int(patch_size)}x{int(patch_size)} w. overlap={int(overlap)} @ {scalar_text(target_magnification)}x",
    )

    def add_information_panel(
        image: Image.Image,
        information_lines: Sequence[str],
    ) -> Image.Image:
        probe = Image.new("RGB", (1, 1))
        probe_draw = ImageDraw.Draw(probe)
        line_heights = [
            probe_draw.textbbox(
                (0, 0), line, font=title_font if index == 0 else body_font
            )[3]
            for index, line in enumerate(information_lines)
        ]
        text_width = max(
            int(
                probe_draw.textlength(
                    line, font=title_font if index == 0 else body_font
                )
            )
            for index, line in enumerate(information_lines)
        )
        line_gap = 6
        header_height = 2 * margin + sum(line_heights) + line_gap * (
            len(information_lines) - 1
        )
        canvas = Image.new(
            "RGB",
            (max(image.width, text_width + 2 * margin), header_height + image.height),
            "white",
        )
        draw = ImageDraw.Draw(canvas)
        y = margin
        for index, (line, line_height) in enumerate(
            zip(information_lines, line_heights)
        ):
            draw.text(
                (margin, y),
                line,
                fill="black",
                font=title_font if index == 0 else body_font,
            )
            y += line_height + line_gap
        canvas.paste(image, ((canvas.width - image.width) // 2, header_height))
        return canvas

    color_path = Path(color_path)
    overlay_path = Path(overlay_path)
    color_path.parent.mkdir(parents=True, exist_ok=True)
    overlay_path.parent.mkdir(parents=True, exist_ok=True)
    standalone_information_lines = (
        *base_information_lines,
        f"Size of image: {target_size[0]} x {target_size[1]} px",
    )
    add_information_panel(colors, standalone_information_lines).save(
        color_path, format="PNG", optimize=True
    )
    add_information_panel(
        Image.fromarray(overlay_array, mode="RGB"),
        standalone_information_lines,
    ).save(
        overlay_path, format="PNG", optimize=True
    )
    if merged_path is not None:
        contour_path = (
            Path(trident_contour_path)
            if trident_contour_path is not None
            else None
        )
        if contour_path is not None and contour_path.is_file():
            with Image.open(contour_path) as contour_source:
                contour = contour_source.convert("RGB")
        else:
            # Prepared archives may contain the TRIDENT patch configuration
            # without its job-root contour JPEG. Reconstruct a compact tissue
            # contour from the retained-tissue label support in that case.
            tissue_image = Image.fromarray(
                np.where(labels != int(background_output_value), 255, 0).astype(
                    np.uint8
                ),
                mode="L",
            )
            eroded = np.asarray(tissue_image.filter(ImageFilter.MinFilter(3))) > 0
            boundary = (labels != int(background_output_value)) & ~eroded
            contour_array = np.asarray(base, dtype=np.uint8).copy()
            contour_array[boundary] = (0, 255, 0)
            contour = Image.fromarray(contour_array, mode="RGB")
        patch_visualization_path = (
            Path(trident_patch_visualization_path)
            if trident_patch_visualization_path is not None
            else None
        )
        if (
            patch_visualization_path is not None
            and patch_visualization_path.is_file()
        ):
            with Image.open(patch_visualization_path) as patch_visualization_source:
                patch_visualization = patch_visualization_source.convert("RGB")
        else:
            patch_visualization = Image.new("RGB", base.size, "white")
            unavailable_draw = ImageDraw.Draw(patch_visualization)
            unavailable_draw.text(
                (14, 14),
                "TRIDENT patch visualization unavailable",
                fill="black",
                font=body_font,
            )
        panel_size = colors.size
        panels = []
        for image in (
            base,
            contour,
            patch_visualization,
            colors,
            Image.fromarray(overlay_array, mode="RGB"),
        ):
            fitted = ImageOps.contain(image, panel_size, Image.Resampling.LANCZOS)
            panel = Image.new("RGB", panel_size, "white")
            panel.paste(
                fitted,
                (
                    (panel_size[0] - fitted.width) // 2,
                    (panel_size[1] - fitted.height) // 2,
                ),
            )
            panels.append(panel)
        panel_titles = (
            "visualization of original WSI",
            "TRIDENT tissue contours",
            "TRIDENT retained-patch grid",
            "visualization showing only the representative colors of the predicted tissue classes",
            "overlay image with 50% color transparency and original WSI underneath",
        )
        panel_grid_width = panel_size[0] * 3
        probe = Image.new("RGB", (1, 1))
        probe_draw = ImageDraw.Draw(probe)

        def _wrap_panel_title(title: str) -> tuple[str, ...]:
            """Wrap a caption so it remains within its corresponding panel."""

            maximum_width = max(1, panel_size[0] - 2 * margin)
            lines: list[str] = []
            current_words: list[str] = []
            for word in title.split():
                proposed_words = [*current_words, word]
                proposed = " ".join(proposed_words)
                if current_words and probe_draw.textlength(
                    proposed, font=body_font
                ) > maximum_width:
                    lines.append(" ".join(current_words))
                    current_words = [word]
                else:
                    current_words = proposed_words
            if current_words:
                lines.append(" ".join(current_words))
            return tuple(lines) or ("",)

        wrapped_panel_titles = tuple(
            _wrap_panel_title(title) for title in panel_titles
        )
        information_lines = (
            *base_information_lines,
            f"Size of each sub-image: {panel_size[0]} x {panel_size[1]} px",
        )
        body_height = probe_draw.textbbox((0, 0), "Ag", font=body_font)[3]
        caption_gap = 8
        caption_line_gap = 4
        caption_bottom_padding = 12
        maximum_caption_height = max(
            len(lines) * body_height + (len(lines) - 1) * caption_line_gap
            for lines in wrapped_panel_titles
        )
        caption_block_height = (
            caption_gap + maximum_caption_height + caption_bottom_padding
        )
        content_height = 2 * (panel_size[1] + caption_block_height)
        information_heights = [
            probe_draw.textbbox(
                (0, 0), line, font=title_font if index == 0 else body_font
            )[3]
            for index, line in enumerate(information_lines)
        ]
        content_width = max(
            panel_grid_width,
            max(
                int(
                    probe_draw.textlength(
                        line, font=title_font if index == 0 else body_font
                    )
                )
                for index, line in enumerate(information_lines)
            )
            + 2 * margin,
        )
        panel_grid_x = (content_width - panel_grid_width) // 2
        header_height = (
            2 * margin
            + sum(information_heights)
            + 6 * (len(information_lines) - 1)
        )

        legend_items = [
            (
                (255, 255, 255),
                f"{int(background_output_value)}: background / outside retained tissue",
            ),
            *((tuple(item.color), item.name) for item in tissue_classes),
        ]
        swatch_size = max(14, body_height)
        item_gap = 24
        row_height = max(swatch_size, body_height) + 10
        legend_rows: list[list[tuple[tuple[int, int, int], str, int]]] = [[]]
        row_width = 0
        for color, name in legend_items:
            text_width = int(probe_draw.textlength(name, font=body_font))
            item_width = swatch_size + 7 + text_width
            required = item_width if not legend_rows[-1] else item_gap + item_width
            if legend_rows[-1] and row_width + required > content_width - 2 * margin:
                legend_rows.append([])
                row_width = 0
                required = item_width
            legend_rows[-1].append((color, name, item_width))
            row_width += required
        legend_height = margin + body_height + 8 + len(legend_rows) * row_height + margin
        merged_size = (
            content_width,
            header_height + content_height + legend_height,
        )
        merged = Image.new(
            "RGB",
            merged_size,
            "white",
        )
        draw = ImageDraw.Draw(merged)
        y = margin
        for index, (line, line_height) in enumerate(
            zip(information_lines, information_heights)
        ):
            draw.text(
                (margin, y),
                line,
                fill="black",
                font=title_font if index == 0 else body_font,
            )
            y += line_height + 6
        panel_positions: list[tuple[int, int]] = []
        for panel_index, panel in enumerate(panels):
            if panel_index < 3:
                panel_x = panel_grid_x + panel_index * panel_size[0]
                panel_y = header_height
            else:
                panel_x = (
                    panel_grid_x
                    + panel_size[0] // 2
                    + (panel_index - 3) * panel_size[0]
                )
                panel_y = header_height + panel_size[1] + caption_block_height
            merged.paste(
                panel,
                (panel_x, panel_y),
            )
            panel_positions.append((panel_x, panel_y))
        for title_lines, (panel_x, panel_y) in zip(
            wrapped_panel_titles, panel_positions
        ):
            title_y = panel_y + panel_size[1] + caption_gap
            for line in title_lines:
                title_width = int(probe_draw.textlength(line, font=body_font))
                title_x = panel_x + (panel_size[0] - title_width) // 2
                draw.text((title_x, title_y), line, fill="black", font=body_font)
                title_y += body_height + caption_line_gap
        legend_top = header_height + content_height + margin
        draw.text((margin, legend_top), "Color legend:", fill="black", font=body_font)
        row_y = legend_top + body_height + 8
        for row in legend_rows:
            row_x = margin
            for color, name, item_width in row:
                draw.rectangle(
                    (
                        row_x,
                        row_y,
                        row_x + swatch_size,
                        row_y + swatch_size,
                    ),
                    fill=color,
                    outline=(80, 80, 80),
                    width=1,
                )
                draw.text(
                    (row_x + swatch_size + 7, row_y),
                    name,
                    fill="black",
                    font=body_font,
                )
                row_x += item_width + item_gap
            row_y += row_height
        merged_path = Path(merged_path)
        merged_path.parent.mkdir(parents=True, exist_ok=True)
        merged.save(merged_path, format="PNG", optimize=True)


def write_tiled_label_tiff(
    path: str | Path,
    coordinates_20x: np.ndarray,
    coarse_output_values: np.ndarray,
    fine_output_masks: Mapping[int, np.ndarray] | None,
    *,
    patch_extents_20x: np.ndarray,
    parent_width_20x: int,
    parent_height_20x: int,
    magnification: str,
    value_to_class: Mapping[int, str] | None = None,
    fine_probability_maps: Mapping[int, np.ndarray] | None = None,
    fine_masks_are_final: bool = False,
    fine_candidate_output_values: Mapping[int, np.ndarray] | None = None,
    fine_probability_threshold: float | None = None,
    fine_probability_thresholds_per_patch: Mapping[int, np.ndarray] | None = None,
    fine_context_size_20x: int | None = None,
    coordinates_40x: np.ndarray | None = None,
    patch_extents_40x: np.ndarray | None = None,
    parent_width_40x: int | None = None,
    parent_height_40x: int | None = None,
    output_mpp: float | None = None,
    tile_size: int = 512,
    background_output_value: int = 0,
    fine_segmentation_empty_area_label: int | None = None,
    fine_segmentation_empty_area_use_highest_probability: bool = False,
    fine_segmentation_empty_area_use_coarse_label: bool = False,
    fine_segmentation_empty_area_use_largest_predicted_area: bool = False,
    fine_segmentation_empty_area_coarse_output_values: np.ndarray | None = None,
    coarse_class_scores: np.ndarray | None = None,
    coarse_class_output_values: np.ndarray | None = None,
) -> Path:
    """Stream a compressed tiled BigTIFF label mask without a full RAM array.

    The inference grid is defined at 20x. A 40x output normally doubles that
    grid, but callers may supply exact native level-0 coordinates, extents and
    dimensions. Exact values avoid one-pixel errors when an odd-sized native
    WSI was downsampled to 20x. Following VISTA-Path, continuous per-class fine
    probabilities are resized bilinearly before thresholding and mutually
    exclusive class selection at the requested output size.
    """
    try:
        import tifffile
    except ImportError as error:
        raise RuntimeError(
            "TIFF mask export requires the 'tifffile' and 'imagecodecs' packages"
        ) from error
    if magnification not in {"20x", "40x"}:
        raise ValueError("magnification must be '20x' or '40x'")
    if tile_size < 16 or tile_size % 16:
        raise ValueError("tile_size must be a positive multiple of 16")
    if (
        fine_probability_threshold is not None
        and not 0 <= fine_probability_threshold <= 1
    ):
        raise ValueError("fine_probability_threshold must be between zero and one")
    if not 0 <= int(background_output_value) <= 255:
        raise ValueError("background_output_value must be between 0 and 255")
    background_output_value = int(background_output_value)
    fine_segmentation_empty_area_label = int(
        background_output_value
        if fine_segmentation_empty_area_label is None
        else fine_segmentation_empty_area_label
    )
    if not 0 <= fine_segmentation_empty_area_label <= 255:
        raise ValueError(
            "fine_segmentation_empty_area_label must be between 0 and 255"
        )
    if value_to_class is not None and (
        fine_segmentation_empty_area_label not in value_to_class
    ):
        raise ValueError(
            "fine_segmentation_empty_area_label must exist in value_to_class"
        )
    if sum(
        (
            bool(fine_segmentation_empty_area_use_coarse_label),
            bool(fine_segmentation_empty_area_use_highest_probability),
            bool(fine_segmentation_empty_area_use_largest_predicted_area),
        )
    ) > 1:
        raise ValueError(
            "Only one fine empty-area fallback policy can be enabled"
        )
    scale = 1 if magnification == "20x" else 2
    mpp = float(
        output_mpp
        if output_mpp is not None
        else (0.5 if magnification == "20x" else 0.25)
    )
    if not np.isfinite(mpp) or mpp <= 0:
        raise ValueError("output_mpp must be finite and positive")
    native_40x_values = (
        coordinates_40x,
        patch_extents_40x,
        parent_width_40x,
        parent_height_40x,
    )
    use_exact_40x_geometry = magnification == "40x" and any(
        value is not None for value in native_40x_values
    )
    if use_exact_40x_geometry and not all(
        value is not None for value in native_40x_values
    ):
        raise ValueError(
            "Exact 40x geometry requires coordinates_40x, patch_extents_40x, "
            "parent_width_40x and parent_height_40x together"
        )
    if use_exact_40x_geometry:
        coordinates = np.asarray(coordinates_40x, dtype=np.int64)
        extents = np.asarray(patch_extents_40x, dtype=np.int64)
        width = int(parent_width_40x)
        height = int(parent_height_40x)
    else:
        coordinates = np.asarray(coordinates_20x, dtype=np.int64) * scale
        extents = np.asarray(patch_extents_20x, dtype=np.int64) * scale
        width = int(parent_width_20x) * scale
        height = int(parent_height_20x) * scale
    coarse = np.asarray(coarse_output_values, dtype=np.uint8)
    fine_empty_coarse = (
        coarse
        if fine_segmentation_empty_area_coarse_output_values is None
        else np.asarray(
            fine_segmentation_empty_area_coarse_output_values,
            dtype=np.uint8,
        )
    )
    if coordinates.shape != (len(coarse), 2) or extents.shape != (len(coarse), 2):
        raise ValueError("coordinates, extents and coarse labels must align")
    if fine_empty_coarse.shape != coarse.shape:
        raise ValueError(
            "fine_segmentation_empty_area_coarse_output_values must align "
            "with coarse labels"
        )
    if width <= 0 or height <= 0:
        raise ValueError("parent mask dimensions must be positive")
    if (coarse_class_scores is None) != (coarse_class_output_values is None):
        raise ValueError(
            "coarse_class_scores and coarse_class_output_values must be supplied together"
        )
    class_scores: np.ndarray | None = None
    class_output_values: np.ndarray | None = None
    if coarse_class_scores is not None:
        class_scores = np.asarray(coarse_class_scores, dtype=np.float32)
        class_output_values = np.asarray(
            coarse_class_output_values, dtype=np.uint8
        )
        if class_scores.ndim != 2 or class_scores.shape[0] != len(coarse):
            raise ValueError("coarse_class_scores must have shape [patches, classes]")
        if class_output_values.shape != (class_scores.shape[1],):
            raise ValueError(
                "coarse_class_output_values must have one value per score class"
            )
        if not np.all(np.isfinite(class_scores)):
            raise ValueError("coarse_class_scores must contain only finite values")
    fine_output_masks = fine_output_masks or {}
    categorical_fine_masks = bool(fine_masks_are_final)
    fine_probability_maps = fine_probability_maps or {}
    fine_candidate_output_values = fine_candidate_output_values or {}
    scaled_fine: dict[int, np.ndarray] = {}
    fine_bounds: dict[int, tuple[int, int, int, int]] = {}
    for patch_index, mask in fine_output_masks.items():
        patch_index = int(patch_index)
        patch_x_20x, patch_y_20x = map(
            int, np.asarray(coordinates_20x, dtype=np.int64)[patch_index]
        )
        patch_width_20x, patch_height_20x = map(
            int, np.asarray(patch_extents_20x, dtype=np.int64)[patch_index]
        )
        context_width_20x = int(fine_context_size_20x or patch_width_20x)
        context_height_20x = int(fine_context_size_20x or patch_height_20x)
        if context_width_20x <= 0 or context_height_20x <= 0:
            raise ValueError("fine_context_size_20x must be positive")
        target_width = context_width_20x * scale
        target_height = context_height_20x * scale
        patch_x, patch_y = map(int, coordinates[patch_index])
        patch_width, patch_height = map(int, extents[patch_index])
        context_x = patch_x + (patch_width - target_width) // 2
        context_y = patch_y + (patch_height - target_height) // 2
        fine_bounds[patch_index] = (
            context_x,
            context_y,
            target_width,
            target_height,
        )
        if magnification == "40x" and not categorical_fine_masks:
            if patch_index not in fine_probability_maps:
                raise ValueError(
                    f"40x fine patch {patch_index} is missing VISTA-Path probabilities"
                )
            if patch_index not in fine_candidate_output_values:
                raise ValueError(
                    f"40x fine patch {patch_index} is missing candidate output values"
                )
            probabilities = np.asarray(
                fine_probability_maps[patch_index], dtype=np.float32
            )
            candidate_values = np.asarray(
                fine_candidate_output_values[patch_index], dtype=np.uint8
            )
            if probabilities.ndim != 3 or not probabilities.shape[0]:
                raise ValueError(
                    f"Fine probabilities {patch_index} have invalid shape "
                    f"{probabilities.shape}"
                )
            if candidate_values.shape != (probabilities.shape[0],):
                raise ValueError(
                    f"Fine candidate values {patch_index} do not align with "
                    "the probability channels"
                )
            resized_probabilities = resize_vistapath_probability_maps(
                probabilities,
                (target_width, target_height),
            )
            scaled_fine[patch_index] = merge_vistapath_probability_maps(
                resized_probabilities,
                candidate_values,
                fine_probability_threshold,
                (
                    int(fine_empty_coarse[patch_index])
                    if fine_segmentation_empty_area_use_coarse_label
                    else fine_segmentation_empty_area_label
                ),
                fill_empty_with_highest_probability=(
                    fine_segmentation_empty_area_use_highest_probability
                ),
                fill_empty_with_largest_predicted_area=(
                    fine_segmentation_empty_area_use_largest_predicted_area
                ),
                adaptive_thresholds=(fine_probability_thresholds_per_patch.get(patch_index) if fine_probability_thresholds_per_patch else None),
            ).astype(np.uint8)
        else:
            source = np.asarray(mask, dtype=np.int16)
            if source.ndim != 2 or not source.size:
                raise ValueError(
                    f"Fine mask {patch_index} has invalid shape {source.shape}"
                )
            scaled_fine[patch_index] = np.asarray(
                Image.fromarray(source.astype(np.int32), mode="I").resize(
                    (target_width, target_height),
                    resample=Image.Resampling.NEAREST,
                ),
                dtype=(
                    np.int16
                    if fine_segmentation_empty_area_use_coarse_label
                    else np.uint8
                ),
            )

    tile_columns = ceil(width / tile_size)
    tile_rows = ceil(height / tile_size)
    patches_by_tile: dict[tuple[int, int], list[int]] = {}
    for patch_index, ((x, y), (patch_width, patch_height)) in enumerate(
        zip(coordinates, extents)
    ):
        x, y = int(x), int(y)
        patch_width, patch_height = int(patch_width), int(patch_height)
        if x >= width or y >= height or x + patch_width <= 0 or y + patch_height <= 0:
            continue
        first_column = max(0, x // tile_size)
        last_column = min(tile_columns - 1, (x + patch_width - 1) // tile_size)
        first_row = max(0, y // tile_size)
        last_row = min(tile_rows - 1, (y + patch_height - 1) // tile_size)
        for tile_y in range(first_row, last_row + 1):
            for tile_x in range(first_column, last_column + 1):
                patches_by_tile.setdefault((tile_y, tile_x), []).append(patch_index)

    fine_by_tile: dict[tuple[int, int], list[int]] = {}
    # Sorted source-HDF5 row order is the deterministic processing order.
    # Later rows are painted later and therefore overwrite earlier crops,
    # including with output value zero.
    for patch_index in sorted(scaled_fine):
        x, y, patch_width, patch_height = fine_bounds[patch_index]
        if x >= width or y >= height or x + patch_width <= 0 or y + patch_height <= 0:
            continue
        first_column = max(0, x // tile_size)
        last_column = min(tile_columns - 1, (x + patch_width - 1) // tile_size)
        first_row = max(0, y // tile_size)
        last_row = min(tile_rows - 1, (y + patch_height - 1) // tile_size)
        for tile_y in range(first_row, last_row + 1):
            for tile_x in range(first_column, last_column + 1):
                fine_by_tile.setdefault((tile_y, tile_x), []).append(patch_index)

    def tiles():
        for tile_y in range(tile_rows):
            top = tile_y * tile_size
            for tile_x in range(tile_columns):
                left = tile_x * tile_size
                tile = np.full(
                    (tile_size, tile_size),
                    background_output_value,
                    dtype=np.uint8,
                )
                tile_patch_indices = patches_by_tile.get((tile_y, tile_x), ())
                score_sums = (
                    np.zeros(
                        (class_scores.shape[1], tile_size, tile_size),
                        dtype=np.float32,
                    )
                    if class_scores is not None
                    else None
                )
                coverage = (
                    np.zeros((tile_size, tile_size), dtype=np.uint32)
                    if class_scores is not None
                    else None
                )
                # First establish the complete coarse result. With class
                # scores, reproduce CONCH's uniform per-class overlap average.
                for patch_index in tile_patch_indices:
                    patch_x, patch_y = map(int, coordinates[patch_index])
                    patch_width, patch_height = map(int, extents[patch_index])
                    global_left = max(left, patch_x, 0)
                    global_top = max(top, patch_y, 0)
                    global_right = min(left + tile_size, patch_x + patch_width, width)
                    global_bottom = min(top + tile_size, patch_y + patch_height, height)
                    if global_right <= global_left or global_bottom <= global_top:
                        continue
                    tile_slice = (
                        slice(global_top - top, global_bottom - top),
                        slice(global_left - left, global_right - left),
                    )
                    if score_sums is None or coverage is None:
                        tile[tile_slice] = coarse[patch_index]
                    else:
                        score_sums[:, tile_slice[0], tile_slice[1]] += (
                            class_scores[patch_index, :, None, None]
                        )
                        coverage[tile_slice] += 1
                if score_sums is not None and coverage is not None:
                    covered = coverage > 0
                    if np.any(covered):
                        averaged_scores = (
                            score_sums[:, covered] / coverage[covered][None, :]
                        )
                        winning_classes = np.argmax(averaged_scores, axis=0)
                        tile[covered] = class_output_values[winning_classes]
                # Fine contexts are an overlay independent of the 224 grid.
                # Processing order defines overlap resolution: last crop wins.
                for patch_index in fine_by_tile.get((tile_y, tile_x), ()):
                    patch_x, patch_y, patch_width, patch_height = fine_bounds[
                        patch_index
                    ]
                    global_left = max(left, patch_x, 0)
                    global_top = max(top, patch_y, 0)
                    global_right = min(left + tile_size, patch_x + patch_width, width)
                    global_bottom = min(top + tile_size, patch_y + patch_height, height)
                    if global_right <= global_left or global_bottom <= global_top:
                        continue
                    tile_slice = (
                        slice(global_top - top, global_bottom - top),
                        slice(global_left - left, global_right - left),
                    )
                    patch_slice = (
                        slice(global_top - patch_y, global_bottom - patch_y),
                        slice(global_left - patch_x, global_right - patch_x),
                    )
                    fine_region = scaled_fine[patch_index][patch_slice]
                    if fine_segmentation_empty_area_use_coarse_label:
                        target_region = tile[tile_slice]
                        # Reset this crop to its routed patch's CONCH coarse
                        # label before painting VISTA-Path foreground pixels.
                        target_region[:] = fine_empty_coarse[patch_index]
                        valid = fine_region >= 0
                        target_region[valid] = fine_region[valid].astype(
                            np.uint8,
                            copy=False,
                        )
                    else:
                        tile[tile_slice] = fine_region
                yield tile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.unlink(missing_ok=True)
    description = json.dumps(
        {
            "axes": "YX",
            "mask_type": "categorical target-class labels",
            "magnification": magnification,
            "mpp_x": mpp,
            "mpp_y": mpp,
            "background_value": background_output_value,
            "coarse_overlap_policy": (
                "uniform per-class tile-score averaging followed by pixel-wise argmax"
                if class_scores is not None
                else "legacy stored patch order"
            ),
            "fine_mask_resampling": (
                "bilinear per-class probabilities before threshold and class "
                "merge by the official VISTA-Path area-overwrite rule"
                if not categorical_fine_masks and magnification == "40x"
                else (
                    "nearest-neighbor categorical mask from official inference.py"
                    if categorical_fine_masks and fine_output_masks
                    else "native categorical labels"
                )
            ),
            "fine_probability_threshold": (
                float(fine_probability_threshold)
                if fine_probability_threshold is not None
                else None
            ),
            "fine_probability_threshold_mode": (
                "fixed" if fine_probability_threshold is not None else "adaptive_otsu"
            ),
            "fine_context_size_20x": (
                int(fine_context_size_20x)
                if fine_context_size_20x is not None
                else None
            ),
            "fine_overlap_policy": "last stored patch row overwrites earlier crops",
            "fine_subthreshold_output_value": (
                "highest_probability_candidate"
                if fine_segmentation_empty_area_use_highest_probability
                else (
                    "routed_patch_raw_conch_label"
                    if fine_segmentation_empty_area_use_coarse_label
                    else (
                        "largest_predicted_area_candidate"
                        if fine_segmentation_empty_area_use_largest_predicted_area
                        else fine_segmentation_empty_area_label
                    )
                )
            ),
            "value_to_class": {
                str(value): name for value, name in (value_to_class or {}).items()
            },
        }
    )
    try:
        with tifffile.TiffWriter(temporary, bigtiff=True) as writer:
            writer.write(
                data=tiles(),
                shape=(height, width),
                dtype=np.uint8,
                tile=(tile_size, tile_size),
                compression="deflate",
                predictor=True,
                photometric="minisblack",
                description=description,
                resolution=(10000.0 / mpp, 10000.0 / mpp),
                resolutionunit="CENTIMETER",
                metadata=None,
            )
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return path


def write_full_ram_label_png(
    path: str | Path,
    coordinates_20x: np.ndarray,
    coarse_output_values: np.ndarray,
    fine_output_masks: Mapping[int, np.ndarray] | None,
    *,
    patch_extents_20x: np.ndarray,
    parent_width_20x: int,
    parent_height_20x: int,
    magnification: str,
    fine_context_size_20x: int | None = None,
    coordinates_40x: np.ndarray | None = None,
    patch_extents_40x: np.ndarray | None = None,
    parent_width_40x: int | None = None,
    parent_height_40x: int | None = None,
    background_output_value: int = 0,
    overlap_20x: int = 0,
    value_to_class: Mapping[int, str] | None = None,
) -> Path:
    """Build one full-resolution uint8 label mask in RAM and save it as PNG.

    This is the direct-write backend for the zero-overlap hybrid pipeline.
    It first paints each CONCH top-1 label over that patch's complete spatial
    extent, then paints final categorical VISTA-Path crops in ascending source
    row order. Later VISTA-Path crops overwrite every earlier value, including
    with label ``0``. At 40x, categorical masks are enlarged with nearest-
    neighbor interpolation so integer class labels cannot be blended.

    Unlike :func:`write_tiled_label_tiff`, this function deliberately owns one
    ``height * width`` byte NumPy array until PNG encoding has completed. It is
    therefore appropriate only when that full canvas comfortably fits in RAM.
    """
    if magnification not in {"20x", "40x"}:
        raise ValueError("magnification must be '20x' or '40x'")
    if int(overlap_20x) != 0:
        raise ValueError(
            "The full-RAM PNG backend requires zero-overlap CONCH patches; "
            "use the tiled BigTIFF backend for score-averaged overlapping patches"
        )
    background_output_value = int(background_output_value)
    if not 0 <= background_output_value <= 255:
        raise ValueError("background_output_value must be between 0 and 255")

    coordinates_20x = np.asarray(coordinates_20x, dtype=np.int64)
    patch_extents_20x = np.asarray(patch_extents_20x, dtype=np.int64)
    coarse_unchecked = np.asarray(coarse_output_values)
    if coarse_unchecked.ndim != 1 or (
        coarse_unchecked.size
        and (
            np.min(coarse_unchecked) < 0
            or np.max(coarse_unchecked) > 255
        )
    ):
        raise ValueError("coarse_output_values must be a one-dimensional uint8 label array")
    coarse = coarse_unchecked.astype(np.uint8, copy=False)
    if (
        coordinates_20x.shape != (len(coarse), 2)
        or patch_extents_20x.shape != (len(coarse), 2)
    ):
        raise ValueError("coordinates, extents and coarse labels must align")
    if np.any(patch_extents_20x <= 0):
        raise ValueError("patch extents must be positive")

    scale = 1 if magnification == "20x" else 2
    native_40x_values = (
        coordinates_40x,
        patch_extents_40x,
        parent_width_40x,
        parent_height_40x,
    )
    use_exact_40x_geometry = magnification == "40x" and any(
        value is not None for value in native_40x_values
    )
    if use_exact_40x_geometry and not all(
        value is not None for value in native_40x_values
    ):
        raise ValueError(
            "Exact 40x geometry requires coordinates_40x, patch_extents_40x, "
            "parent_width_40x and parent_height_40x together"
        )
    if use_exact_40x_geometry:
        coordinates = np.asarray(coordinates_40x, dtype=np.int64)
        extents = np.asarray(patch_extents_40x, dtype=np.int64)
        width = int(parent_width_40x)
        height = int(parent_height_40x)
    else:
        coordinates = coordinates_20x * scale
        extents = patch_extents_20x * scale
        width = int(parent_width_20x) * scale
        height = int(parent_height_20x) * scale
    if coordinates.shape != (len(coarse), 2) or extents.shape != (len(coarse), 2):
        raise ValueError("target coordinates, extents and coarse labels must align")
    if width <= 0 or height <= 0:
        raise ValueError("parent mask dimensions must be positive")

    try:
        merged_mask = np.full(
            (height, width),
            background_output_value,
            dtype=np.uint8,
        )
    except MemoryError as error:
        required_gib = height * width / 1024**3
        raise MemoryError(
            f"The {width}x{height} uint8 mask needs at least {required_gib:.2f} GiB "
            "of contiguous RAM before PNG encoder overhead"
        ) from error

    # Stage 1: direct non-overlapping CONCH patch writes.
    for patch_index, ((x, y), (patch_width, patch_height)) in enumerate(
        zip(coordinates, extents)
    ):
        x, y = int(x), int(y)
        patch_width, patch_height = int(patch_width), int(patch_height)
        left = max(0, x)
        top = max(0, y)
        right = min(width, x + patch_width)
        bottom = min(height, y + patch_height)
        if right > left and bottom > top:
            merged_mask[top:bottom, left:right] = coarse[patch_index]

    # Stage 2: full-context categorical VISTA-Path crops overwrite CONCH.
    for patch_index in sorted(fine_output_masks or {}):
        patch_index = int(patch_index)
        if not 0 <= patch_index < len(coarse):
            raise ValueError(f"Fine-mask patch index {patch_index} is out of range")
        source = np.asarray(fine_output_masks[patch_index])
        if source.ndim != 2 or not source.size:
            raise ValueError(
                f"Fine mask {patch_index} has invalid shape {source.shape}"
            )
        if np.min(source) < 0 or np.max(source) > 255:
            raise ValueError(
                f"Fine mask {patch_index} contains labels outside uint8 range"
            )
        patch_width_20x, patch_height_20x = map(
            int, patch_extents_20x[patch_index]
        )
        context_width_20x = int(fine_context_size_20x or patch_width_20x)
        context_height_20x = int(fine_context_size_20x or patch_height_20x)
        if context_width_20x <= 0 or context_height_20x <= 0:
            raise ValueError("fine_context_size_20x must be positive")
        target_width = context_width_20x * scale
        target_height = context_height_20x * scale
        patch_x, patch_y = map(int, coordinates[patch_index])
        patch_width, patch_height = map(int, extents[patch_index])
        context_x = patch_x + (patch_width - target_width) // 2
        context_y = patch_y + (patch_height - target_height) // 2
        if source.shape != (target_height, target_width):
            source = np.asarray(
                Image.fromarray(source.astype(np.uint8), mode="L").resize(
                    (target_width, target_height),
                    resample=Image.Resampling.NEAREST,
                ),
                dtype=np.uint8,
            )
        else:
            source = source.astype(np.uint8, copy=False)
        left = max(0, context_x)
        top = max(0, context_y)
        right = min(width, context_x + target_width)
        bottom = min(height, context_y + target_height)
        if right <= left or bottom <= top:
            continue
        merged_mask[top:bottom, left:right] = source[
            top - context_y : bottom - context_y,
            left - context_x : right - context_x,
        ]

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".partial" + path.suffix)
    temporary.unlink(missing_ok=True)
    png_info = PngImagePlugin.PngInfo()
    png_info.add_text(
        "segmentation_metadata",
        json.dumps(
            {
                "axes": "YX",
                "mask_type": "categorical target-class labels",
                "magnification": magnification,
                "background_value": background_output_value,
                "coarse_overlap_policy": "direct zero-overlap CONCH top-1 patch writes",
                "fine_overlap_policy": "last stored patch row overwrites earlier crops",
                "fine_mask_resampling": "nearest-neighbor categorical labels",
                "value_to_class": {
                    str(value): name
                    for value, name in (value_to_class or {}).items()
                },
            }
        ),
    )
    try:
        # Compression level 1 is lossless but favors mask-generation speed.
        Image.fromarray(merged_mask, mode="L").save(
            temporary,
            format="PNG",
            pnginfo=png_info,
            compress_level=1,
            optimize=False,
        )
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return path

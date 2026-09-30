"""Per-WSI timing, source-size inspection, and durable timing reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import json
import os

from ..common.data.records import ParentPatchBatch


TIMING_FIELD_EXPLANATIONS = {
    "tissue_detection_seconds": (
        "Opening the WSI, constructing/loading the selected TRIDENT tissue "
        "segmenter, and running tissue segmentation to produce tissue contours."
    ),
    "tiling_seconds": (
        "Extracting tissue coordinates, calculating coordinates/grid positions, "
        "building patch records and optional patch-image dumping. The parallel "
        "TRIDENT tile-reading and preprocessing pipeline used for CONCH is "
        "included in encoding_seconds and subtracted here."
    ),
    "encoding_seconds": (
        "The original-TRIDENT-style feature-feeding stage: parallel retained-tile "
        "reading through WSIPatcherDataset/DataLoader, CONCH preprocessing, moving "
        "batches to the GPU, computing original/projected embeddings and attention, "
        "and copying results back to CPU arrays."
    ),
    "coarse_segmentation_seconds": (
        "Raw CONCH target scoring, coarse-label assignment, "
        "attention summaries, routing measurements, deterministic routing rules, "
        "caps, ranking and candidate-class selection."
    ),
    "fine_segmentation_seconds": (
        "VISTA-Path processing of eligible routed patches, including patch "
        "loading, preprocessing, inference, probability/mask generation, OOM "
        "retries and fallback handling."
    ),
    "mask_generation_seconds": (
        "Sum of final slide-wide PNG or BigTIFF mask generation times for all "
        "requested magnifications. Includes label-map reconstruction and lossless "
        "mask encoding. Already included in output_writing_seconds."
    ),
    "mask_generation_seconds_by_magnification": (
        "Final slide-wide PNG or BigTIFF mask generation time for each requested "
        "magnification, such as 20x and 40x. A magnification not requested has "
        "no entry."
    ),
    "output_writing_seconds": (
        "Writing final inference HDF5, reconstructing and encoding requested PNG "
        "or BigTIFF WSI masks, writing PNG visualizations, and updating the "
        "TRIDENT WSI state."
    ),
    "total_processing_seconds": (
        "Tissue detection + tiling + encoding + everything after raw WSI "
        "preparation, including coarse processing, fine processing and output "
        "writing."
    ),
}

TIMING_README_FILENAME = "README.md"


def _timing_readme_text() -> str:
    """Return human-readable documentation for per-WSI timing JSON files."""
    field_rows = "\n".join(
        f"| `{name}` | {explanation} |"
        for name, explanation in TIMING_FIELD_EXPLANATIONS.items()
    )
    return f"""# Per-WSI processing-time reports

Every JSON file below this directory records processing measurements for one
source WSI. Its path mirrors the WSI's path relative to the input `--wsi_dir`.
For example, `cohort/patient.svs` is reported as `cohort/patient.json`.

## Identity, size and workload fields

| Field | Meaning |
|---|---|
| `wsi_relative_path` | Source WSI path relative to the input WSI directory. |
| `wsi_file_size_in_gigabytes` | Source WSI file size in decimal gigabytes (`bytes / 1,000,000,000`). |
| `wsi_width_pixels` | Original level-0 WSI width in pixels. |
| `wsi_height_pixels` | Original level-0 WSI height in pixels. |
| `patch_count` | Number of tissue patches retained and processed. |
| `routed_patch_count` | Number of patches retained by the general routing rules. |
| `fine_segmented_patch_count` | Number of patches whose fine-segmentation status is successful. |

## Timing fields

All timing values are wall-clock seconds.

| Field | Exact measurement |
|---|---|
{field_rows}

The major pipeline stages represented in
`total_processing_seconds` run sequentially, although GPU synchronization and
worker activity are included in the measured wall-clock durations.
"""


def _write_timing_readme(output_root: str | Path) -> None:
    """Atomically write the shared per-WSI timing-report documentation."""
    directory = Path(output_root) / "timings_per_parent"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / TIMING_README_FILENAME
    temporary = path.with_name(f"{path.name}.partial.{os.getpid()}")
    temporary.write_text(_timing_readme_text(), encoding="utf-8")
    temporary.replace(path)


@dataclass
class WSIProcessingTiming:
    """Runtime and size measurements for one parent WSI.

    All durations are wall-clock seconds. ``total_processing_seconds`` covers
    raw preparation, model processing, and output serialization.
    """

    wsi_relative_path: str
    wsi_file_size_in_gigabytes: float | None
    wsi_width_pixels: int | None
    wsi_height_pixels: int | None
    patch_count: int
    routed_patch_count: int
    fine_segmented_patch_count: int
    tissue_detection_seconds: float | None
    tiling_seconds: float | None
    encoding_seconds: float | None
    coarse_segmentation_seconds: float
    fine_segmentation_seconds: float
    mask_generation_seconds: float
    mask_generation_seconds_by_magnification: dict[str, float]
    output_writing_seconds: float
    total_processing_seconds: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON/CSV-compatible mapping."""
        return asdict(self)


def _resolve_parent_file(batch: ParentPatchBatch, dataset_root: str | Path) -> Path | None:
    """Locate the source parent without assuming archived paths are portable."""
    if not batch.records:
        return None
    record = batch.records[0]
    root = Path(dataset_root)
    values = [
        record.metadata.get("original_parent_path"),
        record.parent_path,
        record.parent_name,
    ]
    candidates: list[Path] = []
    for value in values:
        if not value:
            continue
        path = Path(str(value)).expanduser()
        candidates.append(path)
        if not path.is_absolute():
            candidates.append(root / path)
            candidates.append(root / path.name)
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate.resolve()
        except OSError:
            continue
    return None


def inspect_parent_size(
    batch: ParentPatchBatch,
    dataset_root: str | Path,
) -> dict[str, Any]:
    """Return source file size in GB and WSI dimensions when discoverable.

    Manifest dimensions are preferred. When absent, the spatial patch extent is
    used as an estimate; sparse retained-tissue patches do not necessarily cover
    the complete WSI canvas.
    """
    parent_file = _resolve_parent_file(batch, dataset_root)
    file_size = None
    if parent_file is not None:
        try:
            file_size = int(parent_file.stat().st_size)
        except OSError:
            file_size = None

    level0_width = next(
        (
            item.metadata.get("wsi_level0_width")
            for item in batch.records
            if item.metadata.get("wsi_level0_width")
        ),
        None,
    )
    level0_height = next(
        (
            item.metadata.get("wsi_level0_height")
            for item in batch.records
            if item.metadata.get("wsi_level0_height")
        ),
        None,
    )
    width = level0_width or next(
        (item.parent_width for item in batch.records if item.parent_width), None
    )
    height = level0_height or next(
        (item.parent_height for item in batch.records if item.parent_height), None
    )
    if (width is None or height is None) and batch.records:
        coordinates = batch.spatial_coordinates()
        if width is None:
            width = max(
                int(x)
                + int(
                    record.metadata.get("original_tile_width")
                    or record.metadata.get("output_tile_width")
                    or 224
                )
                for record, (x, _) in zip(batch.records, coordinates)
            )
        if height is None:
            height = max(
                int(y)
                + int(
                    record.metadata.get("original_tile_height")
                    or record.metadata.get("output_tile_height")
                    or 224
                )
                for record, (_, y) in zip(batch.records, coordinates)
            )

    root = Path(dataset_root).expanduser().resolve()
    if parent_file is not None:
        try:
            relative_path = parent_file.relative_to(root)
        except ValueError:
            relative_path = Path(parent_file.name)
    elif batch.records:
        record_path = Path(batch.records[0].parent_path)
        relative_path = (
            record_path if not record_path.is_absolute() else Path(record_path.name)
        )
    else:
        relative_path = Path("unknown_wsi")

    return {
        "wsi_relative_path": relative_path.as_posix(),
        "wsi_file_size_in_gigabytes": (
            file_size / 1_000_000_000 if file_size is not None else None
        ),
        "wsi_width_pixels": width,
        "wsi_height_pixels": height,
    }


def write_wsi_timing(output_root: str | Path, timing: WSIProcessingTiming) -> None:
    """Atomically write one self-contained per-WSI timing JSON."""
    root = Path(output_root)
    _write_timing_readme(root)
    relative_path = Path(timing.wsi_relative_path)
    if relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("wsi_relative_path must remain below the WSI input root")
    json_path = (
        root / "timings_per_parent" / relative_path
    ).with_suffix(".json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_json = json_path.with_suffix(".json.partial")
    temporary_json.write_text(
        json.dumps(timing.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary_json.replace(json_path)

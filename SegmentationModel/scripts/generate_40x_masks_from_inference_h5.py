#!/usr/bin/env python3
"""Generate exact native-geometry 40x masks from saved inference HDF5 files.

This is an output-only post-processing utility. It does not rerun TRIDENT,
CONCH, routing, or VISTA-Path. Final categorical VISTA-Path masks are
loaded from each per-WSI HDF5, resized to the 40x context with nearest-neighbor
interpolation, and combined with coarse labels using the pipeline's
deterministic last-crop-wins policy.
"""

from __future__ import annotations

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import json

import h5py
import numpy as np

from SegmentationModel.inference.reconstruction import write_tiled_label_tiff


@dataclass(frozen=True)
class GeneratedMask:
    """Summary returned by one worker after writing and validating a mask."""

    name: str
    seconds: float
    bytes: int
    skipped: bool


def _text(value: object) -> str:
    """Normalize HDF5 byte strings and Python strings."""
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _native_wsi_geometry(path: Path) -> tuple[int, int, float]:
    """Read exact level-0 dimensions and MPP without decoding WSI pixels."""
    import openslide

    with openslide.OpenSlide(str(path)) as slide:
        width, height = map(int, slide.dimensions)
        mpp_text = slide.properties.get(openslide.PROPERTY_NAME_MPP_X)
    if mpp_text is None:
        raise ValueError(f"Source WSI has no MPP metadata: {path}")
    mpp = float(mpp_text)
    if not np.isfinite(mpp) or mpp <= 0:
        raise ValueError(f"Source WSI has invalid MPP {mpp_text!r}: {path}")
    return width, height, mpp


def _valid_existing_tiff(path: Path, width: int, height: int) -> bool:
    """Return whether an existing TIFF has the expected exact native shape."""
    if not path.is_file():
        return False
    import tifffile

    try:
        with tifffile.TiffFile(path) as handle:
            page = handle.pages[0]
            return tuple(page.shape) == (height, width) and page.dtype == np.uint8
    except Exception:
        return False


def _generate_one(
    h5_path_text: str,
    output_directory_text: str,
    patch_size_20x: int,
    fine_context_size_20x: int,
) -> GeneratedMask:
    """Reconstruct one 40x BigTIFF from a completed inference HDF5."""
    started = perf_counter()
    h5_path = Path(h5_path_text)
    output_directory = Path(output_directory_text)
    output_path = output_directory / f"{h5_path.stem}.tif"

    with h5py.File(h5_path, "r") as handle:
        source_wsi = Path(_text(handle.attrs["parent_file_path"]))
        value_to_class = {
            int(value): str(name)
            for value, name in json.loads(
                _text(handle.attrs["output_mask_value_to_class_json"])
            ).items()
        }
        background_value = int(handle.attrs["background_output_value"])
        fine_context_size_20x = int(
            handle.attrs.get("fine_context_size_20x", fine_context_size_20x)
        )
        coordinates_20x = np.asarray(handle["level_coords"], dtype=np.int64)
        coordinates_40x = np.asarray(handle["coords"], dtype=np.int64)
        coarse_labels = np.asarray(
            handle["coarse_segmentation_label"], dtype=np.uint8
        )
        fine_indices = np.asarray(
            handle["indices_of_fine_segmented_patches"], dtype=np.int64
        )
        stored_masks = np.asarray(
            handle["final_fine_segmentation_masks_as_multi_class_labels"],
            dtype=np.int16,
        )

    native_width, native_height, native_mpp = _native_wsi_geometry(source_wsi)
    if _valid_existing_tiff(output_path, native_width, native_height):
        return GeneratedMask(
            output_path.name,
            perf_counter() - started,
            output_path.stat().st_size,
            True,
        )

    patch_count = len(coarse_labels)
    if coordinates_20x.shape != (patch_count, 2):
        raise ValueError(f"20x coordinates do not align in {h5_path}")
    if coordinates_40x.shape != (patch_count, 2):
        raise ValueError(f"40x coordinates do not align in {h5_path}")
    if stored_masks.shape[0] != len(fine_indices):
        raise ValueError(f"Fine masks do not align in {h5_path}")

    fine_masks = {
        int(patch_index): stored_masks[row]
        for row, patch_index in enumerate(fine_indices)
    }

    extents_20x = np.full((patch_count, 2), patch_size_20x, dtype=np.int64)
    extents_40x = np.full((patch_count, 2), patch_size_20x * 2, dtype=np.int64)
    write_tiled_label_tiff(
        output_path,
        coordinates_20x,
        coarse_labels,
        fine_masks,
        patch_extents_20x=extents_20x,
        parent_width_20x=(native_width + 1) // 2,
        parent_height_20x=(native_height + 1) // 2,
        magnification="40x",
        value_to_class=value_to_class,
        fine_context_size_20x=fine_context_size_20x,
        coordinates_40x=coordinates_40x,
        patch_extents_40x=extents_40x,
        parent_width_40x=native_width,
        parent_height_40x=native_height,
        output_mpp=native_mpp,
        background_output_value=background_value,
    )
    if not _valid_existing_tiff(output_path, native_width, native_height):
        raise RuntimeError(f"Generated TIFF failed validation: {output_path}")

    # Keep the final HDF5 provenance accurate after successful generation.
    with h5py.File(h5_path, "r+") as handle:
        outputs = json.loads(_text(handle.attrs["tif_mask_outputs_json"]))
        handle.attrs["tif_mask_outputs_json"] = json.dumps(
            list(dict.fromkeys([*outputs, "40x"]))
        )

    return GeneratedMask(
        output_path.name,
        perf_counter() - started,
        output_path.stat().st_size,
        False,
    )


def main() -> int:
    """Parse arguments, generate masks concurrently, and report failures."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--h5-directory", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--patch-size-20x", type=int, default=224)
    parser.add_argument("--fine-context-size-20x", type=int, default=512)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.patch_size_20x < 1 or args.fine_context_size_20x < 1:
        parser.error("Patch and context sizes must be positive")

    h5_paths = sorted(args.h5_directory.glob("*.h5"))
    if not h5_paths:
        parser.error(f"No HDF5 files found in {args.h5_directory}")
    args.output_directory.mkdir(parents=True, exist_ok=True)
    failures: list[tuple[str, str]] = []
    completed = 0
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _generate_one,
                str(path),
                str(args.output_directory),
                args.patch_size_20x,
                args.fine_context_size_20x,
            ): path
            for path in h5_paths
        }
        for future in as_completed(futures):
            path = futures[future]
            try:
                result = future.result()
            except Exception as error:
                failures.append((path.name, f"{type(error).__name__}: {error}"))
                print(
                    f"FAILED [{len(failures)}]: {path.name}: "
                    f"{type(error).__name__}: {error}",
                    flush=True,
                )
                continue
            completed += 1
            action = "validated existing" if result.skipped else "generated"
            print(
                f"[{completed}/{len(h5_paths)}] {action}: {result.name}; "
                f"{result.seconds:.1f}s; {result.bytes / 2**20:.1f} MiB",
                flush=True,
            )

    if failures:
        print(f"40x generation FAILED for {len(failures)} WSI(s)", flush=True)
        return 1
    print(f"40x generation PASSED for {completed} WSI(s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Download the official BCSS ROI images and masks at 40x and 20x.

The implementation follows the public BCSS downloader: RGB regions come from
the HistomicsTK API, source masks come from the Figshare links in
``meta/roiBounds.csv``, and masks are resized to their RGB counterparts with
nearest-neighbour interpolation. The official downloader formats requested
millimetres per pixel to four decimal places; this script intentionally keeps
that behavior so its output dimensions match the BCSS data used by this
project's experiments.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from io import BytesIO, StringIO
import json
from pathlib import Path
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

try:
    import numpy as np
    from PIL import Image
    from skimage.transform import resize
except ModuleNotFoundError as error:
    raise SystemExit(
        "BCSS download dependencies are missing. Install the repository runtime "
        "requirements first:\n"
        "  python -m pip install -r SegmentationModel/requirements.txt\n"
        f"Missing module: {error.name}"
    ) from error


BCSS_REPOSITORY = "https://github.com/PathologyDataScience/BCSS"
BCSS_COMMIT = "3c49d554497dd896cd02ffe382503ef4ce28b1c1"
ROI_BOUNDS_URL = (
    "https://raw.githubusercontent.com/PathologyDataScience/BCSS/"
    f"{BCSS_COMMIT}/meta/roiBounds.csv"
)
API_ROOT = "https://demo.kitware.com/histomicstk/api/v1"
SOURCE_FOLDER_ID = "5bbdeba3e629140048d017bb"
EXPECTED_ROI_COUNT = 151
USER_AGENT = "segmentation-model-final BCSS downloader/1.0"
PRINT_LOCK = threading.Lock()


@dataclass(frozen=True)
class Resolution:
    name: str
    mpp: float
    root: Path

    @property
    def image_directory(self) -> Path:
        return self.root / "images"

    @property
    def mask_directory(self) -> Path:
        return self.root / "masks"


@dataclass(frozen=True)
class Region:
    roi_name: str
    slide_short_name: str
    item_id: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int
    mask_url: str

    def filename(self, mpp: float) -> str:
        return (
            f"{self.roi_name}_xmin{self.xmin}_ymin{self.ymin}_"
            f"MPP-{mpp:.4f}.png"
        )


def _print(message: str) -> None:
    with PRINT_LOCK:
        print(message, flush=True)


def _fetch_bytes(url: str, *, timeout: float, retries: int) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                return response.read()
        except (HTTPError, URLError, TimeoutError, ConnectionError) as error:
            if attempt == retries:
                raise RuntimeError(
                    f"Failed to download {url} after {retries} attempts: {error}"
                ) from error
            delay = min(30.0, 2.0 ** (attempt - 1))
            _print(
                f"Request failed ({attempt}/{retries}) for {url}; "
                f"retrying in {delay:.0f} seconds: {error}"
            )
            time.sleep(delay)
    raise AssertionError("unreachable")


def _fetch_json(url: str, *, timeout: float, retries: int) -> Any:
    payload = _fetch_bytes(url, timeout=timeout, retries=retries)
    return json.loads(payload.decode("utf-8"))


def _load_regions(*, timeout: float, retries: int) -> list[Region]:
    metadata = _fetch_bytes(ROI_BOUNDS_URL, timeout=timeout, retries=retries)
    rows = list(csv.DictReader(StringIO(metadata.decode("utf-8-sig"))))
    if len(rows) != EXPECTED_ROI_COUNT:
        raise RuntimeError(
            f"Official ROI metadata contains {len(rows)} rows; "
            f"expected {EXPECTED_ROI_COUNT}."
        )

    item_query = urlencode({"folderId": SOURCE_FOLDER_ID, "limit": 1_000_000})
    items = _fetch_json(
        f"{API_ROOT}/item?{item_query}", timeout=timeout, retries=retries
    )
    if not isinstance(items, list):
        raise RuntimeError("HistomicsTK item response is not a list")

    item_ids: dict[str, str] = {}
    for item in items:
        name = str(item.get("name", ""))
        item_id = str(item.get("_id", ""))
        if not name or not item_id:
            continue
        short_name = name[:12]
        previous = item_ids.get(short_name)
        if previous is not None and previous != item_id:
            raise RuntimeError(f"Duplicate HistomicsTK slide prefix: {short_name}")
        item_ids[short_name] = item_id

    regions: list[Region] = []
    missing_slides: list[str] = []
    for row in rows:
        roi_name = str(row.get("", "")).strip()
        slide_short_name = roi_name[:12]
        item_id = item_ids.get(slide_short_name)
        if item_id is None:
            missing_slides.append(slide_short_name)
            continue
        try:
            regions.append(
                Region(
                    roi_name=roi_name,
                    slide_short_name=slide_short_name,
                    item_id=item_id,
                    xmin=int(float(row["xmin"])),
                    ymin=int(float(row["ymin"])),
                    xmax=int(float(row["xmax"])),
                    ymax=int(float(row["ymax"])),
                    mask_url=str(row["mask_link"]).strip(),
                )
            )
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(f"Invalid ROI metadata row: {row}") from error

    if missing_slides:
        raise RuntimeError(
            "HistomicsTK is missing slides referenced by the official metadata: "
            + ", ".join(sorted(missing_slides))
        )
    if len({region.roi_name for region in regions}) != EXPECTED_ROI_COUNT:
        raise RuntimeError("Official BCSS ROI identifiers are not unique")
    return regions


def _region_url(region: Region, mpp: float) -> str:
    # Preserve the official downloader's four-decimal millimetre formatting.
    millimetres_per_pixel = f"{0.001 * mpp:.4f}"
    query = urlencode(
        {
            "left": region.xmin,
            "right": region.xmax,
            "top": region.ymin,
            "bottom": region.ymax,
            "mm_x": millimetres_per_pixel,
            "mm_y": millimetres_per_pixel,
        }
    )
    return f"{API_ROOT}/item/{region.item_id}/tiles/region?{query}"


def _decoded_image(payload: bytes, *, rgb: bool) -> Image.Image:
    with Image.open(BytesIO(payload)) as source:
        image = source.convert("RGB") if rgb else source.copy()
        image.load()
    return image


def _mask_array(payload: bytes) -> np.ndarray:
    with Image.open(BytesIO(payload)) as source:
        values = np.asarray(source).copy()
    if values.ndim == 3:
        channels = values[..., :3]
        if not np.array_equal(channels[..., 0], channels[..., 1]) or not np.array_equal(
            channels[..., 0], channels[..., 2]
        ):
            raise RuntimeError("BCSS source mask unexpectedly contains RGB colors")
        values = channels[..., 0]
    if values.ndim != 2:
        raise RuntimeError(f"BCSS source mask has invalid shape {values.shape}")
    return values.astype(np.uint8, copy=False)


def _png_size(path: Path) -> tuple[int, int] | None:
    if not path.is_file() or path.stat().st_size == 0:
        return None
    try:
        with Image.open(path) as image:
            size = image.size
            image.verify()
        return size
    except (OSError, ValueError):
        return None


def _atomic_save(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    try:
        image.save(temporary, format="PNG")
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _process_region(
    region: Region,
    resolutions: tuple[Resolution, ...],
    *,
    overwrite: bool,
    timeout: float,
    retries: int,
    ordinal: int,
    total: int,
) -> tuple[int, int]:
    pending: list[tuple[Resolution, Path, Path, bool, tuple[int, int] | None]] = []
    for resolution in resolutions:
        filename = region.filename(resolution.mpp)
        image_path = resolution.image_directory / filename
        mask_path = resolution.mask_directory / filename
        image_size = None if overwrite else _png_size(image_path)
        mask_size = None if overwrite else _png_size(mask_path)
        pair_complete = image_size is not None and image_size == mask_size
        if not pair_complete:
            pending.append(
                (resolution, image_path, mask_path, image_size is None, image_size)
            )

    if not pending:
        _print(f"[{ordinal:03d}/{total}] Reusing {region.roi_name}")
        return len(resolutions), 0

    _print(f"[{ordinal:03d}/{total}] Downloading {region.roi_name}")
    source_mask: np.ndarray | None = None
    completed = 0
    for resolution, image_path, mask_path, needs_image, image_size in pending:
        if needs_image:
            image_payload = _fetch_bytes(
                _region_url(region, resolution.mpp),
                timeout=timeout,
                retries=retries,
            )
            rgb = _decoded_image(image_payload, rgb=True)
            image_size = rgb.size
            _atomic_save(rgb, image_path)
        if image_size is None:
            raise RuntimeError(f"Could not determine RGB dimensions for {image_path}")

        if source_mask is None:
            source_mask = _mask_array(
                _fetch_bytes(region.mask_url, timeout=timeout, retries=retries)
            )
        width, height = image_size
        resized_mask = resize(
            source_mask,
            output_shape=(height, width),
            order=0,
            preserve_range=True,
            anti_aliasing=False,
        ).astype(np.uint8, copy=False)
        _atomic_save(Image.fromarray(resized_mask), mask_path)
        completed += 1
    return len(resolutions) - len(pending), completed


def _write_manifest(root: Path, resolution: Resolution, regions: list[Region]) -> None:
    manifest = {
        "dataset": "BCSS",
        "source_repository": BCSS_REPOSITORY,
        "source_commit": BCSS_COMMIT,
        "roi_metadata": ROI_BOUNDS_URL,
        "histomicstk_api": API_ROOT,
        "nominal_magnification": resolution.name,
        "configured_microns_per_pixel": resolution.mpp,
        "official_api_mm_per_pixel_string": f"{0.001 * resolution.mpp:.4f}",
        "roi_count": len(regions),
        "image_directory": "images",
        "mask_directory": "masks",
        "mask_interpolation": "nearest-neighbour (skimage order=0)",
        "roi_names": [region.roi_name for region in regions],
    }
    path = root / "download_manifest.json"
    temporary = path.with_suffix(path.suffix + ".partial")
    try:
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _parse_arguments() -> argparse.Namespace:
    repository_root = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(
        description=(
            "Download all 151 official BCSS ROI image/mask pairs at nominal "
            "40x (MPP=0.25) and 20x (MPP=0.50)."
        )
    )
    parser.add_argument(
        "--bcss-40x-root",
        type=Path,
        default=repository_root / "SegmentationModel/datasets/BCSS_40X",
        help="40x dataset root (default: %(default)s)",
    )
    parser.add_argument(
        "--bcss-20x-root",
        type=Path,
        default=repository_root / "SegmentationModel/datasets/BCSS_20X",
        help="20x dataset root (default: %(default)s)",
    )
    parser.add_argument(
        "--only",
        choices=("both", "40x", "20x"),
        default="both",
        help="Download both resolutions by default.",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout-seconds", type=float, default=600.0)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Redownload valid existing image/mask pairs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate official metadata and API mappings without downloading ROIs.",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")
    if args.retries < 1:
        parser.error("--retries must be at least 1")
    return args


def main() -> int:
    args = _parse_arguments()
    regions = _load_regions(timeout=args.timeout_seconds, retries=args.retries)
    available = {
        "40x": Resolution("40x", 0.25, args.bcss_40x_root.expanduser().resolve()),
        "20x": Resolution("20x", 0.50, args.bcss_20x_root.expanduser().resolve()),
    }
    selected_names = ("40x", "20x") if args.only == "both" else (args.only,)
    resolutions = tuple(available[name] for name in selected_names)

    print("Official BCSS ROI downloader")
    print(f"Source: {BCSS_REPOSITORY} @ {BCSS_COMMIT[:8]}")
    print(f"ROIs:   {len(regions)}")
    for resolution in resolutions:
        print(f"{resolution.name}:    {resolution.root}")
    if args.dry_run:
        print("Dry run complete: official metadata and all slide mappings are valid.")
        return 0

    for resolution in resolutions:
        resolution.image_directory.mkdir(parents=True, exist_ok=True)
        resolution.mask_directory.mkdir(parents=True, exist_ok=True)

    reused = 0
    downloaded = 0
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _process_region,
                region,
                resolutions,
                overwrite=args.overwrite,
                timeout=args.timeout_seconds,
                retries=args.retries,
                ordinal=index,
                total=len(regions),
            ): region
            for index, region in enumerate(regions, start=1)
        }
        for future in as_completed(futures):
            region = futures[future]
            try:
                reused_count, downloaded_count = future.result()
                reused += reused_count
                downloaded += downloaded_count
            except BaseException as error:
                failures.append(f"{region.roi_name}: {error}")
                _print(f"ERROR {region.roi_name}: {error}")

    if failures:
        print("\nDownload failed for the following ROIs:", file=sys.stderr)
        for failure in failures:
            print(f"  {failure}", file=sys.stderr)
        print("Rerun the command to retry incomplete files.", file=sys.stderr)
        return 1

    invalid: list[Path] = []
    for resolution in resolutions:
        for region in regions:
            filename = region.filename(resolution.mpp)
            image_path = resolution.image_directory / filename
            mask_path = resolution.mask_directory / filename
            image_size = _png_size(image_path)
            if image_size is None or image_size != _png_size(mask_path):
                invalid.extend((image_path, mask_path))
        _write_manifest(resolution.root, resolution, regions)
    if invalid:
        print("Downloaded output validation failed:", file=sys.stderr)
        for path in invalid:
            print(f"  {path}", file=sys.stderr)
        return 1

    print("\nDownload complete.")
    print(f"Reused complete resolution pairs: {reused}")
    print(f"Downloaded resolution pairs:      {downloaded}")
    for resolution in resolutions:
        print(
            f"{resolution.name}: {resolution.image_directory} and "
            f"{resolution.mask_directory}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

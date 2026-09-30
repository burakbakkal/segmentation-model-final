#!/usr/bin/env python3
"""Prepare corrected CAMELYON+ labels, annotations, and compatible mask files.

The script never modifies source CAMELYON16/CAMELYON17 files.  It matches the
official CAMELYON+ label tables and XML files to locally available WSIs,
records annotation differences, and optionally creates separate 40x and 20x
categorical masks with the existing project convention:

    0 = background/outside tissue, 1 = normal tissue, 2 = tumor

For a slide whose tumor annotation is unchanged, the 40x output is a hard link
to the existing pyramidal reference mask.  Changed slides are streamed tile by
tile: existing tumor pixels are first changed to normal tissue and corrected
CAMELYON+ tumor/exclusion polygons are then painted.  The 20x masks are streamed
from level 1 of the corrected/current 40x data, avoiding full-WSI RAM arrays.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import time
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import cv2
import numpy as np
import openslide
import tifffile


MASK_BACKGROUND = 0
MASK_NORMAL = 1
MASK_TUMOR = 2
RASTER_TYPES = {"polygon", "spline", "rectangle"}
# CAMELYON16 encodes tumor polygons as ``_0``/``_1`` and cut-outs from those
# polygons as ``_2``.  Some CAMELYON16 files instead use the descriptive
# ``Tumor``/``Exclusion`` names.  CAMELYON17 uses
# ``metastases``/``normal``.  Matching is case-insensitive below.
EXCLUSION_GROUPS = {"_2", "exclusion", "normal"}


@dataclass(frozen=True)
class Polygon:
    points: tuple[tuple[float, float], ...]
    exclusion: bool
    group: str

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        xs = [point[0] for point in self.points]
        ys = [point[1] for point in self.points]
        return min(xs), min(ys), max(xs), max(ys)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    image_directory: Path
    current_mask_directory: Path
    current_annotation_directory: Path


def read_two_column_csv(path: Path) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.reader(handle))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    return {
        row[0].strip(): row[1].strip()
        for row in rows[1:]
        if len(row) >= 2 and row[0].strip()
    }


def read_two_column_xlsx(path: Path) -> dict[str, str]:
    """Read the first two columns of the first XLSX sheet without openpyxl."""

    spreadsheet_ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    relationships_ns = (
        "http://schemas.openxmlformats.org/package/2006/relationships"
    )
    office_relationships_ns = (
        "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    )
    with zipfile.ZipFile(path) as archive:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall(f"{{{spreadsheet_ns}}}si"):
                shared.append(
                    "".join(
                        node.text or ""
                        for node in item.iter(f"{{{spreadsheet_ns}}}t")
                    )
                )
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        first_sheet = workbook.find(
            f"{{{spreadsheet_ns}}}sheets/{{{spreadsheet_ns}}}sheet"
        )
        if first_sheet is None:
            raise ValueError(f"No worksheet in {path}")
        relationship_id = first_sheet.attrib[
            f"{{{office_relationships_ns}}}id"
        ]
        relationships = ET.fromstring(
            archive.read("xl/_rels/workbook.xml.rels")
        )
        target = next(
            item.attrib["Target"]
            for item in relationships.findall(f"{{{relationships_ns}}}Relationship")
            if item.attrib["Id"] == relationship_id
        )
        sheet_path = target.lstrip("/")
        if not sheet_path.startswith("xl/"):
            sheet_path = f"xl/{sheet_path}"
        sheet = ET.fromstring(archive.read(sheet_path))

    rows: list[list[str]] = []
    for row in sheet.findall(f".//{{{spreadsheet_ns}}}row"):
        values = ["", ""]
        for cell in row.findall(f"{{{spreadsheet_ns}}}c"):
            reference = cell.attrib.get("r", "")
            column = "".join(character for character in reference if character.isalpha())
            if column not in {"A", "B"}:
                continue
            index = 0 if column == "A" else 1
            kind = cell.attrib.get("t", "")
            if kind == "inlineStr":
                value = "".join(
                    node.text or ""
                    for node in cell.iter(f"{{{spreadsheet_ns}}}t")
                )
            else:
                node = cell.find(f"{{{spreadsheet_ns}}}v")
                value = "" if node is None or node.text is None else node.text
                if kind == "s" and value:
                    value = shared[int(value)]
            values[index] = value.strip()
        rows.append(values)
    return {
        row[0]: row[1]
        for row in rows[1:]
        if len(row) >= 2 and row[0]
    }


def read_two_column_table(
    source: Path, csv_name: str, xlsx_name: str
) -> dict[str, str]:
    csv_path = source / "csv" / csv_name
    if csv_path.is_file():
        return read_two_column_csv(csv_path)
    return read_two_column_xlsx(source / xlsx_name)


def parse_annotations(path: Path | None) -> tuple[Polygon, ...]:
    if path is None or not path.is_file():
        return ()
    result: list[Polygon] = []
    root = ET.parse(path).getroot()
    for annotation in root.findall(".//Annotation"):
        annotation_type = annotation.attrib.get("Type", "").strip().lower()
        if annotation_type not in RASTER_TYPES:
            continue
        group = annotation.attrib.get("PartOfGroup", "None").strip()
        points = tuple(
            (float(coordinate.attrib["X"]), float(coordinate.attrib["Y"]))
            for coordinate in annotation.findall(".//Coordinate")
            if "X" in coordinate.attrib and "Y" in coordinate.attrib
        )
        if len(points) < 3:
            continue
        result.append(
            Polygon(
                points=points,
                exclusion=group.lower() in EXCLUSION_GROUPS,
                group=group,
            )
        )
    return tuple(result)


def annotation_signature(polygons: Sequence[Polygon]) -> str:
    records = []
    for polygon in polygons:
        # ScienceDB rewrites many unchanged coordinates with fewer decimal
        # places.  Sub-tenth-pixel text-format differences cannot affect the
        # raster mask and must not trigger a full-slide rewrite.
        points = tuple((round(x, 1), round(y, 1)) for x, y in polygon.points)
        # Group names vary between original CAMELYON exports (for example
        # ``Tumor``) and CAMELYON+ (for example ``metastases``) without a
        # semantic mask change.  Only foreground/exclusion meaning and geometry
        # belong in the comparison signature.
        records.append((polygon.exclusion, points))
    payload = repr(sorted(records, key=repr)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def polygon_intersects_tile(
    polygon: Polygon,
    left: int,
    top: int,
    right: int,
    bottom: int,
    downsample: float,
) -> bool:
    min_x, min_y, max_x, max_y = polygon.bounds
    return not (
        max_x / downsample < left
        or max_y / downsample < top
        or min_x / downsample >= right
        or min_y / downsample >= bottom
    )


def paint_polygons(
    tile: np.ndarray,
    polygons: Sequence[Polygon],
    *,
    left: int,
    top: int,
    downsample: float,
) -> None:
    height, width = tile.shape
    right, bottom = left + width, top + height
    for exclusion in (False, True):
        value = MASK_NORMAL if exclusion else MASK_TUMOR
        for polygon in polygons:
            if polygon.exclusion != exclusion:
                continue
            if not polygon_intersects_tile(
                polygon, left, top, right, bottom, downsample
            ):
                continue
            points = np.asarray(
                [
                    [
                        int(round(x / downsample)) - left,
                        int(round(y / downsample)) - top,
                    ]
                    for x, y in polygon.points
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(tile, [points], int(value))


def iter_corrected_tiles(
    source: openslide.OpenSlide,
    *,
    level: int,
    tile_size: int,
    corrected_polygons: Sequence[Polygon],
    correction_needed: bool,
) -> Iterator[np.ndarray]:
    width, height = source.level_dimensions[level]
    downsample = float(source.level_downsamples[level])
    tile_rows = math.ceil(height / tile_size)
    tile_columns = math.ceil(width / tile_size)
    for tile_y in range(tile_rows):
        top = tile_y * tile_size
        for tile_x in range(tile_columns):
            left = tile_x * tile_size
            read_width = min(tile_size, width - left)
            read_height = min(tile_size, height - top)
            level0_x = int(round(left * downsample))
            level0_y = int(round(top * downsample))
            rgba = np.asarray(
                source.read_region(
                    (level0_x, level0_y), level, (read_width, read_height)
                )
            )
            values = rgba[..., 0].astype(np.uint8, copy=True)
            if correction_needed:
                values[values == MASK_TUMOR] = MASK_NORMAL
                paint_polygons(
                    values,
                    corrected_polygons,
                    left=left,
                    top=top,
                    downsample=downsample,
                )
            tile = np.zeros((tile_size, tile_size), dtype=np.uint8)
            tile[:read_height, :read_width] = values
            yield tile


def write_level_mask(
    source_path: Path,
    output_path: Path,
    *,
    level: int,
    corrected_polygons: Sequence[Polygon],
    correction_needed: bool,
    tile_size: int,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_suffix(output_path.suffix + ".partial")
    partial.unlink(missing_ok=True)
    source = openslide.OpenSlide(str(source_path))
    try:
        width, height = source.level_dimensions[level]
        downsample = float(source.level_downsamples[level])
        description = json.dumps(
            {
                "axes": "YX",
                "mask_type": "CAMELYON+ corrected categorical labels",
                "output_values": {
                    "0": "background/outside tissue",
                    "1": "normal tissue",
                    "2": "tumor",
                },
                "source_mask": str(source_path),
                "source_level": level,
                "source_level_downsample": downsample,
                "correction_applied": correction_needed,
            },
            sort_keys=True,
        )
        with tifffile.TiffWriter(partial, bigtiff=True) as writer:
            writer.write(
                data=iter_corrected_tiles(
                    source,
                    level=level,
                    tile_size=tile_size,
                    corrected_polygons=corrected_polygons,
                    correction_needed=correction_needed,
                ),
                shape=(height, width),
                dtype=np.uint8,
                tile=(tile_size, tile_size),
                compression="deflate",
                predictor=True,
                photometric="minisblack",
                description=description,
                metadata=None,
            )
        partial.replace(output_path)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    finally:
        source.close()


def hardlink_or_copy(source: Path, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    try:
        os.link(source, destination)
        return "hardlink_unchanged_current_mask"
    except OSError:
        shutil.copy2(source, destination)
        return "copy_unchanged_current_mask"


def cam_plus_name(stem: str, name_conversion: dict[str, str]) -> str:
    return name_conversion.get(stem, stem)


def discover_records(
    specs: Sequence[DatasetSpec],
    *,
    annotation_directory: Path,
    label_2class: dict[str, str],
    label_4class: dict[str, str],
    name_conversion: dict[str, str],
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for spec in specs:
        for image_path in sorted(spec.image_directory.glob("*.tif")):
            stem = image_path.stem
            plus_stem = cam_plus_name(stem, name_conversion)
            two_class = label_2class.get(plus_stem)
            four_class = label_4class.get(plus_stem)
            if two_class is None or four_class is None:
                records.append(
                    {
                        "dataset": spec.name,
                        "wsi_stem": stem,
                        "camelyon_plus_stem": plus_stem,
                        "camelyon_plus_status": "excluded_by_camelyon_plus",
                        "label_2class": "",
                        "label_4class": "",
                        "source_wsi": str(image_path),
                        "source_mask": str(
                            spec.current_mask_directory / f"{stem}_mask.tif"
                        ),
                        "current_annotation": str(
                            spec.current_annotation_directory / f"{stem}.xml"
                        ),
                        "corrected_annotation": "",
                        "corrected_annotation_source": "",
                        "current_positive_polygon_count": "",
                        "current_exclusion_polygon_count": "",
                        "corrected_positive_polygon_count": "",
                        "corrected_exclusion_polygon_count": "",
                        "annotation_changed": "",
                    }
                )
                continue
            corrected_xml = annotation_directory / f"{plus_stem}.xml"
            if not corrected_xml.is_file():
                corrected_xml = annotation_directory / f"{stem}.xml"
            if not corrected_xml.is_file():
                corrected_xml = None
            current_xml = spec.current_annotation_directory / f"{stem}.xml"
            if not current_xml.is_file():
                current_xml = None
            corrected_annotation_source = "camelyon_plus_xml"
            if corrected_xml is None and two_class.lower() == "tumor":
                if current_xml is None:
                    raise ValueError(
                        f"CAMELYON+ labels {spec.name}/{stem} as tumor but neither "
                        "a CAMELYON+ nor current XML annotation is available"
                    )
                corrected_xml = current_xml
                corrected_annotation_source = "current_xml_fallback_missing_in_camelyon_plus"
            corrected = parse_annotations(corrected_xml)
            current = parse_annotations(current_xml)
            is_tumor = two_class.lower() == "tumor"
            if is_tumor and not any(not item.exclusion for item in corrected):
                raise ValueError(
                    f"CAMELYON+ labels {spec.name}/{stem} as tumor but no positive "
                    "polygon was found"
                )
            if not is_tumor:
                corrected = ()
            changed = annotation_signature(current) != annotation_signature(corrected)
            source_mask = spec.current_mask_directory / f"{stem}_mask.tif"
            if not source_mask.is_file():
                raise FileNotFoundError(source_mask)
            records.append(
                {
                    "dataset": spec.name,
                    "wsi_stem": stem,
                    "camelyon_plus_stem": plus_stem,
                    "camelyon_plus_status": "included",
                    "label_2class": two_class,
                    "label_4class": four_class,
                    "source_wsi": str(image_path),
                    "source_mask": str(source_mask),
                    "current_annotation": str(current_xml) if current_xml else "",
                    "corrected_annotation": (
                        str(corrected_xml) if corrected_xml else ""
                    ),
                    "corrected_annotation_source": corrected_annotation_source,
                    "current_positive_polygon_count": sum(
                        not item.exclusion for item in current
                    ),
                    "current_exclusion_polygon_count": sum(
                        item.exclusion for item in current
                    ),
                    "corrected_positive_polygon_count": sum(
                        not item.exclusion for item in corrected
                    ),
                    "corrected_exclusion_polygon_count": sum(
                        item.exclusion for item in corrected
                    ),
                    "annotation_changed": changed,
                    "_corrected_polygons": corrected,
                    "_corrected_xml_path": corrected_xml,
                }
            )
    return records


def public_record(record: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in record.items() if not key.startswith("_")}


def write_manifest(path: Path, records: Sequence[dict[str, object]]) -> None:
    rows = [public_record(record) for record in records]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def process_mask_record(
    task: tuple[dict[str, object], str, bool, int]
) -> dict[str, object]:
    """Create one retained slide's mask outputs and return its manifest row."""

    record, output_root_text, write_20x, tile_size = task
    started = time.monotonic()
    dataset = str(record["dataset"])
    stem = str(record["wsi_stem"])
    if record["camelyon_plus_status"] != "included":
        record["annotation_output_action"] = "excluded_by_camelyon_plus"
        record["mask_40x"] = ""
        record["mask_40x_action"] = "excluded_by_camelyon_plus"
        if write_20x:
            record["mask_20x"] = ""
            record["mask_20x_source_level"] = ""
        record["processing_seconds"] = 0.0
        return record

    output_root = Path(output_root_text)
    dataset_output = output_root / dataset
    annotation_output = dataset_output / "annotations"
    annotation_output.mkdir(parents=True, exist_ok=True)
    corrected_xml = record["_corrected_xml_path"]
    if corrected_xml is not None and record["label_2class"] == "tumor":
        shutil.copy2(Path(corrected_xml), annotation_output / f"{stem}.xml")
        record["annotation_output_action"] = "copied_positive_xml"
    else:
        record["annotation_output_action"] = "no_xml_for_negative_slide"

    source_mask = Path(str(record["source_mask"]))
    changed = bool(record["annotation_changed"])
    corrected_polygons = record["_corrected_polygons"]
    output_40x = dataset_output / "masks_40x" / f"{stem}_mask.tif"
    if changed:
        write_level_mask(
            source_mask,
            output_40x,
            level=0,
            corrected_polygons=corrected_polygons,
            correction_needed=True,
            tile_size=tile_size,
        )
        action_40x = "streamed_corrected_mask"
    else:
        action_40x = hardlink_or_copy(source_mask, output_40x)
    record["mask_40x"] = str(output_40x)
    record["mask_40x_action"] = action_40x

    if write_20x:
        slide = openslide.OpenSlide(str(source_mask))
        try:
            # CAMELYON pyramids often report the nominal 2x level as, for
            # example, 2.0000047.  OpenSlide's floor-style helper can then
            # choose level 0.  Select the numerically closest level instead.
            level_20x = min(
                range(slide.level_count),
                key=lambda index: abs(
                    math.log(float(slide.level_downsamples[index]) / 2.0)
                ),
            )
        finally:
            slide.close()
        output_20x = dataset_output / "masks_20x" / f"{stem}_mask.tif"
        write_level_mask(
            source_mask,
            output_20x,
            level=level_20x,
            corrected_polygons=corrected_polygons,
            correction_needed=changed,
            tile_size=tile_size,
        )
        record["mask_20x"] = str(output_20x)
        record["mask_20x_source_level"] = level_20x
    record["processing_seconds"] = time.monotonic() - started
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camelyon-plus-root", type=Path, required=True)
    parser.add_argument("--camelyon16-root", type=Path, required=True)
    parser.add_argument("--camelyon17-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--write-masks", action="store_true")
    parser.add_argument("--write-20x", action="store_true")
    parser.add_argument(
        "--wsi",
        action="append",
        default=[],
        help="Optional WSI stem filter; repeat to select multiple slides",
    )
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    source = args.camelyon_plus_root / "source"
    annotations = args.camelyon_plus_root / "annotations" / "pxiel-annotations"
    label_2class = read_two_column_table(
        source,
        "Camelyon_plus_2_classes.csv",
        "Camelyon+(2-classes).xlsx",
    )
    label_4class = read_two_column_table(
        source,
        "Camelyon_plus_4_classes.csv",
        "Camelyon+(4-classes).xlsx",
    )
    name_conversion = read_two_column_table(
        source,
        "name_convert.csv",
        "name-convert.xlsx",
    )
    specs = (
        DatasetSpec(
            "CAMELYON16",
            args.camelyon16_root / "images",
            args.camelyon16_root / "masks",
            args.camelyon16_root / "annotations",
        ),
        DatasetSpec(
            "CAMELYON17",
            args.camelyon17_root / "images",
            args.camelyon17_root / "masks",
            args.camelyon17_root / "annotations",
        ),
    )
    records = discover_records(
        specs,
        annotation_directory=annotations,
        label_2class=label_2class,
        label_4class=label_4class,
        name_conversion=name_conversion,
    )
    if args.wsi:
        requested = set(args.wsi)
        records = [record for record in records if record["wsi_stem"] in requested]
        missing = sorted(requested - {str(record["wsi_stem"]) for record in records})
        if missing:
            raise KeyError(f"Requested WSI stems were not found: {missing}")
    print(f"Matched {len(records)} local WSIs", flush=True)
    for dataset in ("CAMELYON16", "CAMELYON17"):
        subset = [record for record in records if record["dataset"] == dataset]
        included = [
            record
            for record in subset
            if record["camelyon_plus_status"] == "included"
        ]
        changed = sum(bool(record["annotation_changed"]) for record in included)
        print(
            f"{dataset}: {len(subset)} local slides, {len(included)} retained by "
            f"CAMELYON+, {len(subset) - len(included)} excluded, {changed} "
            f"corrected annotations, "
            f"{sum(record['label_2class'] == 'tumor' for record in included)} tumor",
            flush=True,
        )

    if args.write_masks:
        tasks = [
            (record, str(args.output_root), args.write_20x, args.tile_size)
            for record in records
        ]
        completed: list[dict[str, object]] = []
        if args.workers == 1:
            iterator: Iterable[dict[str, object]] = map(process_mask_record, tasks)
            pool = None
        else:
            context = mp.get_context("spawn")
            pool = context.Pool(processes=args.workers)
            iterator = pool.imap_unordered(process_mask_record, tasks)
        try:
            for index, record in enumerate(iterator, start=1):
                completed.append(record)
                dataset = str(record["dataset"])
                stem = str(record["wsi_stem"])
                if record["camelyon_plus_status"] != "included":
                    print(
                        f"[{index}/{len(records)}] {dataset}/{stem}: excluded by "
                        "CAMELYON+ quality control",
                        flush=True,
                    )
                    continue
                changed = bool(record["annotation_changed"])
                print(
                    f"[{index}/{len(records)}] {dataset}/{stem}: "
                    f"changed={changed}, {record['processing_seconds']:.1f}s",
                    flush=True,
                )
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        completed_by_key = {
            (str(record["dataset"]), str(record["wsi_stem"])): record
            for record in completed
        }
        records = [
            completed_by_key[(str(record["dataset"]), str(record["wsi_stem"]))]
            for record in records
        ]

    write_manifest(args.output_root / "camelyon_plus_local_manifest.csv", records)
    summary = {
        "source": {
            "dataset": "CAMELYON+",
            "doi": "10.57760/sciencedb.16442",
            "version": "V3",
            "annotation_archive_md5": "806b1e162c43638631192225d2503193",
        },
        "mask_values": {
            "0": "background/outside tissue",
            "1": "normal tissue",
            "2": "tumor",
        },
        "records": [public_record(record) for record in records],
    }
    (args.output_root / "camelyon_plus_local_manifest.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )


if __name__ == "__main__":
    main()

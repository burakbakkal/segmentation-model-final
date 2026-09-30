"""Raw-WSI preparation through the repository's modified TRIDENT frontend.

Inference deliberately shares the same tiling contract as offline processing:

* modified TRIDENT performs user-selected tissue segmentation;
* the default segmenter is HEST with confidence 0.4;
* retained tissue is tiled at 20x (0.5 microns/pixel);
* patches are 224x224 with a user-selectable absolute-pixel overlap; and
* the already-loaded frozen CONCH v1 service encodes each accepted tile once.

No secondary edge-based tissue filter is applied. Patch PNGs are not retained
by default; fine inference rereads routed patches through TRIDENT's own WSI
patcher using the stored level-0 coordinate. TRIDENT's optional patch-dumping
output remains available when explicitly requested.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence
import json
import math
import os
import re
import sys
import time

import h5py
import numpy as np
from PIL import Image
import torch

from ..errors import DataValidationError
from ..models.similarity import (
    FrozenConchService,
    target_probabilities_from_cosines,
)
from .records import ParentPatchBatch, PatchRecord


TRIDENT_PATCH_SIZE = 224
TRIDENT_TARGET_MAGNIFICATION = 20.0
TRIDENT_TARGET_MPP = 0.5
TRIDENT_OVERLAP_PIXELS = 0
TRIDENT_PATCH_ENCODER = "conch_v1"
DEFAULT_HEST_CONFIDENCE_THRESHOLD = 0.4
DEFAULT_TRIDENT_TISSUE_SEGMENTER = "hest"
RAW_INFERENCE_DATASET_NAME = "RawWSI"
TRIDENT_CONFIGURATION_DIRECTORY = "20x_224px_0px_overlap"


def trident_configuration_directory(
    patch_size: int,
    overlap_pixels: int = TRIDENT_OVERLAP_PIXELS,
) -> str:
    """Return TRIDENT's standard configuration-directory name."""
    patch_size = int(patch_size)
    overlap_pixels = int(overlap_pixels)
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if overlap_pixels < 0 or overlap_pixels >= patch_size:
        raise ValueError("overlap_pixels must be at least zero and below patch_size")
    return f"20x_{patch_size}px_{overlap_pixels}px_overlap"


@dataclass(frozen=True)
class TridentInferenceTilingContract:
    """Immutable raw-inference tiling settings shared with modified TRIDENT."""

    patch_size: int = TRIDENT_PATCH_SIZE
    target_magnification: float = TRIDENT_TARGET_MAGNIFICATION
    target_mpp: float = TRIDENT_TARGET_MPP
    overlap_pixels: int = TRIDENT_OVERLAP_PIXELS
    patch_encoder: str = TRIDENT_PATCH_ENCODER
    tissue_segmenter: str = DEFAULT_TRIDENT_TISSUE_SEGMENTER


TRIDENT_INFERENCE_CONTRACT = TridentInferenceTilingContract()


def validate_hest_confidence_threshold(value: float) -> float:
    """Return a finite HEST probability threshold in the inclusive [0, 1]."""
    threshold = float(value)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("HEST confidence threshold must be between zero and one")
    return threshold


def safe_stem(value: str) -> str:
    """Return a filesystem-safe WSI identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return cleaned or "unnamed_wsi"


def stable_wsi_identifier(relative_path: str | Path) -> str:
    """Return Original TRIDENT's extension-stripped WSI basename."""
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("WSI identifier paths must remain relative to the input root")
    # This is equivalent to Original TRIDENT's
    # ``splitext(os.path.basename(slide_path))[0]``. A compound name such as
    # ``case.ome.tiff`` therefore becomes ``case.ome``.
    return relative.stem


def _modified_trident_root() -> Path:
    """Return the repository-owned modified TRIDENT checkout."""
    return Path(__file__).resolve().parents[3] / "external" / "modifiedTRIDENT"


def _import_modified_trident():
    """Import the repository checkout rather than an unrelated site package."""
    root = _modified_trident_root()
    if not (root / "trident" / "__init__.py").is_file():
        raise FileNotFoundError(
            f"Modified TRIDENT was not found at {root}. Raw inference requires "
            "the repository-owned external/modifiedTRIDENT checkout."
        )
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    import trident

    imported_root = Path(trident.__file__).resolve().parent.parent
    if imported_root != root.resolve():
        raise ImportError(
            "A different 'trident' package is already imported from "
            f"{imported_root}; raw inference requires {root.resolve()}"
        )
    from trident import load_wsi
    from trident.IO import read_coords
    from trident.segmentation_models import segmentation_model_factory

    return load_wsi, read_coords, segmentation_model_factory


def start_trident_inference_run(
    job_dir: str | Path,
    arguments: dict,
) -> str:
    """Create the standard TRIDENT ``runs/`` manifest for raw inference."""
    _import_modified_trident()
    from trident.Summary import start_run

    root = Path(job_dir)
    root.mkdir(parents=True, exist_ok=True)
    return start_run(
        str(root),
        tool="segmentation_model.infer",
        args=arguments,
    )


def clear_trident_dead_locks(
    job_dir: str | Path,
    *,
    max_age_hours: float = 24.0,
) -> dict[str, int]:
    """Remove stale TRIDENT locks using TRIDENT's own conservative checks."""
    if max_age_hours <= 0:
        raise ValueError("dead_lock_max_age_hours must be positive")
    _import_modified_trident()
    from trident.IO import clear_dead_locks

    result = clear_dead_locks(
        str(Path(job_dir)),
        legacy_max_age_seconds=float(max_age_hours) * 3600.0,
    )
    return {name: int(value) for name, value in result.items()}


def finalize_trident_inference_run(
    job_dir: str | Path,
    run_id: str,
    status: str,
    error: str | None = None,
) -> None:
    """Finalize the standard TRIDENT manifest and refresh ``summary.md``."""
    _import_modified_trident()
    from trident.Summary import finalize_run

    finalize_run(str(job_dir), run_id, status=status, error=error)


def update_trident_wsi_state(
    job_dir: str | Path,
    wsi_path: str | Path,
    task: str,
    status: str,
    *,
    outputs: dict | None = None,
    message: str | None = None,
    wsi_identifier: str | None = None,
) -> None:
    """Best-effort standard TRIDENT ``wsi_states/`` update."""
    try:
        _import_modified_trident()
        from trident.State import make_slide_ref, update_task_state

        path = Path(wsi_path).expanduser().resolve()
        slide = make_slide_ref(
            name=wsi_identifier or safe_stem(path.stem),
            ext=path.suffix,
            slide_path=str(path),
        )
        update_task_state(
            str(job_dir),
            slide,
            task,
            status,
            outputs=outputs,
            message=message,
        )
    except Exception:
        # TRIDENT treats state reporting as best effort. It must never turn a
        # successful segmentation into a failed inference run.
        return


def write_trident_conch_features(
    job_dir: str | Path,
    parent_stem: str,
    coordinates: np.ndarray,
    coordinate_attributes: dict,
    image_embeddings: np.ndarray,
    *,
    patch_size: int = TRIDENT_PATCH_SIZE,
) -> Path:
    """Write the original minimal TRIDENT patch-feature HDF5 contract."""
    output_dir = (
        Path(job_dir)
        / trident_configuration_directory(
            patch_size,
            int(coordinate_attributes.get("overlap", TRIDENT_OVERLAP_PIXELS)),
        )
        / f"features_{TRIDENT_PATCH_ENCODER}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{parent_stem}.h5"
    partial = output.with_suffix(".h5.partial")
    if partial.exists():
        partial.unlink()
    with h5py.File(partial, "w") as handle:
        features = handle.create_dataset(
            "features", data=np.asarray(image_embeddings, dtype=np.float32)
        )
        features.attrs["encoder"] = TRIDENT_PATCH_ENCODER
        features.attrs["name"] = parent_stem
        features.attrs["savetodir"] = str(output_dir)

        coords = handle.create_dataset(
            "coords", data=np.asarray(coordinates, dtype=np.int64)
        )
        for key, value in coordinate_attributes.items():
            if isinstance(value, (dict, list, tuple)):
                value = json.dumps(value)
            elif value is None:
                value = "None"
            coords.attrs[str(key)] = value

    os.replace(partial, output)
    return output


def _trident_batch_coordinates(batch_coordinates) -> np.ndarray:
    """Normalize TRIDENT DataLoader coordinates to an ordered ``[B, 2]`` array."""
    if (
        isinstance(batch_coordinates, (list, tuple))
        and len(batch_coordinates) == 2
    ):
        x_values = torch.as_tensor(batch_coordinates[0]).cpu().numpy()
        y_values = torch.as_tensor(batch_coordinates[1]).cpu().numpy()
        return np.column_stack((x_values, y_values)).astype(np.int64, copy=False)
    values = torch.as_tensor(batch_coordinates).cpu().numpy()
    if values.ndim != 2 or values.shape[1] != 2:
        raise DataValidationError(
            "TRIDENT feature DataLoader returned coordinates with invalid shape "
            f"{values.shape}"
        )
    return values.astype(np.int64, copy=False)


def _extract_trident_conch_features(
    patcher,
    conch: FrozenConchService,
    *,
    batch_size: int,
    max_workers: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Run original-TRIDENT-style patch preparation and extended CONCH encoding.

    Patch reading and the official CONCH preprocessing transform are delegated
    to TRIDENT's ``WSIPatcherDataset`` and multiprocessing ``DataLoader``.  The
    batch loop intentionally follows original TRIDENT's feature-extraction
    implementation; only the model return value is extended so downstream
    segmentation retains the original embedding, projected embedding, spatial
    attention map and CLS-attention weight.
    """
    if conch.preprocess is None:
        raise RuntimeError("The loaded CONCH v1 service has no image preprocess")

    # `_import_modified_trident()` has already pinned `trident` to this
    # repository's checkout before this helper is called.
    from torch.utils.data import DataLoader
    from trident.IO import get_num_workers
    from trident.wsi_objects.WSI import _run_with_dataloader_ctx_fallback
    from trident.wsi_objects.WSIPatcherDataset import WSIPatcherDataset

    dataset = WSIPatcherDataset(patcher, conch.preprocess)
    inferred_workers = get_num_workers(batch_size, max_workers=max_workers)
    dataloader_kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "num_workers": inferred_workers,
        # Preserve original TRIDENT's feature-extraction setting.
        "pin_memory": False,
    }
    device = next(conch.model.parameters()).device
    precision = torch.float32

    def collect(ctx):
        loader_kwargs = dict(dataloader_kwargs)
        if ctx is not None:
            loader_kwargs["multiprocessing_context"] = ctx
        dataloader = DataLoader(**loader_kwargs)
        collected: dict[str, list[np.ndarray]] = {
            "normal": [],
            "projected": [],
            "attention": [],
            "cls_attention_weight": [],
            "coordinates": [],
        }
        for images, batch_coordinates in dataloader:
            # These transfer/autocast semantics deliberately match original
            # TRIDENT. CONCH v1 declares float32 precision, so autocast is off.
            images = images.to(device)
            with torch.inference_mode():
                with torch.autocast(
                    device_type=device.type,
                    dtype=precision,
                    enabled=(precision != torch.float32),
                ):
                    normal, projected, attention, cls_attention_weight = (
                        conch.encode_images_with_attention(images)
                    )
            collected["normal"].append(normal.float().cpu().numpy())
            collected["projected"].append(projected.float().cpu().numpy())
            collected["attention"].append(attention.float().cpu().numpy())
            collected["cls_attention_weight"].append(
                cls_attention_weight.float().cpu().numpy()
            )
            collected["coordinates"].append(
                _trident_batch_coordinates(batch_coordinates)
            )
        return collected

    started = time.perf_counter()
    collected = _run_with_dataloader_ctx_fallback(
        collect,
        inferred_workers,
        "segmentation_pipeline_feature_spawn_fallback",
        "[SEG] Falling back to fork-based DataLoader workers for CONCH "
        "feature extraction due to pickling limits.",
        "segmentation-pipeline CONCH feature extraction dataloader",
    )
    elapsed = time.perf_counter() - started
    if not collected["normal"]:
        raise DataValidationError("TRIDENT feature DataLoader returned no patches")
    return (
        np.concatenate(collected["normal"], axis=0).astype(np.float32, copy=False),
        np.concatenate(collected["projected"], axis=0).astype(
            np.float32, copy=False
        ),
        np.concatenate(collected["attention"], axis=0).astype(
            np.float32, copy=False
        ),
        np.concatenate(collected["cls_attention_weight"], axis=0).astype(
            np.float32, copy=False
        ),
        np.concatenate(collected["coordinates"], axis=0).astype(
            np.int64, copy=False
        ),
        elapsed,
    )


def prepare_raw_wsi(
    wsi_path: str | Path,
    job_dir: str | Path,
    conch: FrozenConchService | None,
    target_class_names: Sequence[str],
    target_text_embeddings: torch.Tensor | None,
    tissue_segmenter: str = DEFAULT_TRIDENT_TISSUE_SEGMENTER,
    hest_confidence_threshold: float = DEFAULT_HEST_CONFIDENCE_THRESHOLD,
    feat_batch_size: int = 64,
    assumed_source_mpp: float | None = None,
    custom_mpp_keys: Sequence[str] | None = None,
    reader_type: str | None = None,
    max_workers: int | None = None,
    seg_batch_size: int = 64,
    remove_holes: bool = False,
    remove_artifacts: bool = False,
    remove_penmarks: bool = False,
    min_tissue_proportion: float = 0.0,
    dump_patches: bool = False,
    dump_patches_max: int = 0,
    dump_patches_format: str = "png",
    dump_patches_jpeg_quality: int = 90,
    state_wsi_path: str | Path | None = None,
    parent_identifier: str | None = None,
    wsi_relative_path: str | Path | None = None,
    patch_size: int = TRIDENT_PATCH_SIZE,
    overlap_pixels: int = TRIDENT_OVERLAP_PIXELS,
    visualization_max_dimension: int = 1000,
    device: str | torch.device | None = None,
) -> ParentPatchBatch:
    """Segment, tile and CONCH-encode one WSI through modified TRIDENT.

    The selected TRIDENT tissue segmenter and coordinate/patch extraction are
    performed by the repository-owned checkout. Encoding stays in this process
    so the frozen CONCH v1 model already owned by the pipeline is reused.
    """
    path = Path(wsi_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    state_path = (
        Path(state_wsi_path).expanduser().resolve()
        if state_wsi_path is not None
        else path
    )
    segmenter_name = str(tissue_segmenter).strip()
    if not segmenter_name:
        raise ValueError("tissue_segmenter must be a non-empty TRIDENT model name")
    threshold = validate_hest_confidence_threshold(hest_confidence_threshold)
    if feat_batch_size <= 0:
        raise ValueError("feat_batch_size must be positive")
    if patch_size <= 0:
        raise ValueError("patch_size must be positive")
    if overlap_pixels < 0 or overlap_pixels >= patch_size:
        raise ValueError("overlap_pixels must be at least zero and below patch_size")
    if visualization_max_dimension <= 0:
        raise ValueError("visualization_max_dimension must be positive")
    if assumed_source_mpp is not None and assumed_source_mpp <= 0:
        raise ValueError("assumed_source_mpp must be positive when supplied")
    if max_workers is not None and max_workers < 0:
        raise ValueError("max_workers must be non-negative when supplied")
    if seg_batch_size <= 0:
        raise ValueError("seg_batch_size must be positive")
    if not 0 <= min_tissue_proportion <= 1:
        raise ValueError("min_tissue_proportion must be between zero and one")
    if dump_patches_max < 0:
        raise ValueError("dump_patches_max must be non-negative")
    dump_patches_format = str(dump_patches_format).lower().strip()
    if dump_patches_format not in {"png", "jpg"}:
        raise ValueError("dump_patches_format must be 'png' or 'jpg'")
    if not 1 <= dump_patches_jpeg_quality <= 100:
        raise ValueError("dump_patches_jpeg_quality must be between 1 and 100")

    load_wsi, read_coords, segmentation_model_factory = _import_modified_trident()
    contract = TridentInferenceTilingContract(
        patch_size=int(patch_size),
        overlap_pixels=int(overlap_pixels),
    )
    parent_stem = parent_identifier or safe_stem(path.stem)
    job_root = Path(job_dir)
    configuration_root = job_root / trident_configuration_directory(
        contract.patch_size, contract.overlap_pixels
    )
    job_root.mkdir(parents=True, exist_ok=True)

    if conch is not None:
        model_device = next(conch.model.parameters()).device
    else:
        model_device = torch.device(
            device
            if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    device = model_device
    device_text = str(device)
    stage_started = time.perf_counter()
    tissue_started = stage_started
    slide_kwargs = {"lazy_init": False}
    slide_kwargs["name"] = f"{parent_stem}{path.suffix}"
    if assumed_source_mpp is not None:
        slide_kwargs["mpp"] = float(assumed_source_mpp)
    if custom_mpp_keys:
        slide_kwargs["custom_mpp_keys"] = list(custom_mpp_keys)
    if reader_type is not None:
        slide_kwargs["reader_type"] = str(reader_type)
    if max_workers is not None:
        slide_kwargs["max_workers"] = int(max_workers)

    rows: list[
        tuple[PatchRecord, np.ndarray, np.ndarray, np.ndarray, np.float32]
    ] = []
    encoding_seconds = 0.0
    with load_wsi(slide_path=str(path), **slide_kwargs) as slide:
        factory_kwargs = {"confidence_thresh": threshold}
        segmentation_model = segmentation_model_factory(
            segmenter_name, **factory_kwargs
        )
        slide.segment_tissue(
            segmentation_model=segmentation_model,
            target_mag=segmentation_model.target_mag,
            job_dir=str(job_root),
            device=device_text,
            holes_are_tissue=not remove_holes,
            batch_size=seg_batch_size,
            num_workers=max_workers,
            visualization_max_dimension=visualization_max_dimension,
        )
        if remove_artifacts or remove_penmarks:
            artifact_remover = segmentation_model_factory(
                "grandqc_artifact",
                remove_penmarks_only=remove_penmarks and not remove_artifacts,
            )
            slide.segment_tissue(
                segmentation_model=artifact_remover,
                target_mag=artifact_remover.target_mag,
                job_dir=str(job_root),
                device=device_text,
                holes_are_tissue=False,
                batch_size=seg_batch_size,
                num_workers=max_workers,
                visualization_max_dimension=visualization_max_dimension,
            )
            del artifact_remover
        tissue_detection_seconds = time.perf_counter() - tissue_started
        # The tissue model is not needed after contours are produced. Release
        # its CUDA allocations before CONCH batches begin.
        del segmentation_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        tiling_started = time.perf_counter()
        coords_path = slide.extract_tissue_coords(
            target_mag=int(contract.target_magnification),
            patch_size=contract.patch_size,
            save_coords=str(configuration_root),
            overlap=contract.overlap_pixels,
            min_tissue_proportion=min_tissue_proportion,
        )
        coordinate_attributes, coordinates = read_coords(coords_path)
        coordinates = np.asarray(coordinates, dtype=np.int64)
        if coordinates.size == 0:
            raise DataValidationError(
                f"Modified TRIDENT/{segmenter_name} retained no "
                f"{contract.patch_size}x{contract.patch_size} tissue "
                f"patches for {path.name}"
                + (
                    f" at segmentation confidence threshold {threshold}"
                )
            )
        if coordinates.ndim != 2 or coordinates.shape[1] != 2:
            raise DataValidationError(
                f"TRIDENT coordinates have invalid shape {coordinates.shape}"
            )

        patcher = slide.create_patcher(
            patch_size=contract.patch_size,
            src_mag=slide.mag,
            dst_mag=int(contract.target_magnification),
            overlap=contract.overlap_pixels,
            custom_coords=coordinates,
            coords_only=False,
            pil=True,
        )
        downsample = float(patcher.downsample)
        output_width = int(math.ceil(slide.width / downsample))
        output_height = int(math.ceil(slide.height / downsample))
        objective_power = float(slide.mag)
        source_mpp = float(slide.mpp)
        conch_evidence_available = conch is not None
        if conch_evidence_available:
            assert conch is not None
            (
                normal_embeddings,
                projected_embeddings,
                attention_maps,
                cls_attention_weights,
                encoded_coordinates,
                encoding_seconds,
            ) = _extract_trident_conch_features(
                patcher,
                conch,
                batch_size=feat_batch_size,
                max_workers=max_workers,
            )
            if encoded_coordinates.shape != coordinates.shape or not np.array_equal(
                encoded_coordinates, coordinates
            ):
                raise DataValidationError(
                    "TRIDENT feature DataLoader changed patch-coordinate order: "
                    f"encoded {encoded_coordinates.shape}, expected {coordinates.shape}"
                )
        else:
            normal_embeddings = np.empty((len(coordinates), 0), dtype=np.float32)
            projected_embeddings = np.empty((len(coordinates), 0), dtype=np.float32)
            attention_maps = None
            cls_attention_weights = None

        # Original TRIDENT's feature DataLoader exposes transformed tensors,
        # not the underlying PIL images. Preserve the optional patch-dumping
        # output with a separate reread only when the user explicitly asks for
        # it; ordinary inference never pays for this additional pass.
        if dump_patches:
            patch_dump_directory = configuration_root / "patch_images" / parent_stem
            patch_dump_directory.mkdir(parents=True, exist_ok=True)
            for sequence_index, (tile, level0_x, level0_y) in enumerate(patcher):
                if dump_patches_max and sequence_index >= dump_patches_max:
                    break
                tile = tile.convert("RGB")
                patch_dump_path = patch_dump_directory / (
                    f"{sequence_index:06d}_x{int(level0_x)}_y{int(level0_y)}."
                    f"{dump_patches_format}"
                )
                if dump_patches_format == "jpg":
                    tile.save(
                        patch_dump_path,
                        format="JPEG",
                        quality=int(dump_patches_jpeg_quality),
                        optimize=True,
                    )
                else:
                    tile.save(patch_dump_path, format="PNG")

        for sequence_index, (level0_x, level0_y) in enumerate(coordinates):
            level_x = int(round(int(level0_x) / downsample))
            level_y = int(round(int(level0_y) / downsample))
            patch_stride = contract.patch_size - contract.overlap_pixels
            grid_x = level_x // patch_stride
            grid_y = level_y // patch_stride
            metadata = {
                "original_parent_path": str(path),
                "wsi_relative_path": (
                    Path(wsi_relative_path).as_posix()
                    if wsi_relative_path is not None
                    else path.name
                ),
                "stable_wsi_identifier": parent_stem,
                "wsi_level0_width": int(slide.width),
                "wsi_level0_height": int(slide.height),
                "level0_mpp_x": source_mpp,
                "level0_mpp_y": source_mpp,
                "level0_coordinate_units": "level-0 pixels",
                "requested_target_mpp": contract.target_mpp,
                "actual_effective_mpp_x": contract.target_mpp,
                "actual_effective_mpp_y": contract.target_mpp,
                "objective_power": objective_power,
                "actual_effective_magnification": contract.target_magnification,
                "original_tile_width": contract.patch_size,
                "original_tile_height": contract.patch_size,
                "output_tile_width": contract.patch_size,
                "output_tile_height": contract.patch_size,
                "boundary_tile_padded": False,
                "boundary_tile_resized": False,
                "partial_edge_tile_policy": "modified_trident_default",
                "tiler": "modified_TRIDENT",
                "tissue_segmenter": segmenter_name,
                "hest_confidence_threshold": threshold,
                "segmentation_confidence_threshold": threshold,
                "remove_holes": bool(remove_holes),
                "remove_artifacts": bool(remove_artifacts),
                "remove_penmarks": bool(remove_penmarks),
                "min_tissue_proportion": float(min_tissue_proportion),
                "trident_reader_type": reader_type,
                "trident_custom_mpp_keys": (
                    list(custom_mpp_keys) if custom_mpp_keys else None
                ),
                "trident_max_workers": max_workers,
                "patch_encoder": (
                    contract.patch_encoder if conch is not None else "none"
                ),
                "patch_stride": patch_stride,
                "patch_overlap_pixels": contract.overlap_pixels,
                "patch_overlap_fraction_requested": (
                    contract.overlap_pixels / contract.patch_size
                ),
                "patch_overlap_fraction": (
                    contract.overlap_pixels / contract.patch_size
                ),
                "trident_coords_path": str(coords_path),
                "trident_level0_magnification": int(slide.mag),
                "trident_target_magnification": contract.target_magnification,
                "trident_coordinate_index": sequence_index,
            }
            record = PatchRecord(
                dataset=RAW_INFERENCE_DATASET_NAME,
                split="inference",
                parent_path=str(path),
                parent_name=path.name,
                parent_stem=parent_stem,
                patch_x=int(level0_x),
                patch_y=int(level0_y),
                image_path=None,
                grid_x=grid_x,
                grid_y=grid_y,
                level_x=level_x,
                level_y=level_y,
                parent_width=output_width,
                parent_height=output_height,
                metadata=metadata,
            )
            rows.append(
                (
                    record,
                    normal_embeddings[sequence_index]
                    if conch_evidence_available
                    else None,
                    projected_embeddings[sequence_index]
                    if conch_evidence_available
                    else None,
                    attention_maps[sequence_index]
                    if conch_evidence_available
                    else None,
                    cls_attention_weights[sequence_index]
                    if conch_evidence_available
                    else None,
                )
            )
        tiling_seconds = max(
            0.0,
            time.perf_counter() - tiling_started - encoding_seconds,
        )
        visualization_root = configuration_root / "visualization"
        visualization_root.mkdir(parents=True, exist_ok=True)
        visualization_path = slide.visualize_coords(
            coords_path=str(coords_path),
            save_patch_viz=str(visualization_root),
            visualization_max_dimension=visualization_max_dimension,
        )

    if len(rows) != len(coordinates):
        raise DataValidationError(
            "Modified TRIDENT patch reader returned a different number of tiles "
            f"than coordinates: {len(rows)} versus {len(coordinates)}"
        )
    records = [row[0] for row in rows]
    attention_available = (
        np.ones(len(records), dtype=bool)
        if conch_evidence_available
        else None
    )
    target_class_names = tuple(str(value) for value in target_class_names)
    if not target_class_names:
        raise ValueError("At least one target class is required for raw inference")
    if conch_evidence_available and (
        target_text_embeddings is None
        or target_text_embeddings.shape != (len(target_class_names), 512)
    ):
        raise ValueError(
            "target_text_embeddings must have shape "
            f"({len(target_class_names)}, 512), got "
            f"{None if target_text_embeddings is None else tuple(target_text_embeddings.shape)}"
        )
    if conch_evidence_available:
        assert conch is not None and target_text_embeddings is not None
        with torch.inference_mode():
            projected_tensor = torch.as_tensor(
                projected_embeddings,
                device=device,
                dtype=torch.float32,
            )
            target_text_tensor = target_text_embeddings.to(
                device=device,
                dtype=torch.float32,
            )
            target_cosines_tensor = conch.cosine(
                projected_tensor,
                target_text_tensor,
            )
            target_probabilities_tensor = target_probabilities_from_cosines(
                target_cosines_tensor,
                conch.logit_scale(),
            )
            target_cosines = target_cosines_tensor.cpu().numpy().astype(np.float32)
            target_probabilities = (
                target_probabilities_tensor.cpu().numpy().astype(np.float32)
            )
        features_path = write_trident_conch_features(
            job_root,
            parent_stem,
            coordinates,
            coordinate_attributes,
            normal_embeddings,
            patch_size=contract.patch_size,
        )
    else:
        target_cosines = None
        target_probabilities = None
        features_path = None
    for record in records:
        record.metadata.update(
            {
                "candidate_tile_count": len(records),
                "retained_tissue_patch_count": len(records),
                "tissue_detection_seconds": tissue_detection_seconds,
                "tiling_seconds": tiling_seconds,
                "encoding_seconds": encoding_seconds,
                "raw_preparation_seconds": time.perf_counter() - stage_started,
                "trident_coordinate_attributes": {
                    str(key): (
                        value.item() if isinstance(value, np.generic) else value
                    )
                    for key, value in coordinate_attributes.items()
                },
                "trident_visualization_path": str(visualization_path),
                "trident_features_path": str(features_path) if features_path else None,
                "conch_evidence_available": conch_evidence_available,
            }
        )

    update_trident_wsi_state(
        job_root,
        state_path,
        "segmentation",
        "completed",
        outputs={
            "thumbnail": str(job_root / "thumbnails" / f"{parent_stem}.jpg"),
            "contours": str(job_root / "contours" / f"{parent_stem}.jpg"),
            "contours_geojson": str(
                job_root / "contours_geojson" / f"{parent_stem}.geojson"
            ),
        },
        wsi_identifier=parent_stem,
    )
    update_trident_wsi_state(
        job_root,
        state_path,
        "coords",
        "completed",
        outputs={
            "coords_h5": str(coords_path),
            "coords_viz": str(visualization_path),
        },
        wsi_identifier=parent_stem,
    )
    if features_path is not None:
        update_trident_wsi_state(
            job_root,
            state_path,
            f"patch_features:{TRIDENT_PATCH_ENCODER}",
            "completed",
            outputs={"features_h5": str(features_path)},
            wsi_identifier=parent_stem,
        )

    batch = ParentPatchBatch(
        parent_stem=parent_stem,
        records=records,
        image_embeddings=normal_embeddings,
        image_embeddings_projected=projected_embeddings,
        raw_target_classes_cosine_similarities=target_cosines,
        raw_target_classes_cosine_class_names=target_class_names,
        raw_target_classes_softmax_probabilities=target_probabilities,
        attention_maps=attention_maps,
        cls_attention_weights=cls_attention_weights,
        attention_available=attention_available,
        tiling_seconds=tiling_seconds,
        tissue_detection_seconds=tissue_detection_seconds,
        encoding_seconds=encoding_seconds,
        source_h5_path=str(features_path) if features_path is not None else None,
        conch_evidence_available=conch_evidence_available,
    )
    batch.validate()
    return batch


@contextmanager
def open_trident_patch_reader(
    reference_record: PatchRecord,
    *,
    patch_size: int = TRIDENT_PATCH_SIZE,
    center_on_record: bool = False,
) -> Iterator[Callable[[Sequence[PatchRecord]], list[Image.Image]]]:
    """Open one WSI once and yield a batch reader for routed coordinates.

    Records point to the top-left of the canonical 224-pixel TRIDENT tile.
    Fine segmentation can request a larger crop centered on that tile; its
    top-left coordinate is shifted in level-0 units before TRIDENT rereads it.
    """
    if patch_size < TRIDENT_PATCH_SIZE:
        raise ValueError(
            f"patch_size must be at least {TRIDENT_PATCH_SIZE}, got {patch_size}"
        )
    metadata = reference_record.metadata
    required = (
        "trident_level0_magnification",
        "trident_target_magnification",
    )
    if any(key not in metadata for key in required):
        raise FileNotFoundError(
            "Record lacks the modified-TRIDENT metadata required to reread its patch"
        )
    load_wsi, _, _ = _import_modified_trident()
    source_mpp = metadata.get("level0_mpp_x")
    slide_kwargs = {"lazy_init": False}
    if source_mpp is not None:
        slide_kwargs["mpp"] = float(source_mpp)
    reader_type = metadata.get("trident_reader_type")
    if reader_type:
        slide_kwargs["reader_type"] = str(reader_type)
    custom_mpp_keys = metadata.get("trident_custom_mpp_keys")
    if custom_mpp_keys:
        slide_kwargs["custom_mpp_keys"] = list(custom_mpp_keys)
    max_workers = metadata.get("trident_max_workers")
    if max_workers is not None:
        slide_kwargs["max_workers"] = int(max_workers)
    reference_parent = Path(reference_record.parent_path).expanduser().resolve()
    source_magnification = int(metadata["trident_level0_magnification"])
    target_magnification = int(metadata["trident_target_magnification"])

    with load_wsi(
        slide_path=str(reference_record.parent_path), **slide_kwargs
    ) as slide:

        def read(records: Sequence[PatchRecord]) -> list[Image.Image]:
            records = list(records)
            if not records:
                return []
            for record in records:
                if Path(record.parent_path).expanduser().resolve() != reference_parent:
                    raise DataValidationError(
                        "One TRIDENT patch-reader context cannot mix different WSIs"
                    )
                if int(
                    record.metadata.get("trident_level0_magnification", -1)
                ) != source_magnification or int(
                    record.metadata.get("trident_target_magnification", -1)
                ) != target_magnification:
                    raise DataValidationError(
                        "Routed patches from one WSI have inconsistent magnification metadata"
                    )
            coordinates = np.asarray(
                [[record.patch_x, record.patch_y] for record in records],
                dtype=np.int64,
            )
            if center_on_record and patch_size != TRIDENT_PATCH_SIZE:
                target_margin = (patch_size - TRIDENT_PATCH_SIZE) / 2.0
                level0_margin = int(
                    round(target_margin * source_magnification / target_magnification)
                )
                coordinates -= level0_margin
            patcher = slide.create_patcher(
                patch_size=patch_size,
                src_mag=source_magnification,
                dst_mag=target_magnification,
                overlap=TRIDENT_OVERLAP_PIXELS,
                custom_coords=coordinates,
                coords_only=False,
                pil=True,
            )
            items = list(patcher)
            if len(items) != len(records):
                raise DataValidationError(
                    "TRIDENT returned a different number of patches than routed "
                    f"coordinates: {len(items)} versus {len(records)}"
                )
            images = [item[0].convert("RGB") for item in items]
            if any(image.size != (patch_size, patch_size) for image in images):
                raise DataValidationError(
                    "TRIDENT returned a routed crop with an unexpected size; "
                    f"expected {patch_size}x{patch_size}"
                )
            return images

        yield read


def load_trident_patch(record: PatchRecord) -> Image.Image:
    """Compatibility wrapper that rereads one raw patch through TRIDENT."""
    with open_trident_patch_reader(record) as read:
        return read([record])[0]


def discover_raw_wsis(
    wsi_dir: str | Path,
    *,
    custom_list_of_wsis: str | Path | None = None,
    wsi_ext: Sequence[str] | None = None,
    search_nested: bool = False,
    max_workers: int | None = None,
) -> list[Path]:
    """Discover WSIs with the same input contract as upstream TRIDENT."""
    root = Path(wsi_dir).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)

    _import_modified_trident()
    from trident.IO import collect_valid_slides

    discovered = collect_valid_slides(
        str(root),
        custom_list_path=(
            str(Path(custom_list_of_wsis).expanduser().resolve())
            if custom_list_of_wsis is not None
            else None
        ),
        wsi_ext=list(wsi_ext) if wsi_ext is not None else None,
        search_nested=bool(search_nested),
        max_workers=8 if max_workers is None else max(1, int(max_workers)),
    )
    paths = [Path(path).expanduser().resolve() for path in discovered]
    if not paths:
        scope = "recursively" if search_nested else "at the top level"
        raise FileNotFoundError(f"No valid WSIs found {scope} below {root}")
    return paths


def iter_raw_wsi_batches(
    paths: list[Path], **prepare_kwargs
) -> Iterator[ParentPatchBatch]:
    """Prepare raw WSIs one at a time to keep host/GPU memory bounded."""
    for path in paths:
        yield prepare_raw_wsi(path, **prepare_kwargs)

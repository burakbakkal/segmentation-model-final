"""Run the unchanged current VISTA-Path inference.py once per selected crop.

This is deliberately process-per-crop. It preserves the official script's
foreground detection, adaptive class thresholds, and categorical mask merge.
The surrounding hybrid pipeline still owns CONCH routing and WSI assembly.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Sequence

import numpy as np
from PIL import Image
import torch
from torch import nn


@dataclass(frozen=True)
class OfficialPatchPrediction:
    """One official-script mask and its ordered per-class probability maps."""

    mask: np.ndarray
    probabilities: np.ndarray
    thresholds: np.ndarray
    tissue_skipped: bool


class VistaPathOfficialScriptRunner(nn.Module):
    """Invoke official ``inference.py`` separately for every image crop."""

    def __init__(
        self,
        repository: str | Path,
        checkpoint: str | Path,
        device: str | torch.device = "cuda",
        *,
        python_executable: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.repository = Path(repository).expanduser().resolve()
        self.checkpoint_path = str(Path(checkpoint).expanduser().resolve())
        self.inference_script = self.repository / "inference.py"
        if not self.inference_script.is_file():
            raise FileNotFoundError(
                f"Current official VISTA-Path inference.py is missing: "
                f"{self.inference_script}"
            )
        if not Path(self.checkpoint_path).is_file():
            raise FileNotFoundError(
                f"VISTA-Path checkpoint is missing: {self.checkpoint_path}"
            )
        self.python_executable = str(python_executable or sys.executable)
        self.device = torch.device(device)
        # Existing fine-only timing code reads the module's device via
        # next(parameters()). The subprocess owns the actual VISTA model.
        self._device_marker = nn.Parameter(
            torch.empty(0, device=self.device), requires_grad=False
        )

    def _child_environment(self) -> dict[str, str]:
        environment = os.environ.copy()
        environment["PYTHONUNBUFFERED"] = "1"
        environment["TOKENIZERS_PARALLELISM"] = "false"
        if self.device.type == "cpu":
            environment["CUDA_VISIBLE_DEVICES"] = ""
        elif self.device.type == "cuda":
            visible = environment.get("CUDA_VISIBLE_DEVICES")
            visible_ids = [entry.strip() for entry in visible.split(",")] if visible else []
            index = self.device.index or 0
            if visible_ids:
                if index >= len(visible_ids):
                    raise ValueError(
                        f"Worker CUDA device {index} is outside CUDA_VISIBLE_DEVICES={visible}"
                    )
                environment["CUDA_VISIBLE_DEVICES"] = visible_ids[index]
            else:
                environment["CUDA_VISIBLE_DEVICES"] = str(index)
        return environment

    @staticmethod
    def _probabilities_from_npz(
        path: Path,
        class_names: Sequence[str],
        image_size: tuple[int, int],
    ) -> np.ndarray:
        width, height = image_size
        maps: list[np.ndarray] = []
        with np.load(path, allow_pickle=False) as stored:
            for name in class_names:
                if name not in stored or f"{name}_bbox" not in stored:
                    raise ValueError(f"Official probability archive lacks class {name!r}")
                bounds = np.asarray(stored[f"{name}_bbox"], dtype=np.int64)
                if bounds.shape != (4,):
                    raise ValueError("Official VISTA-Path class bounding region is malformed")
                y0, y1, x0, x1 = map(int, bounds)
                if not (0 <= y0 < y1 <= height and 0 <= x0 < x1 <= width):
                    raise ValueError("Official probability bounding region exceeds crop")
                part = np.asarray(stored[name], dtype=np.float32)
                if part.shape != (y1 - y0, x1 - x0):
                    raise ValueError("Official class probability shape disagrees with region")
                full = np.zeros((height, width), dtype=np.float32)
                full[y0:y1, x0:x1] = part
                maps.append(full)
        return np.stack(maps, axis=0)

    @staticmethod
    def _official_thresholds(probabilities: np.ndarray) -> np.ndarray:
        from skimage.filters import threshold_otsu

        thresholds = []
        for probability in probabilities:
            try:
                thresholds.append(float(threshold_otsu(probability[::2, ::2])))
            except ValueError:
                thresholds.append(0.5)
        return np.asarray(thresholds, dtype=np.float32)

    def predict_official_masks(
        self,
        images: Sequence[Image.Image],
        candidate_names: Sequence[Sequence[str]],
        *,
        batch_size: int,
    ) -> list[OfficialPatchPrediction]:
        """Return masks from one official process *per* input image.

        ``batch_size`` retains the official CLI's pair-batch meaning; it does
        not combine different routed crops into one invocation.
        """
        if len(images) != len(candidate_names):
            raise ValueError("Images and candidate-name groups are not aligned")
        if isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError("Official VISTA-Path batch_size must be positive")
        environment = self._child_environment()
        results: list[OfficialPatchPrediction] = []
        for number, (image, names) in enumerate(zip(images, candidate_names), start=1):
            names = [str(name) for name in names]
            if not names or len(set(names)) != len(names):
                raise ValueError("Each crop needs unique, nonempty VISTA-Path class names")
            width, height = image.size
            if width != height or width not in {224, 512, 1024}:
                raise ValueError(
                    "Official per-crop inference requires a square 224, 512, "
                    "or 1024-pixel input"
                )
            with tempfile.TemporaryDirectory(prefix="vistapath_official_crop_") as temporary:
                working = Path(temporary)
                image_path = working / "crop.png"
                output_dir = working / "output"
                image.convert("RGB").save(image_path)
                command = [
                    self.python_executable,
                    str(self.inference_script),
                    "--checkpoint_file", self.checkpoint_path,
                    "--image_file", str(image_path),
                    "--infer_vis_dir", str(output_dir),
                    "--class_names", *names,
                    "--crop_size", str(width),
                    "--overlap", "0",
                    "--m2f_image_size", "512",
                    "--bbx_random", "1",
                    "--num_workers", "0",
                    "--batch_size", str(batch_size),
                    "--save_mask",
                    "--save_prob",
                ]
                completed = subprocess.run(
                    command,
                    cwd=self.repository,
                    env=environment,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                if completed.returncode:
                    raise RuntimeError(
                        f"Official VISTA-Path inference.py failed for crop {number} "
                        f"(exit {completed.returncode}):\n"
                        f"{completed.stdout[-4000:]}"
                    )
                mask_path = output_dir / "crop.png"
                if not mask_path.is_file():
                    raise RuntimeError("Official VISTA-Path did not save the requested mask")
                with Image.open(mask_path) as handle:
                    mask = np.asarray(handle).copy()
                if mask.shape != (height, width):
                    raise ValueError("Official categorical mask does not match input crop")
                if not np.issubdtype(mask.dtype, np.integer) or (
                    mask.size and (int(mask.min()) < 0 or int(mask.max()) > len(names))
                ):
                    raise ValueError("Official categorical mask has invalid class labels")
                probability_path = output_dir / "crop.npz"
                skipped = not probability_path.is_file()
                probabilities = (
                    np.zeros((len(names), height, width), dtype=np.float32)
                    if skipped
                    else self._probabilities_from_npz(probability_path, names, image.size)
                )
                if skipped and np.any(mask):
                    raise ValueError("Official VISTA-Path omitted probabilities for a nonempty mask")
                thresholds = (
                    np.full(len(names), np.nan, dtype=np.float32)
                    if skipped
                    else self._official_thresholds(probabilities)
                )
                results.append(
                    OfficialPatchPrediction(
                        mask=mask.astype(np.uint8, copy=False),
                        probabilities=probabilities,
                        thresholds=thresholds,
                        tissue_skipped=skipped,
                    )
                )
            print(
                f"Official VISTA-Path inference.py: crop {number}/{len(images)}"
                + (" (tissue skipped)" if skipped else ""),
                flush=True,
            )
        return results

"""Build model components and load inference checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch

from ..config import ModelConfig
from ...inference.pipeline import SelectiveWSISegmenter
from .similarity import FrozenConchService
from .vistapath import VistaPathFineSegmenter
from .vistapath_official_script import VistaPathOfficialScriptRunner


def build_pipeline(
    model_config: ModelConfig,
    device: str | torch.device = "cuda",
    vistapath_checkpoint: str | Path | None = None,
    vistapath_repository: str | Path | None = None,
    vistapath_execution_mode: str = "batched-official",
    include_conch: bool = True,
) -> SelectiveWSISegmenter:
    """Build the requested CONCH and VISTA-Path inference stages."""
    device = torch.device(device)
    conch = (
        FrozenConchService.from_checkpoint(
            model_config.conch_checkpoint,
            device=device,
        )
        if include_conch
        else None
    )

    vistapath = None
    if vistapath_execution_mode not in {
        "batched-official", "official-script", "model-wrapper"
    }:
        raise ValueError(
            "vistapath_execution_mode must be 'batched-official', "
            "'official-script', or 'model-wrapper'"
        )
    if vistapath_checkpoint:
        if vistapath_repository is None:
            raise ValueError(
                "vistapath_repository is required with vistapath_checkpoint"
            )
        if vistapath_execution_mode == "official-script":
            vistapath = VistaPathOfficialScriptRunner(
                vistapath_repository,
                vistapath_checkpoint,
                device,
            )
        else:
            vistapath = VistaPathFineSegmenter.from_checkpoint(
                vistapath_repository,
                vistapath_checkpoint,
                device,
            )
            vistapath.official_equivalent = (
                vistapath_execution_mode == "batched-official"
            )
    return SelectiveWSISegmenter(conch, vistapath)

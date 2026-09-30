"""Typed configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import json

import yaml

from .errors import ConfigurationError

CONCH_INPUT_SIZE = 224
CONCH_PATCH_SIZE = 16
CONCH_MODEL_CONFIG = "conch_ViT-B-16"
CONCH_ATTENTION_SIDE = CONCH_INPUT_SIZE // CONCH_PATCH_SIZE
# CHANGE for SEG Pipeline: attention and tumor attribution now retain six
# summaries after removing redundant concentration summaries.
SPATIAL_SUMMARY_COUNT = 6
# ``other`` is a thresholded coarse fallback, not a CONCH text target. It has
# no text embedding or similarity column and can never be a fine candidate.
OTHER_TARGET_NAME = "other"
OTHER_COLOR = (255, 255, 255)
ROUTING_MODES = (
    "none",
    "rule_based_manual",
    "fine_segmentation_only",
)


@dataclass(frozen=True)
class TissueClass:
    """One user-configured output class and its RGB visualization color."""

    name: str
    color: tuple[int, int, int]
    # Inference prompt sets may assign any unique uint8 label.  The
    # Default configurations leave this unset and therefore use sequential
    # values 1..K.
    output_value: int | None = None

def tissue_output_values(tissue_classes: Sequence[TissueClass]) -> tuple[int, ...]:
    """Return explicit output labels, falling back to sequential values 1..K."""
    values = tuple(
        index if tissue.output_value is None else int(tissue.output_value)
        for index, tissue in enumerate(tissue_classes, start=1)
    )
    if any(value < 0 or value > 255 for value in values):
        raise ConfigurationError(
            "target-class output mask values must be integers between 0 and 255"
        )
    if len(set(values)) != len(values):
        raise ConfigurationError("target-class output mask values must be unique")
    return values


@dataclass
class ModelConfig:
    """Architecture, checkpoint, routing, and visualization settings."""

    conch_checkpoint: str = "checkpoints/conch/pytorch_model.bin"
    routing_mode: str = "none"
    max_probability_upper_threshold: float | None = None
    max_probability_maximum_number: int | None = None
    attention_entropy_upper_threshold: float | None = None
    attention_entropy_maximum_number: int | None = None
    disagreeing_neighbors_lower_threshold: int | None = None
    disagreeing_neighbors_maximum_number: int | None = None
    softmax_probabilities_entropy_lower_threshold: float | None = None
    softmax_probabilities_entropy_maximum_number: int | None = None
    maximum_percentage_for_fine_segmentation: float | None = None
    maximum_number_for_fine_segmentation: int | None = None
    candidate_min_raw_probability: float = 0.0
    candidate_max_classes: int | None = None
    fine_mask_output_scale: int = 2


def _read_mapping(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise ConfigurationError(f"Configuration does not exist: {path}")
    with path.open("r", encoding="utf-8") as handle:
        if path.suffix.lower() == ".json":
            value = json.load(handle)
        else:
            value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ConfigurationError(f"Expected an object at the root of {path}")
    return value


def load_tissue_classes(path: str | Path) -> list[TissueClass]:
    """Load and validate the only classes the pipeline may assign.

    Project files use the unified prompt-set object. Legacy external files may
    still provide the former list of ``name``/``color`` records.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, dict):
        classnames = payload.get("classnames")
        visualization = payload.get("visualization")
        colors = (
            visualization.get("class_colors_rgb")
            if isinstance(visualization, dict)
            else None
        )
        output_mask = payload.get("output_mask")
        value_to_class = (
            output_mask.get("value_to_class")
            if isinstance(output_mask, dict)
            else None
        )
        if not isinstance(classnames, dict) or not classnames:
            raise ConfigurationError("target prompt set must contain classnames")
        if not isinstance(colors, dict):
            raise ConfigurationError(
                "target prompt set must contain visualization.class_colors_rgb"
            )
        if not isinstance(value_to_class, dict):
            raise ConfigurationError(
                "target prompt set must contain output_mask.value_to_class"
            )
        output_values: dict[str, int] = {}
        for raw_value, raw_name in value_to_class.items():
            name = str(raw_name)
            if name == "background":
                continue
            try:
                value = int(raw_value)
            except (TypeError, ValueError) as error:
                raise ConfigurationError(
                    f"Invalid output-mask value: {raw_value!r}"
                ) from error
            if name in output_values:
                raise ConfigurationError(
                    f"Duplicate output-mask assignment for class {name!r}"
                )
            output_values[name] = value
        if set(colors) != set(classnames) or set(output_values) != set(classnames):
            raise ConfigurationError(
                "target prompt set must assign one color and output-mask value "
                "to every classname"
            )
        records = [
            {
                "name": name,
                "color": colors[name],
                "output_value": output_values[name],
            }
            for name in classnames
        ]
    else:
        records = payload
    if not isinstance(records, list) or not records:
        raise ConfigurationError(
            "target prompt set must be a non-empty prompt object or legacy list"
        )
    result: list[TissueClass] = []
    seen: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ConfigurationError(f"Tissue class {index} must be an object")
        name = str(record.get("name", "")).strip()
        color = record.get("color")
        if not name or name in seen:
            raise ConfigurationError(f"Invalid or duplicate tissue class: {name!r}")
        if name.casefold() == OTHER_TARGET_NAME:
            raise ConfigurationError(
                "'other' is reserved as the low-confidence coarse fallback; remove it from "
                "the target prompt set"
            )
        if not isinstance(color, list) or len(color) != 3:
            raise ConfigurationError(f"Class {name!r} must have a three-value RGB color")
        rgb = tuple(int(value) for value in color)
        if any(value < 0 or value > 255 for value in rgb):
            raise ConfigurationError(f"Class {name!r} has an invalid RGB color: {rgb}")
        seen.add(name)
        result.append(
            TissueClass(
                name=name,
                color=rgb,
                output_value=record.get("output_value"),
            )
        )
    if len(result) == 1:
        raise ConfigurationError(
            "the target prompt set contains only one target class "
            f"({result[0].name!r}). Define at least one additional explicit negative "
            "target class, such as 'not tumor', so target probabilities and routing "
            "confidence are meaningful."
        )
    return result


def target_names(tissue_classes: Sequence[TissueClass]) -> list[str]:
    """Return only real configured targets that receive CONCH text embeddings."""
    return [item.name for item in tissue_classes]


def load_model_config(path: str | Path) -> ModelConfig:
    """Load model settings and reject incompatible architectural values."""
    values = _read_mapping(path)
    config = ModelConfig(**values)
    if (
        not isinstance(config.fine_mask_output_scale, int)
        or isinstance(config.fine_mask_output_scale, bool)
        or config.fine_mask_output_scale < 1
    ):
        raise ConfigurationError("fine_mask_output_scale must be a positive integer")
    if not 0 <= config.candidate_min_raw_probability <= 1:
        raise ConfigurationError(
            "candidate_min_raw_probability must be between zero and one"
        )
    if (
        config.candidate_max_classes is not None
        and config.candidate_max_classes < 1
    ):
        raise ConfigurationError(
            "candidate_max_classes must be a positive integer"
        )
    if config.routing_mode not in ROUTING_MODES:
        raise ConfigurationError(
            f"routing_mode must be one of {', '.join(ROUTING_MODES)}"
        )
    if (
        config.max_probability_upper_threshold is not None
        and not 0 <= config.max_probability_upper_threshold <= 1
    ):
        raise ConfigurationError(
            "max_probability_upper_threshold must be between zero and one"
        )
    if (
        config.attention_entropy_upper_threshold is not None
        and not 0 <= config.attention_entropy_upper_threshold <= 1
    ):
        raise ConfigurationError(
            "attention_entropy_upper_threshold must be between zero and one"
        )
    if (
        config.disagreeing_neighbors_lower_threshold is not None
        and (
            isinstance(config.disagreeing_neighbors_lower_threshold, bool)
            or not isinstance(config.disagreeing_neighbors_lower_threshold, int)
            or not 0 <= config.disagreeing_neighbors_lower_threshold <= 8
        )
    ):
        raise ConfigurationError(
            "disagreeing_neighbors_lower_threshold must be an integer between zero and eight"
        )
    if (
        config.softmax_probabilities_entropy_lower_threshold is not None
        and not 0 <= config.softmax_probabilities_entropy_lower_threshold <= 1
    ):
        raise ConfigurationError(
            "softmax_probabilities_entropy_lower_threshold must be between zero and one"
        )
    for name in (
        "max_probability_maximum_number",
        "attention_entropy_maximum_number",
        "disagreeing_neighbors_maximum_number",
        "softmax_probabilities_entropy_maximum_number",
    ):
        value = getattr(config, name)
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise ConfigurationError(f"{name} must be a non-negative integer")
    if (
        config.maximum_percentage_for_fine_segmentation is not None
        and not 0 <= config.maximum_percentage_for_fine_segmentation <= 1
    ):
        raise ConfigurationError(
            "maximum_percentage_for_fine_segmentation must be between zero and one"
        )
    if (
        config.maximum_number_for_fine_segmentation is not None
        and (
            not isinstance(config.maximum_number_for_fine_segmentation, int)
            or isinstance(config.maximum_number_for_fine_segmentation, bool)
            or config.maximum_number_for_fine_segmentation < 0
        )
    ):
        raise ConfigurationError(
            "maximum_number_for_fine_segmentation must be a non-negative integer"
        )
    return config

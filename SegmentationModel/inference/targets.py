"""Inference target prompt-set construction and validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from ..common.config import TissueClass
from ..common.errors import ConfigurationError


STANDARD_CONCH_TEMPLATES = (
    "CLASSNAME.",
    "a photomicrograph showing CLASSNAME.",
    "a photomicrograph of CLASSNAME.",
    "an image of CLASSNAME.",
    "an image showing CLASSNAME.",
    "an example of CLASSNAME.",
    "CLASSNAME is shown.",
    "this is CLASSNAME.",
    "there is CLASSNAME.",
    "a histopathological image showing CLASSNAME.",
    "a histopathological image of CLASSNAME.",
    "a histopathological photograph of CLASSNAME.",
    "a histopathological photograph showing CLASSNAME.",
    "shows CLASSNAME.",
    "presence of CLASSNAME.",
    "CLASSNAME is present.",
    "an H&E stained image of CLASSNAME.",
    "an H&E stained image showing CLASSNAME.",
    "an H&E image showing CLASSNAME.",
    "an H&E image of CLASSNAME.",
    "CLASSNAME, H&E stain.",
    "CLASSNAME, H&E.",
)

BACKGROUND_VALUE_ZERO_ERROR = (
    "mask value 0 is reserved for background areas, i.e. the areas excluded "
    "by tissue segmenter. you can do the following instead : 1) do not use "
    "the value 0 or 2) do not use any tissue segmenter of trident or 3) change "
    "the background mask value from 0 to any other number by using the option "
    "--mask_value_for_areas_excluded_by_tissue_segmenter"
)


def _canonical_target_name(value: str) -> str:
    """Normalize CLI-friendly underscores while preserving human-readable names."""
    name = " ".join(str(value).strip().replace("_", " ").split())
    if not name:
        raise ConfigurationError("target class names must not be empty")
    if name.casefold() == "background":
        raise ConfigurationError(
            "background is reserved for areas excluded by the tissue segmenter "
            "and must not be listed as a target class"
        )
    return name


def normalize_target_classes(values: Sequence[str]) -> tuple[str, ...]:
    """Normalize, deduplicate and bound user-supplied inference targets."""
    names = tuple(_canonical_target_name(value) for value in values)
    if not names:
        raise ConfigurationError("at least one target class is required")
    folded = [name.casefold() for name in names]
    if len(set(folded)) != len(folded):
        raise ConfigurationError("target class names must be unique")
    return names


def _validate_mask_value(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255:
        raise ConfigurationError(f"{label} must be an integer between 0 and 255")
    return int(value)


def _resolve_generated_mask_values(
    class_count: int,
    mask_values: Sequence[int] | None,
    background_value: int,
) -> tuple[int, ...]:
    background_value = _validate_mask_value(
        background_value,
        "--mask_value_for_areas_excluded_by_tissue_segmenter",
    )
    if mask_values is None:
        if class_count > 255:
            raise ConfigurationError(
                "at most 255 target classes can receive automatically assigned "
                "uint8 mask values"
            )
        # The documented default contract is exactly 1, 2, ... in target-class
        # order.  A custom background value that collides with this sequence must
        # be accompanied by explicit --mask_values_of_classes values.
        resolved = list(range(1, class_count + 1))
    else:
        if len(mask_values) != class_count:
            raise ConfigurationError(
                "--mask_values_of_classes must contain exactly one value for "
                "each target class, in the same order"
            )
        resolved = [
            _validate_mask_value(value, "class mask value")
            for value in mask_values
        ]
    if len(set(resolved)) != len(resolved):
        raise ConfigurationError("class mask values must be unique")
    if background_value in resolved:
        if background_value == 0:
            raise ConfigurationError(BACKGROUND_VALUE_ZERO_ERROR)
        raise ConfigurationError(
            f"mask value {background_value} is reserved for areas excluded by "
            "the tissue segmenter; choose distinct class mask values or change "
            "--mask_value_for_areas_excluded_by_tissue_segmenter"
        )
    return tuple(resolved)


def _resolve_generated_colors(
    class_count: int,
    visualization_colors: Sequence[Sequence[int]] | None,
) -> tuple[tuple[int, int, int], ...]:
    if visualization_colors is None:
        raise ConfigurationError(
            "--visualization_colors_of_classes is required when --target-classes "
            "is used"
        )
    if len(visualization_colors) != class_count:
        raise ConfigurationError(
            "--visualization_colors_of_classes must contain exactly one RGB "
            "color for each target class, in the same order"
        )
    resolved = []
    for color in visualization_colors:
        if len(color) != 3 or any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 0 <= value <= 255
            for value in color
        ):
            raise ConfigurationError(
                "every visualization color must contain three integers between "
                "0 and 255"
            )
        resolved.append(tuple(int(value) for value in color))
    return tuple(resolved)


def build_generated_prompt_set(
    target_classes: Sequence[str],
    *,
    visualization_colors: Sequence[Sequence[int]] | None,
    mask_values: Sequence[int] | None = None,
    background_output_value: int = 0,
) -> dict:
    """Build the canonical inference prompt JSON in user-supplied class order."""
    names = normalize_target_classes(target_classes)
    colors = _resolve_generated_colors(len(names), visualization_colors)
    output_values = _resolve_generated_mask_values(
        len(names), mask_values, background_output_value
    )
    return {
        "classnames": {
            name: {"aliases": [name]}
            for name in names
        },
        "templates": list(STANDARD_CONCH_TEMPLATES),
        "output_mask": {
            "value_to_class": {
                str(background_output_value): "background",
                **{
                    str(value): name
                    for value, name in zip(output_values, names)
                },
            }
        },
        "visualization": {
            "class_colors_rgb": {
                name: list(color)
                for name, color in zip(names, colors)
            }
        },
    }


def _validate_prompt_payload(
    payload: object, path: Path
) -> tuple[tuple[TissueClass, ...], int]:
    """Validate the project prompt schema and return ordered target metadata."""
    if not isinstance(payload, dict):
        raise ConfigurationError(f"Prompt set {path} must contain a JSON object")
    classnames = payload.get("classnames")
    if not isinstance(classnames, dict) or not classnames:
        raise ConfigurationError(f"Prompt set {path} must contain classnames")
    declared_names = tuple(str(name) for name in classnames)
    names = normalize_target_classes(declared_names)
    if names != declared_names:
        raise ConfigurationError(
            f"Prompt set {path} classnames must use normalized display names "
            "(spaces instead of underscores)"
        )
    for name, entry in classnames.items():
        if not isinstance(entry, dict) or "aliases" not in entry:
            raise ConfigurationError(
                f"Prompt class {name!r} in {path} must contain aliases"
            )
        aliases = entry["aliases"]
        if not isinstance(aliases, list) or not aliases or not all(
            isinstance(alias, str) and alias.strip() for alias in aliases
        ):
            raise ConfigurationError(
                f"Prompt class {name!r} in {path} must provide non-empty aliases"
            )
    templates = payload.get("templates")
    if not isinstance(templates, list) or not templates or not all(
        isinstance(template, str) and template.strip() for template in templates
    ):
        raise ConfigurationError(f"Prompt set {path} must contain templates")

    output_mask = payload.get("output_mask")
    value_to_class = (
        output_mask.get("value_to_class")
        if isinstance(output_mask, dict)
        else None
    )
    if not isinstance(value_to_class, dict):
        raise ConfigurationError(
            f"Prompt set {path} must contain output_mask.value_to_class"
        )
    output_values_by_name: dict[str, int] = {}
    background_values: list[int] = []
    for raw_value, raw_name in value_to_class.items():
        try:
            value = int(raw_value)
        except (TypeError, ValueError) as error:
            raise ConfigurationError(
                f"Prompt set {path} has a non-integer output mask value {raw_value!r}"
            ) from error
        if str(value) != str(raw_value) or not 0 <= value <= 255:
            raise ConfigurationError(
                f"Prompt set {path} output mask values must be canonical integers "
                "between 0 and 255"
            )
        name = str(raw_name)
        if name == "background":
            background_values.append(value)
            continue
        if name not in names:
            raise ConfigurationError(
                f"Prompt set {path} output mask value {value} names unknown class {name!r}"
            )
        if name in output_values_by_name:
            raise ConfigurationError(
                f"Prompt set {path} assigns class {name!r} more than one output value"
            )
        output_values_by_name[name] = value
    if len(background_values) != 1:
        raise ConfigurationError(
            f"Prompt set {path} output_mask.value_to_class must assign exactly "
            "one mask value to background"
        )
    background_output_value = background_values[0]
    if background_output_value in output_values_by_name.values():
        raise ConfigurationError(
            f"Prompt set {path} assigns the background mask value to a target class"
        )
    if set(output_values_by_name) != set(names):
        raise ConfigurationError(
            f"Prompt set {path} output_mask.value_to_class must assign exactly one "
            "value to every target class"
        )

    visualization = payload.get("visualization")
    colors = (
        visualization.get("class_colors_rgb")
        if isinstance(visualization, dict)
        else None
    )
    if not isinstance(colors, dict) or set(colors) != set(names):
        raise ConfigurationError(
            f"Prompt set {path} visualization.class_colors_rgb must contain "
            "exactly the target classes"
        )
    tissues = []
    for name in names:
        color = colors[name]
        if (
            not isinstance(color, list)
            or len(color) != 3
            or any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or not 0 <= value <= 255
                for value in color
            )
        ):
            raise ConfigurationError(
                f"Prompt class {name!r} in {path} has an invalid RGB color"
            )
        tissues.append(
            TissueClass(
                name=name,
                color=tuple(color),
                output_value=output_values_by_name[name],
            )
        )
    return tuple(tissues), background_output_value


def write_generated_prompt_set(
    target_classes: Sequence[str],
    output_path: str | Path,
    *,
    visualization_colors: Sequence[Sequence[int]] | None,
    mask_values: Sequence[int] | None = None,
    background_output_value: int = 0,
) -> tuple[Path, tuple[TissueClass, ...], int]:
    """Atomically persist a generated prompt set without reordering its classes."""
    path = Path(output_path).expanduser().resolve()
    payload = build_generated_prompt_set(
        target_classes,
        visualization_colors=visualization_colors,
        mask_values=mask_values,
        background_output_value=background_output_value,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    tissues, background = _validate_prompt_payload(payload, path)
    return path, tissues, background


def load_inference_prompt_set(
    prompt_set_path: str | Path,
) -> tuple[Path, tuple[TissueClass, ...], int]:
    """Load one existing inference prompt set under the strict output contract."""
    path = Path(prompt_set_path).expanduser().resolve()
    if not path.is_file():
        raise ConfigurationError(f"Prompt set does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ConfigurationError(f"Could not read prompt set {path}: {error}") from error
    tissues, background = _validate_prompt_payload(payload, path)
    return path, tissues, background


def resolve_inference_targets(
    *,
    target_classes: Sequence[str] | None,
    prompt_set_path: str | Path | None,
    generated_prompt_path: str | Path,
    visualization_colors: Sequence[Sequence[int]] | None = None,
    mask_values: Sequence[int] | None = None,
    background_output_value: int | None = None,
) -> tuple[Path, tuple[TissueClass, ...], int]:
    """Require exactly one target-specification method for inference."""
    if target_classes is not None and prompt_set_path is not None:
        raise ConfigurationError(
            "you cant use both methods to specify target classes, only use one"
        )
    if target_classes is None and prompt_set_path is None:
        raise ConfigurationError(
            "specify target classes with argument --target-classes or specify "
            "path to prompt set json file with --prompt-set-path"
        )
    if target_classes is not None:
        return write_generated_prompt_set(
            target_classes,
            generated_prompt_path,
            visualization_colors=visualization_colors,
            mask_values=mask_values,
            background_output_value=(
                0 if background_output_value is None else background_output_value
            ),
        )
    if (
        visualization_colors is not None
        or mask_values is not None
        or background_output_value is not None
    ):
        raise ConfigurationError(
            "--visualization_colors_of_classes, --mask_values_of_classes and "
            "--mask_value_for_areas_excluded_by_tissue_segmenter are only valid "
            "with --target-classes; a prompt-set JSON already defines these values"
        )
    return load_inference_prompt_set(prompt_set_path)

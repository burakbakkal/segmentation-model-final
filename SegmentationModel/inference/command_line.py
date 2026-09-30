"""Inference-only command-line parsing, validation, and dispatch helpers."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
import sys

from ..common.config import (
    ModelConfig,
    load_model_config,
)
from ..common.errors import ConfigurationError
from .routing import SpecialFineSegmentationRule

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPOSITORY_ROOT = PROJECT_ROOT.parent

DEFAULT_SPECIAL_ROUTING_RULE_MAXIMUM_NUMBER = 1000

DEFAULT_VISTAPATH_CHECKPOINT = (
    "/tmp/vistapath_current_checkpoints/pytorch_model.bin"
)

RUN_METADATA_README = """# Segmentation pipeline run metadata

`run.json` records the shared configuration used for every WSI in this
segmentation inference run. It is a pipeline-level configuration file, not a
per-WSI prediction file. Per-WSI evidence and results are stored under
`../h5_files_per_wsi/`.

## Routing configuration

The `routing_configurations` object contains:

| Field | Meaning |
|---|---|
| `routing_mode` | Active routing family: `none`, `rule_based`, or `fine_segmentation_only`. |
| `max_softmax_probability_upper_threshold` | General low-confidence rule: match when the highest raw target probability is at or below this value. |
| `max_softmax_probability_limit_for_number_of_patches` | Per-WSI cap applied to the low-confidence rule. |
| `attention_entropy_upper_threshold` | General focused-attention rule: match when normalized attention entropy is at or below this value. |
| `attention_entropy_limit_for_number_of_patches` | Per-WSI cap applied to the focused-attention rule. |
| `disagreeing_neighbors_lower_threshold` | General neighbor rule: match when the number of disagreeing available neighbors is at or above this value. |
| `disagreeing_neighbors_limit_for_number_of_patches` | Per-WSI cap applied to the neighbor-disagreement rule. |
| `softmax_probabilities_entropy_lower_threshold` | General class-uncertainty rule: match when normalized target-softmax entropy is at or above this value. |
| `softmax_probabilities_entropy_limit_for_number_of_patches` | Per-WSI cap applied to the high-softmax-entropy rule. |
| `fine_segmentation_limit_for_percentage_of_patches` | Optional overall general-routing cap expressed as a fraction of retained patches. |
| `fine_segmentation_limit_for_number_of_patches` | Optional overall general-routing cap expressed as an absolute patch count. |

A JSON `null` threshold means that rule was not enabled. Special-rule details
are stored in each per-WSI HDF5 because their selected classes and outcomes are
part of the auditable WSI result.

## Candidate selection

| Field | Meaning |
|---|---|
| `candidate_fine_segmentation_class_min_softmax_probability` | Minimum raw target-class probability required for ordinary fine-segmentation candidate selection. |
| `max_number_of_candidate_classes_for_fine_segmentation` | Maximum ordinary candidate classes fine segmented for one routed patch. |
| `fine_segmentation_empty_area_label` | Empty-pixel policy: the routed patch's raw CONCH label in hybrid inference, the largest-predicted-area class in fine-only inference, or an explicitly configured fixed output-mask label. |

Special rules may force their configured target class independently of the
ordinary candidate probability threshold.

## Input, tiling and encoder configuration

| Field | Meaning |
|---|---|
| `wsi_dir` | Root directory from which source WSIs were discovered. |
| `gpu` | Deprecated single GPU index used when `gpus` is not supplied. |
| `gpus` | Ordered process-level GPU list used for round-robin WSI sharding. |
| `wsi_identifier_scheme` | Original TRIDENT filename-stem output-name scheme. |
| `tissue_segmenter` | TRIDENT tissue segmenter used before tiling. |
| `hest_confidence_threshold` | HEST confidence threshold, or `null` when another segmenter was used. |
| `target_magnification` | Fixed tiling magnification; currently 20x. |
| `target_mpp` | Fixed target resolution; currently 0.5 microns per pixel. |
| `patch_size` | TRIDENT patch side: 224 normally, or 512 in fine-segmentation-only mode. |
| `patch_overlap_pixels` | Requested TRIDENT overlap in pixels: 0 by default; use 168 for CONCH's published 75% setting. Fine-segmentation-only mode always uses 0. |
| `patch_encoder` | Frozen CONCH v1 normally; `none` in fine-segmentation-only mode. |
| `feat_batch_size` | CONCH feature-extraction batch size, or `null` when CONCH is disabled. |
| `coarse_only_segmentation` | Whether fine segmentation was disabled for the run. |
| `fine_segmentation_only` | Whether every retained patch and every configured class was sent directly to VISTA-Path. |

Target-class definitions, aliases, colors and output-mask values live in the
selected/generated prompt-set JSON and in each final per-WSI HDF5. They are not
duplicated in `run.json`.
"""

def _write_run_metadata_readme(metadata_directory: Path) -> Path:
    """Write human-readable documentation beside ``run.json``."""
    metadata_directory.mkdir(parents=True, exist_ok=True)
    path = metadata_directory / "README.md"
    temporary = path.with_suffix(".md.partial")
    temporary.write_text(RUN_METADATA_README, encoding="utf-8")
    temporary.replace(path)
    return path

class _StartSpecialFineSegmentationRule(argparse.Action):
    """Start one repeatable special routing rule in command-line order."""

    def __call__(self, parser, namespace, values, option_string=None):
        rules = list(getattr(namespace, self.dest, None) or [])
        rules.append({"target_class": values})
        setattr(namespace, self.dest, rules)

class _SetSpecialFineSegmentationRuleField(argparse.Action):
    """Set one optional bound on the most recently declared special rule."""

    def __init__(self, *args, rule_field: str, **kwargs):
        self.rule_field = rule_field
        super().__init__(*args, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        destination = "special_rule_for_fine_segmentation"
        rules = list(getattr(namespace, destination, None) or [])
        if not rules:
            parser.error(
                f"{option_string} must follow "
                "--special-rule-for-fine-segmentation TARGET_CLASS"
            )
        current = dict(rules[-1])
        if self.rule_field in current:
            parser.error(
                f"{option_string} was supplied more than once for the same "
                "special fine-segmentation rule"
            )
        current[self.rule_field] = values
        rules[-1] = current
        setattr(namespace, destination, rules)

def _probability(value: str) -> float:
    """Parse a user-supplied probability in the inclusive interval [0, 1]."""
    try:
        probability = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("probability must be a number") from error
    if not 0 <= probability <= 1:
        raise argparse.ArgumentTypeError("probability must be between zero and one")
    return probability

def _rgb_color(value: str) -> tuple[int, int, int]:
    """Parse one ordered RGB color written as R,G,B."""
    parts = [part.strip() for part in str(value).split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "RGB colors must use the format R,G,B, for example 255,0,0"
        )
    try:
        color = tuple(int(part) for part in parts)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "RGB color channels must be integers"
        ) from error
    if any(not 0 <= channel <= 255 for channel in color):
        raise argparse.ArgumentTypeError(
            "RGB color channels must be between 0 and 255"
        )
    return color

def _cosine_similarity(value: str) -> float:
    """Parse a cosine similarity in the inclusive interval [-1, 1]."""
    try:
        similarity = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "cosine similarity must be a number"
        ) from error
    if not -1 <= similarity <= 1:
        raise argparse.ArgumentTypeError(
            "cosine similarity must be between minus one and one"
        )
    return similarity

def _nonnegative_integer_or_unlimited(value: str) -> int | None:
    """Parse a non-negative cap or an explicit unlimited sentinel."""
    if value.strip().casefold() in {"unlimited", "none"}:
        return None
    try:
        maximum = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "maximum number must be a non-negative integer or 'unlimited'"
        ) from error
    if maximum < 0:
        raise argparse.ArgumentTypeError(
            "maximum number must be non-negative"
        )
    return maximum

def _resolve_tif_mask_outputs(values: list[str] | None) -> tuple[str, ...]:
    """Accept 20x, 40x, or both (including one quoted ``"20x 40x"`` token)."""
    flattened = [
        item
        for value in (values or ["20x"])
        for item in str(value).split()
    ]
    if flattened not in (["20x"], ["40x"], ["20x", "40x"]):
        raise ValueError(
            "--tif-mask-output accepts only: 20x, 40x, or 20x 40x"
        )
    return tuple(flattened)

def _resolve_routing_rule_arguments(
    values: list[str] | None,
    *,
    configured_threshold: float | int | None,
    configured_maximum_number: int | None,
    standard_threshold: float | int,
    integer_threshold: bool = False,
    option_name: str,
) -> tuple[float | int | None, int | None]:
    """Resolve ``--rule [threshold [maximum_number]]`` over YAML values."""
    if values is None:
        return configured_threshold, configured_maximum_number
    if len(values) > 2:
        raise ValueError(
            f"{option_name} accepts at most THRESHOLD and MAXIMUM_NUMBER"
        )
    try:
        threshold = (
            standard_threshold
            if not values
            else (int(values[0]) if integer_threshold else float(values[0]))
        )
    except ValueError as error:
        expected = "an integer" if integer_threshold else "a number"
        raise ValueError(f"{option_name} threshold must be {expected}") from error
    maximum_number = None
    if len(values) == 2:
        try:
            maximum_number = int(values[1])
        except ValueError as error:
            raise ValueError(
                f"{option_name} MAXIMUM_NUMBER must be an integer"
            ) from error
        if maximum_number < 0:
            raise ValueError(
                f"{option_name} MAXIMUM_NUMBER must be non-negative"
            )
    return threshold, maximum_number

def _resolve_inference_routing_mode(
    manual_thresholds: tuple[float | int | None, ...],
    special_rules_requested: bool = False,
) -> str:
    """Activate rule-based routing only when a rule is explicitly requested."""
    manual_requested = any(value is not None for value in manual_thresholds)
    return (
        "rule_based_manual"
        if manual_requested or special_rules_requested
        else "none"
    )


def _resolve_special_fine_segmentation_rules(
    values: list[dict[str, object]] | None,
    configured_target_names: list[str],
) -> tuple[SpecialFineSegmentationRule, ...]:
    """Validate repeatable class-specific intersections of optional bounds."""
    if not values:
        return ()
    class_lookup = {
        name.replace("_", " ").strip().casefold(): name
        for name in configured_target_names
    }
    probability_fields = (
        "minimum_target_softmax_probability",
        "maximum_target_softmax_probability",
        "minimum_attention_normalized_entropy",
        "maximum_attention_normalized_entropy",
        "minimum_softmax_probabilities_normalized_entropy",
        "maximum_softmax_probabilities_normalized_entropy",
    )
    cosine_fields = (
        "minimum_target_cosine_similarity",
        "maximum_target_cosine_similarity",
    )
    integer_fields = (
        "minimum_disagreeing_neighbors",
        "maximum_disagreeing_neighbors",
    )
    result: list[SpecialFineSegmentationRule] = []
    for raw_rule in values:
        raw_name = str(raw_rule["target_class"])
        normalized_name = raw_name.replace("_", " ").strip().casefold()
        if normalized_name not in class_lookup:
            raise ValueError(
                f"Unknown special fine-segmentation class {raw_name!r}; "
                f"configured classes are {configured_target_names}"
            )
        resolved: dict[str, object] = {
            "target_class": class_lookup[normalized_name]
        }
        for field in cosine_fields:
            if field not in raw_rule:
                continue
            try:
                value = float(raw_rule[field])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Special-rule {field} must be a number"
                ) from error
            if not -1 <= value <= 1:
                raise ValueError(
                    f"Special-rule {field} must be between minus one and one"
                )
            resolved[field] = value
        for field in probability_fields:
            if field not in raw_rule:
                continue
            try:
                value = float(raw_rule[field])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Special-rule {field} must be a number"
                ) from error
            if not 0 <= value <= 1:
                raise ValueError(
                    f"Special-rule {field} must be between zero and one"
                )
            resolved[field] = value
        for field in integer_fields:
            if field not in raw_rule:
                continue
            try:
                value = int(str(raw_rule[field]))
            except ValueError as error:
                raise ValueError(
                    f"Special-rule {field} must be an integer"
                ) from error
            if not 0 <= value <= 8:
                raise ValueError(
                    f"Special-rule {field} must be between zero and eight"
                )
            resolved[field] = value
        raw_maximum = raw_rule.get(
            "maximum_number",
            DEFAULT_SPECIAL_ROUTING_RULE_MAXIMUM_NUMBER,
        )
        if raw_maximum is None:
            maximum_number = None
        else:
            try:
                maximum_number = int(str(raw_maximum))
            except ValueError as error:
                raise ValueError(
                    "Special-rule maximum number must be an integer or unlimited"
                ) from error
        if maximum_number is not None and maximum_number < 0:
            raise ValueError("Special-rule maximum number must be non-negative")
        resolved["maximum_number"] = maximum_number
        for label, lower_field, upper_field in (
            (
                "target cosine similarity",
                "minimum_target_cosine_similarity",
                "maximum_target_cosine_similarity",
            ),
            (
                "target softmax probability",
                "minimum_target_softmax_probability",
                "maximum_target_softmax_probability",
            ),
            (
                "attention entropy",
                "minimum_attention_normalized_entropy",
                "maximum_attention_normalized_entropy",
            ),
            (
                "neighbor disagreement",
                "minimum_disagreeing_neighbors",
                "maximum_disagreeing_neighbors",
            ),
            (
                "softmax probability entropy",
                "minimum_softmax_probabilities_normalized_entropy",
                "maximum_softmax_probabilities_normalized_entropy",
            ),
        ):
            lower = resolved.get(lower_field)
            upper = resolved.get(upper_field)
            if lower is not None and upper is not None and lower > upper:
                raise ValueError(
                    f"Special-rule {label} bounds must satisfy min <= max"
                )
        result.append(SpecialFineSegmentationRule(**resolved))
    return tuple(result)

def _add_candidate_probability_argument(parser: argparse.ArgumentParser) -> None:
    """Expose the fine-candidate probability floor on relevant commands."""
    parser.add_argument(
        "--candidate-min-softmax-probability",
        dest="candidate_min_raw_probability",
        type=_probability,
        default=None,
        help=(
            "Inclusive frozen-CONCH raw target softmax probability required for "
            "a target class to remain a fine-mask candidate. The default is 0, "
            "which retains all configured classes unless a class cap is set."
        ),
    )

def _candidate_probability(args, model_config) -> float:
    """Resolve a CLI candidate cutoff over the model-config default."""
    override = getattr(args, "candidate_min_raw_probability", None)
    if override is not None:
        return float(override)
    return float(model_config.candidate_min_raw_probability)

def _candidate_class_count(value: str) -> int:
    """Parse the supported number of fine-mask candidate classes."""
    try:
        count = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "candidate class count must be an integer"
        ) from error
    if count < 1:
        raise argparse.ArgumentTypeError(
            "candidate class count must be at least one"
        )
    return count


def _positive_integer(value: str) -> int:
    """Parse an unrestricted positive integer CLI value."""

    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "value must be a positive integer"
        ) from error
    if parsed < 1:
        raise argparse.ArgumentTypeError(
            "value must be a positive integer"
        )
    return parsed

def _add_candidate_count_argument(parser: argparse.ArgumentParser) -> None:
    """Expose the maximum fine-candidate count on relevant commands."""
    parser.add_argument(
        "--candidate-max-classes",
        "--candidate_max_classes",
        dest="candidate_max_classes",
        type=_candidate_class_count,
        default=None,
        help=(
            "Maximum number of target classes retained per patch after the "
            "softmax-probability cutoff. Values larger than the configured "
            "target-class count are automatically clamped to that count. "
            "By default, all configured target classes are retained."
        ),
    )

def _maximum_candidate_classes(args, model_config, target_class_count: int) -> int:
    """Resolve and clamp the requested candidate count to available targets."""
    if target_class_count < 1:
        raise ValueError("At least one target class is required")
    override = getattr(args, "candidate_max_classes", None)
    configured = model_config.candidate_max_classes
    requested = (
        int(override)
        if override is not None
        else target_class_count if configured is None else int(configured)
    )
    return min(requested, target_class_count)

def add_inference_base_arguments(parser: argparse.ArgumentParser) -> None:
    """Add model and CONCH-checkpoint options required by inference."""
    parser.add_argument(
        "--model-config",
        default=None,
        help=(
            "Optional model-profile YAML containing explicit overrides. When "
            "omitted, built-in ModelConfig defaults are used directly."
        ),
    )
    parser.add_argument(
        "--patch_encoder_ckpt_path",
        default=None,
        metavar="PATH",
        help=(
            "Local CONCH v1 checkpoint path. Normal inference requires this "
            "option; fine-segmentation-only inference does not run CONCH."
        ),
    )
def load_inference_model_config(args: argparse.Namespace) -> ModelConfig:
    """Load inference model defaults and resolve the CONCH checkpoint path."""
    model = (
        load_model_config(args.model_config)
        if args.model_config
        else ModelConfig()
    )
    supplied_conch_checkpoint = getattr(args, "patch_encoder_ckpt_path", None)
    if supplied_conch_checkpoint:
        model.conch_checkpoint = supplied_conch_checkpoint
    for attr in ("conch_checkpoint",):
        configured = getattr(model, attr)
        if configured:
            value = Path(configured)
            if not value.is_absolute():
                setattr(model, attr, str(REPOSITORY_ROOT / value))
    return model


ParserConfigurer = Callable[[argparse.ArgumentParser], None]


def build_standalone_parser(
    configure_parser: ParserConfigurer,
    program_name: str,
) -> argparse.ArgumentParser:
    """Build an ordinary parser dedicated to the inference executable."""
    parser = argparse.ArgumentParser(prog=program_name)
    configure_parser(parser)
    return parser


def run_standalone_command(
    configure_parser: ParserConfigurer,
    program_name: str,
    argv: Sequence[str] | None = None,
) -> int:
    """Parse and dispatch inference with stable error and interrupt codes."""
    parser = build_standalone_parser(configure_parser, program_name)
    args = parser.parse_args(argv)
    try:
        return int(args.function(args))
    except ConfigurationError as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        return 2
    except KeyboardInterrupt:
        return 130

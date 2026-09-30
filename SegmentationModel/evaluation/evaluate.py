"""Evaluate saved categorical segmentation arrays.

The :command:`python -m SegmentationModel.evaluation.evaluate` module compares a NumPy label
array with a ground-truth NumPy array using the configured tissue ontology.  It
prints multiclass segmentation metrics and can persist the same result as JSON.
This command performs no model inference.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..common.config import load_tissue_classes
from ..common.utils.reproducibility import write_json_atomic
from .command_line import run_standalone_command
from .metrics import multiclass_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def command_evaluate(args: argparse.Namespace) -> int:
    """Compute multiclass metrics for one prediction/target array pair.

    Args:
        args: Parsed paths, tissue ontology, ignore index, and optional output.

    Returns:
        ``0`` after metrics are printed and optionally written.
    """
    prediction = np.load(args.prediction)
    target = np.load(args.target)
    tissues = load_tissue_classes(args.tissue_classes)
    metrics = multiclass_metrics(prediction, target, len(tissues), ignore_index=args.ignore_index)
    if args.output:
        write_json_atomic(args.output, metrics)
    print(json.dumps(metrics, indent=2))
    return 0


def configure_parser(evaluate: argparse.ArgumentParser) -> None:
    """Add saved-array evaluation arguments to a dedicated parser."""
    evaluate.add_argument("--prediction", required=True)
    evaluate.add_argument("--target", required=True)
    evaluate.add_argument(
        "--tissue-classes",
        default=str(PROJECT_ROOT / "input/prompt_sets/histoselect_prompt_set.json"),
    )
    evaluate.add_argument("--ignore-index", type=int, default=-2)
    evaluate.add_argument("--output")
    evaluate.set_defaults(function=command_evaluate)


def main(argv: list[str] | None = None) -> int:
    """Run the standalone saved-array evaluator.

    Args:
        argv: Optional argument sequence excluding the executable name.

    Returns:
        Process exit status.
    """
    return run_standalone_command(
        configure_parser, "python -m SegmentationModel.evaluation.evaluate", argv
    )


if __name__ == "__main__":
    raise SystemExit(main())

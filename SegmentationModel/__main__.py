"""Direct users to the inference and evaluation Python modules."""

import sys


COMMANDS = (
    "python -m SegmentationModel.inference.infer",
    "python -m SegmentationModel.evaluation.evaluate",
)

print(
    "This package has no umbrella CLI or subcommands. Use one module:\n  "
    + "\n  ".join(COMMANDS),
    file=sys.stderr,
)
raise SystemExit(2)

"""Direct users to the inference and evaluation command interfaces."""

import sys


COMMANDS = (
    "SegmentationModel-infer",
    "SegmentationModel-evaluate",
)

print(
    "This package has no umbrella CLI or subcommands. Use one executable:\n  "
    + "\n  ".join(COMMANDS),
    "\n\nOr use the corresponding Python modules:\n"
    "  python -m SegmentationModel.inference.infer\n"
    "  python -m SegmentationModel.evaluation.evaluate",
    file=sys.stderr,
)
raise SystemExit(2)

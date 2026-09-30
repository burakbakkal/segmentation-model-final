"""Direct users to the inference Python module."""

import sys


INFERENCE_COMMAND = "python -m SegmentationModel.inference.infer"

print(
    "This package has no umbrella CLI or subcommands. Use:\n  "
    + INFERENCE_COMMAND,
    file=sys.stderr,
)
raise SystemExit(2)

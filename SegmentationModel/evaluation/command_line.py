"""Evaluation-only command-line dispatch helpers."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import sys

from ..common.errors import ConfigurationError


ParserConfigurer = Callable[[argparse.ArgumentParser], None]


def build_standalone_parser(
    configure_parser: ParserConfigurer,
    program_name: str,
) -> argparse.ArgumentParser:
    """Build one parser for the standalone evaluator."""
    parser = argparse.ArgumentParser(prog=program_name)
    configure_parser(parser)
    return parser


def run_standalone_command(
    configure_parser: ParserConfigurer,
    program_name: str,
    argv: Sequence[str] | None = None,
) -> int:
    """Parse and dispatch evaluation with stable exit codes."""
    parser = build_standalone_parser(configure_parser, program_name)
    args = parser.parse_args(argv)
    try:
        return int(args.function(args))
    except ConfigurationError as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        return 2
    except KeyboardInterrupt:
        return 130

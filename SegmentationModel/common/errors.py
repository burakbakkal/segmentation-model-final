"""Project-specific exception types and durable error logging."""

from datetime import datetime, timezone
from pathlib import Path


class ConfigurationError(ValueError):
    """Raised when a user configuration is internally inconsistent."""


class DataValidationError(ValueError):
    """Raised when processed patch data cannot be aligned safely."""


class RecoverablePipelineError(RuntimeError):
    """Raised for a per-parent failure that may use the coarse fallback."""



def record_error(
    path: str | Path,
    stage: str,
    parent: str,
    error: BaseException,
) -> None:
    """Append one timestamped pipeline failure to a tab-separated log."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).isoformat()
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            f"{timestamp}\t{stage}\t{parent}\t"
            f"{type(error).__name__}: {error}\n"
        )

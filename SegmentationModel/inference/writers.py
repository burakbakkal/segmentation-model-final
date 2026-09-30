"""Per-parent HDF5 output writer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import h5py
import numpy as np


def _write_string_dataset(handle: h5py.File, key: str, values: list[str]) -> None:
    handle.create_dataset(key, data=np.asarray(values, dtype=h5py.string_dtype("utf-8")))


def write_parent_h5(path: str | Path, arrays: Mapping[str, Any], attributes: Mapping[str, Any]) -> None:
    """Atomically write aligned parent arrays and descriptive HDF5 attributes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with h5py.File(temporary, "w") as handle:
        for key, value in arrays.items():
            if value is None:
                continue
            if isinstance(value, (list, tuple)) and (not value or isinstance(value[0], str)):
                _write_string_dataset(handle, key, list(value))
            else:
                array = np.asarray(value)
                compression = "gzip" if array.ndim >= 2 and array.size > 1024 else None
                handle.create_dataset(key, data=array, compression=compression)
        for key, value in attributes.items():
            handle.attrs[key] = value
    temporary.replace(path)

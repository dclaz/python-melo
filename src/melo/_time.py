"""Time handling.

The rating models only care about the *order* of time periods and which
matches share a period.  Numeric time indices are kept as they are.  Dates,
datetimes and ISO strings are converted to days since the Unix epoch, so a
calendar column works just as well as a round number.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any

import numpy as np

__all__ = ["as_day", "as_days"]


def _one(value: Any) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("times must be numeric or date-like, not bool")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, np.datetime64):
        if np.isnat(value):
            raise ValueError("NaT is not a valid time")
        return float(value.astype("datetime64[D]").astype(np.int64))
    if isinstance(value, np.generic):
        return float(value)
    if isinstance(value, _dt.datetime):
        return float(value.date().toordinal() - _dt.date(1970, 1, 1).toordinal())
    if isinstance(value, _dt.date):
        return float(value.toordinal() - _dt.date(1970, 1, 1).toordinal())
    if isinstance(value, str):
        text = value.strip()
        try:
            return float(text)
        except ValueError:
            pass
        try:
            if len(text) <= 10:
                return float(
                    _dt.date.fromisoformat(text).toordinal() - _dt.date(1970, 1, 1).toordinal()
                )
            return float(_dt.datetime.fromisoformat(text).timestamp() / 86400.0)
        except ValueError as exc:
            raise ValueError(f"cannot interpret {value!r} as a time") from exc
    # pandas.Timestamp and compatible objects
    if hasattr(value, "toordinal"):
        return float(value.toordinal() - _dt.date(1970, 1, 1).toordinal())
    raise TypeError(f"cannot interpret {value!r} as a time")


def as_day(value: Any) -> float:
    """Normalise one time value to a float (days since 1970 for dates)."""
    return _one(value)


def as_days(values: Any) -> np.ndarray:
    """Normalise a scalar or sequence of times to a float array."""
    if isinstance(values, np.ndarray):
        if np.issubdtype(values.dtype, np.number):
            return values.astype(np.float64, copy=False).ravel()
        if np.issubdtype(values.dtype, np.datetime64):
            days = values.astype("datetime64[D]").astype(np.int64).astype(np.float64)
            return days.ravel()
        if values.ndim == 0:
            return np.array([_one(values.item())], dtype=np.float64)
        return np.array([_one(item) for item in values.ravel()], dtype=np.float64)
    if isinstance(values, (str, bytes, _dt.date, _dt.datetime, np.datetime64)) or np.isscalar(
        values
    ):
        if isinstance(values, bytes):
            values = values.decode()
        if isinstance(values, (int, float, np.integer, np.floating)) and not isinstance(
            values, bool
        ):
            return np.array([float(values)], dtype=np.float64)
        return np.array([_one(values)], dtype=np.float64)
    flat = list(values)
    if not flat:
        return np.zeros(0, dtype=np.float64)
    if all(
        isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)
        for v in flat
    ):
        return np.asarray(flat, dtype=np.float64)
    return np.array([_one(v) for v in flat], dtype=np.float64)

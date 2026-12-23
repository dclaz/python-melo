"""Parsing match data from the many shapes users pass in.

The API accepts DataFrames, mappings, arrays with columns
``(time, player_1, player_2, outcome)``, and parallel arrays (the bscores
convention), so this module centralises the conversion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._time import as_days

__all__ = ["MatchTable", "parse_match_data", "parse_parallel"]


_TIME_KEYS = (
    "time_index",
    "time",
    "match_index",
    "date",
    "datetime",
    "timestamp",
    "date_time",
)
_P1_KEYS = ("player_1", "player1", "agent_1", "agent1", "home_team", "home", "team_1", "throw_1")
_P2_KEYS = ("player_2", "player2", "agent_2", "agent2", "away_team", "away", "team_2", "throw_2")
_OUTCOME_KEYS = ("outcome", "result", "score")


@dataclass(frozen=True)
class MatchTable:
    """Match data normalised to four parallel arrays."""

    times: np.ndarray
    player_1: np.ndarray
    player_2: np.ndarray
    outcome: np.ndarray

    def __len__(self) -> int:
        return int(self.outcome.size)

    def as_parallel(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self.times, self.player_1, self.player_2, self.outcome


def _lower_keys(keys: Any) -> list[str]:
    return [str(key).strip().lower() for key in keys]


def _lookup(mapping: dict[str, Any], candidates: tuple[str, ...], default: Any = None) -> Any:
    for name in candidates:
        if name in mapping:
            return mapping[name]
    return default


def _validate_arrays(player_1: np.ndarray, player_2: np.ndarray, outcome: np.ndarray) -> None:
    if not (player_1.size == player_2.size == outcome.size):
        raise ValueError(
            "player_1, player_2 and outcome must have the same length, got "
            f"{player_1.size}, {player_2.size} and {outcome.size}"
        )
    if player_1.size == 0:
        raise ValueError("match data is empty")
    if np.any(outcome < 0.0) or np.any(outcome > 1.0):
        raise ValueError("outcomes must lie in the interval [0, 1]")
    if np.any(~np.isfinite(outcome)):
        raise ValueError("outcomes must be finite")


def _object_array(values: Any) -> np.ndarray:
    arr = np.asarray(values, dtype=object).ravel()
    return arr


def parse_parallel(
    player_1: Any,
    player_2: Any,
    outcome: Any,
    times: Any = None,
) -> MatchTable:
    """Validate and normalise parallel match arrays."""
    p1 = _object_array(player_1)
    p2 = _object_array(player_2)
    y = np.asarray(outcome, dtype=np.float64).ravel()
    _validate_arrays(p1, p2, y)
    if times is None:
        t = np.arange(1, y.size + 1, dtype=np.float64)
    else:
        t = as_days(times)
        if t.size == 1 and y.size > 1:
            t = np.full(y.size, float(t[0]))
        if t.size != y.size:
            raise ValueError(f"times length mismatch: {t.size} vs {y.size}")
    return MatchTable(times=t, player_1=p1, player_2=p2, outcome=y)


def parse_match_data(data: Any) -> MatchTable:
    """Convert a DataFrame, record array, dict or MatchData to :class:`MatchTable`.

    Column detection understands game-specific names
    (``time_index, throw_1, throw_2, outcome``), AFL names
    (``match_index, home_team, away_team, outcome``), generic names
    (``time, player_1, player_2, outcome``) and, as a fallback, the first four
    columns in that order.
    """
    # Already parsed
    if isinstance(data, MatchTable):
        return data

    # bscores-style MatchData or any dataclass/namespace with the right fields
    if hasattr(data, "home_team") and hasattr(data, "away_team") and hasattr(data, "outcome"):
        times = getattr(data, "time_index", None)
        if times is None:
            times = getattr(data, "time", None)
        if times is None:
            times = getattr(data, "date", None)
        return parse_parallel(data.home_team, data.away_team, data.outcome, times)

    # DataFrame
    if hasattr(data, "columns") and hasattr(data, "to_numpy"):
        columns = list(data.columns)
        keys = _lower_keys(columns)
        mapping = {key: data.iloc[:, i].to_numpy() for i, key in enumerate(keys)}
        if len(columns) >= 4:
            t = _lookup(mapping, _TIME_KEYS)
            p1 = _lookup(mapping, _P1_KEYS)
            p2 = _lookup(mapping, _P2_KEYS)
            y = _lookup(mapping, _OUTCOME_KEYS)
            if t is not None and p1 is not None and p2 is not None and y is not None:
                return parse_parallel(p1, p2, y, t)
            raw = data.to_numpy()
            if raw.ndim == 2 and raw.shape[1] >= 4:
                return parse_parallel(raw[:, 1], raw[:, 2], raw[:, 3].astype(float), raw[:, 0])
        raise ValueError(
            f"could not find time, player_1, player_2 and outcome columns in {columns!r}"
        )

    # Mapping / dict
    if isinstance(data, dict):
        lowered = {str(k).strip().lower(): v for k, v in data.items()}
        t = _lookup(lowered, _TIME_KEYS)
        p1 = _lookup(lowered, _P1_KEYS)
        p2 = _lookup(lowered, _P2_KEYS)
        y = _lookup(lowered, _OUTCOME_KEYS)
        if p1 is None or p2 is None or y is None:
            raise ValueError(
                "mapping must contain player_1/player_2/outcome (or home_team/away_team)"
            )
        return parse_parallel(p1, p2, y, t)

    # Sequence of records (list of dicts)
    if isinstance(data, (list, tuple)) and data and isinstance(data[0], dict):
        record_maps = [{str(k).strip().lower(): v for k, v in row.items()} for row in data]
        t = [_lookup(row, _TIME_KEYS) for row in record_maps]
        p1 = [_lookup(row, _P1_KEYS) for row in record_maps]
        p2 = [_lookup(row, _P2_KEYS) for row in record_maps]
        y = [_lookup(row, _OUTCOME_KEYS) for row in record_maps]
        if any(v is None for v in (p1 + p2 + y)):
            raise ValueError("each record must have player_1, player_2 and outcome")
        times = None if any(v is None for v in t) else t
        return parse_parallel(p1, p2, y, times)

    # 2-D array / list of rows: time, player_1, player_2, outcome
    arr = np.asarray(data, dtype=object)
    if arr.ndim == 2 and arr.shape[1] >= 4:
        y = np.asarray(arr[:, 3], dtype=np.float64)
        return parse_parallel(arr[:, 1], arr[:, 2], y, arr[:, 0])
    if arr.ndim == 2 and arr.shape[1] == 3:
        # player_1, player_2, outcome with no times
        y = np.asarray(arr[:, 2], dtype=np.float64)
        return parse_parallel(arr[:, 0], arr[:, 1], y)
    raise TypeError(
        "match data must be a DataFrame, a mapping, a MatchData object, or an "
        "array with columns (time, player_1, player_2, outcome)"
    )

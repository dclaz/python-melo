"""Bundled datasets.

The package ships four small non-transitive games and a modern AFL archive so
examples, tests and tutorials all run offline:

* ``rps`` -- 120 rock-paper-scissors matches, 3 throws;
* ``rpssl`` -- 250 rock-paper-scissors-Spock-lizard matches, 5 throws;
* ``rpsfw`` -- 375 rock-paper-scissors-fire-water matches, 5 throws;
* ``unordered_rps`` -- the RPS data in a random order;
* ``afl`` -- 3,533 AFL matches from 2009 through 2026, with venues, scores,
  margins, seasons and rounds.

Each loader returns a :class:`pandas.DataFrame` by default.  Pass
``as_frame=False`` for a lightweight numpy-backed object.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from typing import Any

import numpy as np

from ._data import MatchTable

__all__ = [
    "AFLMatchData",
    "MatchData",
    "load_afl",
    "load_rps",
    "load_rpssl",
    "load_rpsfw",
    "load_unordered_rps",
    "data_path",
]

_FILES = {
    "afl": "afl_matches.csv",
    "rps": "rps.csv",
    "rpssl": "rpssl.csv",
    "rpsfw": "rpsfw.csv",
    "unordered_rps": "unordered_rps.csv",
}


def data_path(name: str) -> Any:
    """Return an ``importlib.resources`` traversable for a bundled CSV."""
    key = name.lower()
    if key not in _FILES:
        raise KeyError(f"unknown bundled dataset {name!r}; choose from {sorted(_FILES)}")
    return resources.files("melo.data").joinpath(_FILES[key])


def _read_csv_rows(name: str) -> list[dict[str, str]]:
    import csv

    with (
        resources.as_file(data_path(name)) as path,
        path.open("rt", newline="", encoding="utf-8") as handle,
    ):
        return list(csv.DictReader(handle))


def _frame(name: str) -> Any:
    import pandas as pd

    with resources.as_file(data_path(name)) as path:
        frame = pd.read_csv(path)
    if "date" in frame.columns:
        frame["date"] = pd.to_datetime(frame["date"])
    if "date_time" in frame.columns:
        frame["date_time"] = pd.to_datetime(frame["date_time"])
    return frame


def _rps_table(name: str) -> MatchTable:
    rows = _read_csv_rows(name)
    return MatchTable(
        times=np.array([float(r["time_index"]) for r in rows], dtype=np.float64),
        player_1=np.array([r["throw_1"] for r in rows], dtype=object),
        player_2=np.array([r["throw_2"] for r in rows], dtype=object),
        outcome=np.array([float(r["outcome"]) for r in rows], dtype=np.float64),
    )


def load_rps(*, as_frame: bool = True) -> Any:
    """Load the rock-paper-scissors data (120 matches).

    The columns are ``time_index, throw_1, throw_2, outcome``; ``outcome`` is
    from ``throw_1``'s point of view (1 win, 0 loss, 0.5 draw).

    Examples
    --------
    >>> from melo.datasets import load_rps
    >>> df = load_rps()
    >>> list(df.columns)
    ['time_index', 'throw_1', 'throw_2', 'outcome']
    >>> len(df)
    120
    >>> load_rps(as_frame=False).outcome.shape
    (120,)
    """
    return _frame("rps") if as_frame else _rps_table("rps")


def load_unordered_rps(*, as_frame: bool = True) -> Any:
    """Load the rock-paper-scissors data shuffled into a random order."""
    return _frame("unordered_rps") if as_frame else _rps_table("unordered_rps")


def load_rpssl(*, as_frame: bool = True) -> Any:
    """Load the rock-paper-scissors-Spock-lizard data (250 matches)."""
    return _frame("rpssl") if as_frame else _rps_table("rpssl")


def load_rpsfw(*, as_frame: bool = True) -> Any:
    """Load the rock-paper-scissors-fire-water data (375 matches).

    Fire beats everything except water; water loses to everything except fire.
    Both cycles together require ``k >= 2`` for mELO to represent them.
    """
    return _frame("rpsfw") if as_frame else _rps_table("rpsfw")


@dataclass(frozen=True)
class AFLMatchData:
    """The bundled AFL archive as numpy arrays.

    Attributes
    ----------
    date
        Match date, ``datetime64[D]``.
    date_time
        Local kick-off, ``datetime64[s]`` (``NaT`` where unavailable).
    season
        Calendar year the season ran in.
    round
        Round number within the season, continuing through the finals.
    home_team, away_team, venue
        Object arrays of strings.
    home_score, away_score, margin
        Integer scores; ``margin`` is home minus away.
    outcome
        Home-side result on the ``{0, 0.5, 1}`` scale.
    final
        Whether the match was a play-off.
    """

    date: np.ndarray
    date_time: np.ndarray
    season: np.ndarray
    round: np.ndarray
    home_team: np.ndarray
    away_team: np.ndarray
    venue: np.ndarray
    home_score: np.ndarray
    away_score: np.ndarray
    margin: np.ndarray
    outcome: np.ndarray
    final: np.ndarray

    def __len__(self) -> int:
        return int(self.outcome.size)

    @property
    def teams(self) -> list[str]:
        """Sorted list of every team in the archive."""
        return sorted(set(self.home_team.tolist()) | set(self.away_team.tolist()))

    @property
    def time_index(self) -> np.ndarray:
        """Chronological 1-based match index, suitable as a model time."""
        return np.arange(1, self.outcome.size + 1, dtype=np.int64)

    @property
    def player_1(self) -> np.ndarray:
        return self.home_team

    @property
    def player_2(self) -> np.ndarray:
        return self.away_team

    @property
    def round_label(self) -> np.ndarray:
        """``"2023 R5"`` / ``"2023 F2"`` labels, one per match."""
        kind = np.where(self.final, "F", "R")
        return np.array(
            [f"{season} {k}{round_}" for season, k, round_ in zip(self.season, kind, self.round)],
            dtype=object,
        )

    def __repr__(self) -> str:
        return (
            f"AFLMatchData({len(self)} matches, {len(self.teams)} teams, "
            f"{self.date.min()} to {self.date.max()})"
        )


#: Alias matching the short name used throughout the docs.
MatchData = AFLMatchData


def load_afl(*, as_frame: bool = True) -> Any:
    """Load AFL match results from 2009-06-19 to 2026-08-02.

    3,533 matches between 18 teams, sorted chronologically.  Columns:
    ``date, date_time, season, round, home_team, away_team, venue, home_score,
    away_score, margin, outcome, final``.  ``outcome`` is from the home team's
    point of view: 1 home win, 0 away win, 0.5 draw.

    Parameters
    ----------
    as_frame
        Return a ``pandas.DataFrame``.  ``False`` returns an
        :class:`AFLMatchData` of numpy arrays.

    Examples
    --------
    >>> from melo.datasets import load_afl
    >>> matches = load_afl(as_frame=False)
    >>> len(matches)
    3533
    >>> matches.teams[0]
    'Adelaide'
    >>> matches.season[0]
    np.int64(2009)
    """
    if as_frame:
        return _frame("afl")
    rows = _read_csv_rows("afl")
    return AFLMatchData(
        date=np.array([r["date"] for r in rows], dtype="datetime64[D]"),
        date_time=np.array([r["date_time"] for r in rows], dtype="datetime64[s]"),
        season=np.array([int(r["season"]) for r in rows], dtype=np.int64),
        round=np.array([int(r["round"]) for r in rows], dtype=np.int64),
        home_team=np.array([r["home_team"] for r in rows], dtype=object),
        away_team=np.array([r["away_team"] for r in rows], dtype=object),
        venue=np.array([r["venue"] for r in rows], dtype=object),
        home_score=np.array([int(r["home_score"]) for r in rows], dtype=np.int64),
        away_score=np.array([int(r["away_score"]) for r in rows], dtype=np.int64),
        margin=np.array([int(r["margin"]) for r in rows], dtype=np.int64),
        outcome=np.array([float(r["outcome"]) for r in rows], dtype=np.float64),
        final=np.array([r["final"] == "True" for r in rows], dtype=bool),
    )

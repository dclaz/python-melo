"""Core Elo and multidimensional Elo (mELO) rating models.

Two related APIs live here:

* :class:`EloModel` and :class:`MELOModel` are stateful, openskill.py/bscores-
  shaped models: ``rate``, ``rate_result``, ``add_matches``, ``rating``,
  ``leaderboard``, ``predict_win`` and ``predict_rank``.
* :func:`melo.api.fit_elo` and :func:`melo.api.fit_melo` fit a whole table in
  one call, returning a fitted model with ``predictions``, ``outcomes``,
  ``rating_history``, ``c_matrix`` and prediction tables.

Both share the same engine.  Matches are processed in chronological order,
online, exactly as in the paper's gradient-descent update (Sect. 2.1 and
Appendix E): a prediction is made from the current state, then both players'
ratings and mELO vectors are updated before the next match.  Equal timestamps
are processed in input order and share a rating-history snapshot.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ._data import MatchTable, parse_match_data, parse_parallel
from ._time import as_day
from .metrics import log_loss
from .omega import advantage_matrix as _advantage_matrix
from .omega import omega_matrix
from .typing import Names, Numbers

__all__ = [
    "ALPHA_ELO",
    "Rating",
    "EloModel",
    "MELOModel",
    "sigmoid",
    "prediction_matrix",
    "load_model",
]

#: The Elo logistic scale: ``log(10) / 400`` rating points per log-odds unit.
ALPHA_ELO = float(np.log(10.0) / 400.0)

TeamLike = Any


def sigmoid(x: Any) -> Any:
    """Logistic sigmoid ``1 / (1 + exp(-x))``, numerically stable for large |x|.

    Examples
    --------
    >>> sigmoid(0.0)
    0.5
    >>> round(float(sigmoid(-1000.0)), 12)
    0.0
    >>> round(float(sigmoid(1000.0)), 12)
    1.0
    """
    arr = np.asarray(x, dtype=np.float64)
    out = np.empty_like(arr)
    positive = arr >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-arr[positive]))
    exp_x = np.exp(arr[~positive])
    out[~positive] = exp_x / (1.0 + exp_x)
    if arr.ndim == 0:
        return float(out)
    return out


@dataclass(frozen=True)
class Rating:
    """A player's rating and record at a point in time.

    Attributes
    ----------
    name
        Player identifier.
    rating
        Elo-style rating (mELO's ``r_i``).  Zero-centred by default, matching
        the paper's zero-sum rating vector.
    games, wins, draws, losses
        Cumulative counts.
    lag
        Number of time periods since the player last competed (0 if they
        played in the latest period, or have never played).
    rank
        1-based leaderboard position when the rating came from a ranked query.
    c
        The player's ``2k``-vector for mELO models, otherwise ``None``.
    """

    name: str
    rating: float
    matches: int = 0
    wins: float = 0.0
    draws: float = 0.0
    losses: float = 0.0
    lag: int = 0
    rank: int | None = None
    c_vector: np.ndarray | None = None

    @property
    def score(self) -> float:
        """Alias for :attr:`rating` (bscores/openskill naming)."""
        return self.rating

    @property
    def mu(self) -> float:
        """Alias for :attr:`rating` (openskill naming)."""
        return self.rating

    def ordinal(self, *, scale: float = 1.0, target: float = 0.0) -> float:
        """Return a rescaled rating.  Identity by default: Elo is already scaled."""
        return self.rating * scale + target

    def __repr__(self) -> str:
        rank = "" if self.rank is None else f", rank={self.rank}"
        return f"Rating(name={self.name!r}, rating={self.rating:.6g}, matches={self.matches}{rank})"


def _jsonable(value: Any) -> Any:
    """Recursively convert numpy scalars/arrays into plain JSON values."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _team_names(team: TeamLike) -> list[str]:
    """Normalise a team argument to a list of player names."""
    if isinstance(team, Rating):
        return [team.name]
    if isinstance(team, str):
        return [team]
    if isinstance(team, Iterable):
        names: list[str] = []
        for member in team:
            if isinstance(member, Rating):
                names.append(member.name)
            elif isinstance(member, str):
                names.append(member)
            else:
                raise TypeError(f"team members must be names or Ratings, got {member!r}")
        if not names:
            raise ValueError("teams must not be empty")
        return names
    raise TypeError(f"cannot interpret {team!r} as a team")


def _as_float_array(values: Any, name: str, length: int) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 1:
        return np.full(length, float(arr[0]), dtype=np.float64)
    if arr.shape != (length,):
        raise ValueError(f"{name} must be a scalar or have one entry per match ({length})")
    return arr


def _init_records(initial_ratings: Any) -> list[dict[str, Any]]:
    """Normalise ``initial_ratings`` to a list of per-player state records."""
    if initial_ratings is None:
        return []
    # A previous model / fit result
    if hasattr(initial_ratings, "players") and hasattr(initial_ratings, "rating"):
        records = []
        for rating in initial_ratings.ratings():
            records.append(
                {
                    "name": rating.name,
                    "rating": rating.rating,
                    "matches": rating.matches,
                    "wins": rating.wins,
                    "draws": rating.draws,
                    "losses": rating.losses,
                    "lag": rating.lag,
                    "c_vector": rating.c_vector,
                }
            )
        return records
    if isinstance(initial_ratings, dict):
        records = []
        for name, value in initial_ratings.items():
            if isinstance(value, Rating):
                records.append(
                    {
                        "name": value.name,
                        "rating": value.rating,
                        "matches": value.matches,
                        "wins": value.wins,
                        "draws": value.draws,
                        "losses": value.losses,
                        "lag": value.lag,
                        "c_vector": value.c_vector,
                    }
                )
            elif isinstance(value, dict):
                rec = dict(value)
                rec.setdefault("name", name)
                records.append(rec)
            else:
                records.append({"name": name, "rating": float(value)})
        return records
    if (
        isinstance(initial_ratings, (list, tuple))
        and initial_ratings
        and isinstance(initial_ratings[0], dict)
    ):
        return [dict(record) for record in initial_ratings]
    if (
        isinstance(initial_ratings, (list, tuple))
        and initial_ratings
        and isinstance(initial_ratings[0], Rating)
    ):
        return [
            {
                "name": r.name,
                "rating": r.rating,
                "matches": r.matches,
                "wins": r.wins,
                "draws": r.draws,
                "losses": r.losses,
                "lag": r.lag,
                "c_vector": r.c_vector,
            }
            for r in initial_ratings
        ]
    # DataFrame with familiar column names
    if hasattr(initial_ratings, "columns") and hasattr(initial_ratings, "iloc"):
        keys = {str(col).strip().lower(): i for i, col in enumerate(initial_ratings.columns)}

        def col(names: tuple[str, ...], default: Any = 0.0) -> np.ndarray:
            for candidate in names:
                if candidate in keys:
                    return initial_ratings.iloc[:, keys[candidate]].to_numpy()
            return np.full(len(initial_ratings), default)

        names = col(("player", "name", "player_id"), None)
        ratings = col(("rating", "elo", "mu"))
        matches = col(("matches", "games"), 0)
        wins = col(("win", "wins"), 0.0)
        draws = col(("draw", "draws"), 0.0)
        losses = col(("loss", "losses"), 0.0)
        lags = col(("lag",), 0)
        return [
            {
                "name": str(names[i]),
                "rating": float(ratings[i] if ratings[i] is not None else 0.0),
                "matches": int(matches[i]),
                "wins": float(wins[i]),
                "draws": float(draws[i]),
                "losses": float(losses[i]),
                "lag": int(lags[i]),
            }
            for i in range(len(initial_ratings))
        ]
    raise TypeError(
        "initial_ratings must be a previous model, a list of Rating objects, a mapping "
        "of names to ratings, or a DataFrame with Player/Rating columns"
    )


class BaseRatingModel:
    """Shared state, bookkeeping and prediction helpers for Elo and mELO."""

    model_type = "BASE"

    # Attributes populated by MELOModel (annotated here for shared helpers).
    _c: np.ndarray
    _c0: np.ndarray
    _dim: int
    _omega: np.ndarray
    _c_history_array: np.ndarray | None
    eta_1: float
    eta_2: float

    def __init__(
        self,
        *,
        initial_rating: float = 0.0,
        player1_advantage: float = 0.0,
        save_history: bool = False,
        track_predictions: bool = True,
    ) -> None:
        self.initial_rating = float(initial_rating)
        self.player1_advantage = float(player1_advantage)
        self.save_history = bool(save_history)
        self.track_predictions = bool(track_predictions)
        self.sort = True

        self.players: list[str] = []
        self._index: dict[str, int] = {}
        self._rating = np.zeros(0, dtype=np.float64)
        self._games = np.zeros(0, dtype=np.int64)
        self._wins = np.zeros(0, dtype=np.float64)
        self._draws = np.zeros(0, dtype=np.float64)
        self._losses = np.zeros(0, dtype=np.float64)
        self._last_period = np.zeros(0, dtype=np.int64)

        self._clock = 0.0
        self._period_count = 0

        self._preds_list: list[float] = []
        self._outcomes_list: list[float] = []
        self._preds_cache: np.ndarray | None = None
        self._outcomes_cache: np.ndarray | None = None

        # Fit-built history arrays (players x periods x channels)
        self._history_array: np.ndarray | None = None
        self._periods_internal: np.ndarray | None = None
        # Streaming history snapshots, built lazily
        self._snapshots: (
            list[tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]] | None
        ) = None
        self._history_cache: tuple[np.ndarray, np.ndarray | None] | None = None

    # ------------------------------------------------------------------
    # basic container protocol
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.players)

    def __contains__(self, name: object) -> bool:
        return name in self._index

    def __repr__(self) -> str:
        total = int(self._games.sum() // 2)
        if isinstance(self, MELOModel):
            return (
                f"{type(self).__name__}(k={self.k}, players={len(self.players)}, "
                f"matches={total}, eta_1={self.eta_1:g}, eta_2={self.eta_2:g})"
            )
        if isinstance(self, EloModel):
            return (
                f"{type(self).__name__}(players={len(self.players)}, "
                f"matches={total}, eta={self.eta:g})"
            )
        return f"{type(self).__name__}(players={len(self.players)}, matches={total})"

    # ------------------------------------------------------------------
    # state allocation / initialisation
    # ------------------------------------------------------------------
    def _on_players_added(self, start: int, stop: int) -> None:
        """Hook called after new player slots have been allocated."""

    def _allocate(self, total: int) -> None:
        old = self._rating.size
        new_rating = np.full(total, self.initial_rating, dtype=np.float64)
        new_games = np.zeros(total, dtype=np.int64)
        new_wins = np.zeros(total, dtype=np.float64)
        new_draws = np.zeros(total, dtype=np.float64)
        new_losses = np.zeros(total, dtype=np.float64)
        new_last = np.zeros(total, dtype=np.int64)
        if old:
            new_rating[:old] = self._rating
            new_games[:old] = self._games
            new_wins[:old] = self._wins
            new_draws[:old] = self._draws
            new_losses[:old] = self._losses
            new_last[:old] = self._last_period
        self._rating, self._games = new_rating, new_games
        self._wins, self._draws, self._losses = new_wins, new_draws, new_losses
        self._last_period = new_last

    def _ensure_player(self, name: str) -> int:
        existing = self._index.get(name)
        if existing is not None:
            return existing
        old = len(self.players)
        self._index[name] = old
        self.players.append(name)
        self._allocate(old + 1)
        self._on_players_added(old, old + 1)
        return old

    def _ensure_players(self, names: Iterable[str]) -> None:
        new: list[str] = []
        for name in names:
            if name not in self._index:
                new.append(name)
        if not new:
            return
        old = len(self.players)
        for name in new:
            self._index[name] = len(self.players)
            self.players.append(name)
        self._allocate(old + len(new))
        self._on_players_added(old, old + len(new))

    def _seed_from(self, initial_ratings: Any) -> None:
        if initial_ratings is None:
            return
        records = _init_records(initial_ratings)
        if not records:
            return
        self._ensure_players(rec["name"] for rec in records)
        for rec in records:
            idx = self._index[rec["name"]]
            self._rating[idx] = float(rec.get("rating", self.initial_rating))
            self._games[idx] = int(rec.get("matches", 0))
            self._wins[idx] = float(rec.get("wins", 0.0))
            self._draws[idx] = float(rec.get("draws", 0.0))
            self._losses[idx] = float(rec.get("losses", 0.0))
            lag = int(rec.get("lag", 0))
            self._last_period[idx] = -lag if self._games[idx] > 0 else 0
            c_vector = rec.get("c_vector")
            if c_vector is not None and hasattr(self, "_c"):
                self._set_c_row(idx, np.asarray(c_vector, dtype=np.float64))
        # Imported players have not spent periods in this model's clock yet;
        # negative last_period above makes their old lag grow by n_times.
        self._invalidate_history()

    def _set_c_row(self, idx: int, row: np.ndarray) -> None:
        """Hook for MELOModel to accept an initial C row."""

    @property
    def c_matrix(self) -> np.ndarray | None:
        """The C matrix for mELO, or ``None`` for plain Elo."""
        return None

    def _invalidate_prediction_cache(self) -> None:
        self._preds_cache = None
        self._outcomes_cache = None

    def _invalidate_history(self) -> None:
        self._history_cache = None

    # ------------------------------------------------------------------
    # ratings / leaderboard
    # ------------------------------------------------------------------
    def _lag_values(self) -> np.ndarray:
        active = self._games > 0
        out = np.zeros(len(self.players), dtype=np.int64)
        out[active] = self._period_count - self._last_period[active]
        return out

    def _make_rating(self, idx: int, rank: int | None = None) -> Rating:
        c_vector = None
        if getattr(self, "_c", None) is not None:
            c_vector = self._c[idx].copy()
        lag = int(self._lag_values()[idx])
        return Rating(
            name=self.players[idx],
            rating=float(self._rating[idx]),
            matches=int(self._games[idx]),
            wins=float(self._wins[idx]),
            draws=float(self._draws[idx]),
            losses=float(self._losses[idx]),
            lag=lag,
            rank=rank,
            c_vector=c_vector,
        )

    def rating(self, name: str, *, default: bool = True) -> Rating:
        """Current rating for one player.

        Unknown players return an initial rating with zero games when
        ``default`` is true, or raise ``KeyError`` otherwise.
        """
        idx = self._index.get(name)
        if idx is None:
            if not default:
                raise KeyError(f"unknown player {name!r}")
            c_vector = None
            if getattr(self, "_c", None) is not None:
                c_vector = np.zeros(self._dim, dtype=np.float64)
            return Rating(name=name, rating=self.initial_rating, c_vector=c_vector)
        return self._make_rating(idx)

    def _rank_map(self) -> dict[int, int]:
        order = sorted(
            range(len(self.players)),
            key=lambda i: (-float(self._rating[i]), self.players[i]),
        )
        return {idx: position + 1 for position, idx in enumerate(order)}

    def ratings(self, names: Sequence[str] | None = None, *, ranked: bool = True) -> list[Rating]:
        """Ratings for ``names`` (default everyone), in model id order."""
        wanted = list(self.players) if names is None else list(names)
        ranks = self._rank_map() if ranked else {}
        out: list[Rating] = []
        for name in wanted:
            idx = self._index.get(name)
            if idx is None:
                out.append(self.rating(name))
            else:
                out.append(self._make_rating(idx, ranks.get(idx)))
        return out

    def leaderboard(self, top: int | None = None) -> list[Rating]:
        """Ratings sorted best-first, optionally truncated to ``top``."""
        table = sorted(self.ratings(), key=lambda r: (-r.rating, r.name))
        return table if top is None else table[:top]

    # ------------------------------------------------------------------
    # prediction internals
    # ------------------------------------------------------------------
    def _team_rating_and_c(self, team: TeamLike) -> tuple[float, np.ndarray | None]:
        names = _team_names(team)
        ratings = []
        vectors = []
        for name in names:
            idx = self._index.get(name)
            if idx is None:
                ratings.append(self.initial_rating)
                if getattr(self, "_c", None) is not None:
                    vectors.append(np.zeros(self._dim, dtype=np.float64))
            else:
                ratings.append(float(self._rating[idx]))
                if getattr(self, "_c", None) is not None:
                    vectors.append(self._c[idx])
        rating = float(np.mean(ratings))
        if getattr(self, "_c", None) is not None:
            return rating, np.mean(np.vstack(vectors), axis=0)
        return rating, None

    def _pair_probability(
        self, rating_a: float, rating_b: float, c_a: Any, c_b: Any, advantage: float
    ) -> float:
        raise NotImplementedError

    def _probabilities_from_arrays(
        self,
        rating_a: np.ndarray,
        rating_b: np.ndarray,
        c_a: np.ndarray | None,
        c_b: np.ndarray | None,
        advantage: np.ndarray,
    ) -> np.ndarray:
        raise NotImplementedError

    def predict_win(
        self,
        teams: Sequence[TeamLike],
        *,
        player1_advantage: float | None = None,
    ) -> list[float]:
        """Probability that each team wins.

        With two teams this is the model's pairwise prediction (first team in
        the player-1 / home slot, using the model's ``player1_advantage`` unless
        overridden).  With more than two teams, pairwise probabilities are
        averaged for each team and normalised to sum to one.
        """
        if len(teams) < 2:
            raise ValueError("predict_win() needs at least two teams")
        adv = self.player1_advantage if player1_advantage is None else float(player1_advantage)
        states = [self._team_rating_and_c(team) for team in teams]
        if len(teams) == 2:
            (ra, ca), (rb, cb) = states
            p = self._pair_probability(ra, rb, ca, cb, adv)
            return [float(p), float(1.0 - p)]

        k = len(teams)
        wins = np.zeros(k, dtype=np.float64)
        for i in range(k):
            for j in range(i + 1, k):
                ri, ci = states[i]
                rj, cj = states[j]
                pij = self._pair_probability(ri, rj, ci, cj, 0.0)
                wins[i] += pij
                wins[j] += 1.0 - pij
        wins /= max(k - 1, 1)
        total = float(wins.sum())
        if total <= 0.0:
            return [1.0 / k] * k
        return [float(v / total) for v in wins]

    def predict_rank(
        self,
        teams: Sequence[TeamLike],
        *,
        player1_advantage: float | None = None,
        tie_tol: float = 1e-9,
    ) -> list[tuple[int, float]]:
        """Predicted rank (1-based, ties share a rank) and win probability."""
        probabilities = self.predict_win(teams, player1_advantage=player1_advantage)
        order = sorted(range(len(teams)), key=lambda i: -probabilities[i])
        ranks = [0] * len(teams)
        rank = 0
        previous: float | None = None
        for position, team in enumerate(order):
            if previous is None or probabilities[team] < previous - tie_tol:
                rank = position + 1
                previous = probabilities[team]
            ranks[team] = rank
        return [(ranks[i], probabilities[i]) for i in range(len(teams))]

    # ------------------------------------------------------------------
    # history access
    # ------------------------------------------------------------------
    def _history_from_snapshots(self) -> tuple[np.ndarray, np.ndarray | None]:
        if self._history_cache is not None:
            return self._history_cache
        if not self._snapshots:
            raise AttributeError("no rating history; fit with save_history=True")
        n_players = len(self.players)
        n_times = len(self._snapshots)
        hist = np.full((n_players, n_times, 3), np.nan, dtype=np.float64)
        times = np.empty(n_times, dtype=np.float64)
        c_hist = None
        if getattr(self, "_c", None) is not None:
            c_hist = np.zeros((n_players, n_times, self._dim), dtype=np.float64)
        c0 = getattr(self, "_c0", None)
        for t_idx, (stamp, rating, games, lag, c) in enumerate(self._snapshots):
            times[t_idx] = stamp
            size = rating.size
            hist[:size, t_idx, 0] = rating
            hist[:size, t_idx, 1] = games
            hist[:size, t_idx, 2] = lag
            if size < n_players:
                hist[size:, t_idx, 0] = self.initial_rating
                hist[size:, t_idx, 1] = 0.0
                hist[size:, t_idx, 2] = 0.0
                c_arr = np.asarray(c, dtype=np.float64).reshape(size, self._dim)
                if c_hist is not None and c0 is not None:
                    hist_c = np.zeros((n_players, self._dim), dtype=np.float64)
                    hist_c[:size] = c_arr
                    hist_c[size:] = c0[size:n_players]
                    c_hist[:, t_idx, :] = hist_c
                elif c_hist is not None:
                    c_hist[:size, t_idx, :] = c_arr
            elif c_hist is not None and c is not None:
                c_hist[:, t_idx, :] = np.asarray(c, dtype=np.float64).reshape(n_players, self._dim)
        self._history_cache = (hist, c_hist)
        return hist, c_hist

    @property
    def rating_history(self) -> np.ndarray | None:
        """Rating history array ``(players, periods, [rating, matches, lag])``.

        ``None`` when the model was fitted without ``save_history``.
        """
        if self._history_array is not None:
            return self._history_array
        if self._snapshots:
            return self._history_from_snapshots()[0]
        return None

    @property
    def periods(self) -> np.ndarray | None:
        """Times corresponding to the second axis of :attr:`rating_history`."""
        if self._periods_internal is not None:
            return self._periods_internal
        if self._snapshots:
            return np.array([s[0] for s in self._snapshots], dtype=np.float64)
        return None

    @property
    def c_history(self) -> np.ndarray | None:
        """History of C vectors ``(players, periods, 2k)`` for mELO models."""
        if getattr(self, "_c_history_array", None) is not None:
            return self._c_history_array
        if self._snapshots:
            return self._history_from_snapshots()[1]
        return None

    # ------------------------------------------------------------------
    # prediction records and tables
    # ------------------------------------------------------------------
    def _append_predictions(self, predictions: Any, outcomes: Any) -> None:
        if not self.track_predictions:
            return
        p_list = (
            predictions.tolist()
            if isinstance(predictions, np.ndarray)
            else [float(v) for v in predictions]
        )
        y_list = (
            outcomes.tolist() if isinstance(outcomes, np.ndarray) else [float(v) for v in outcomes]
        )
        self._preds_list.extend(p_list)
        self._outcomes_list.extend(y_list)
        self._invalidate_prediction_cache()

    @property
    def predictions(self) -> np.ndarray:
        """Out-of-sample predictions made before each processed match."""
        if self._preds_cache is None:
            self._preds_cache = np.asarray(self._preds_list, dtype=np.float64)
        return self._preds_cache

    @property
    def outcomes(self) -> np.ndarray:
        """Observed outcomes corresponding to :attr:`predictions`."""
        if self._outcomes_cache is None:
            self._outcomes_cache = np.asarray(self._outcomes_list, dtype=np.float64)
        return self._outcomes_cache

    @property
    def log_loss(self) -> float | None:
        """Mean log-loss of all predictions recorded so far."""
        if self.predictions.size == 0:
            return None
        return log_loss(self.outcomes, self.predictions)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable snapshot of the full model state.

        Includes configuration, per-player state, causal prediction history,
        rating/C histories when available, and the RNG state for mELO.
        """
        history = self.rating_history
        periods = self.periods
        payload: dict[str, Any] = {
            "format": "melo-model",
            "format_version": 1,
            "model_type": type(self).__name__,
            "players": list(self.players),
            "initial_rating": float(self.initial_rating),
            "player1_advantage": float(self.player1_advantage),
            "save_history": bool(self.save_history),
            "track_predictions": bool(self.track_predictions),
            "sort": bool(self.sort),
            "period_count": int(self._period_count),
            "clock": float(self._clock),
            "ratings": self._rating.tolist(),
            "matches": self._games.tolist(),
            "wins": self._wins.tolist(),
            "draws": self._draws.tolist(),
            "losses": self._losses.tolist(),
            "last_period": self._last_period.tolist(),
            "predictions": self.predictions.tolist(),
            "outcomes": self.outcomes.tolist(),
            "periods": None if periods is None else periods.tolist(),
            "history": None if history is None else history.tolist(),
        }
        if isinstance(self, EloModel):
            payload["eta"] = float(self.eta)
        if isinstance(self, MELOModel):
            c_history = self.c_history
            payload.update(
                {
                    "k": int(self.k),
                    "eta_1": float(self.eta_1),
                    "eta_2": float(self.eta_2),
                    "c_decay": float(self.c_decay),
                    "max_c_norm": self.max_c_norm,
                    "c_matrix": self._c.tolist(),
                    "c_initial": self._c0.tolist(),
                    "c_history": None if c_history is None else c_history.tolist(),
                    "rng_state": _jsonable(self._rng.bit_generator.state),
                }
            )
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BaseRatingModel:
        """Rebuild a model from :meth:`to_dict` output."""
        kind = payload.get("model_type")
        target: type[BaseRatingModel]
        if kind == "EloModel":
            target = EloModel
        elif kind == "MELOModel":
            target = MELOModel
        else:
            raise ValueError(f"unknown serialized model_type {kind!r}")
        if cls not in (BaseRatingModel, target):
            raise ValueError(f"payload contains a {kind}, cannot load as {cls.__name__}")
        if target is EloModel:
            model: BaseRatingModel = EloModel(
                initial_rating=float(payload["initial_rating"]),
                eta=float(payload.get("eta", 16.0)),
                player1_advantage=float(payload["player1_advantage"]),
                save_history=bool(payload.get("save_history", False)),
                track_predictions=bool(payload.get("track_predictions", True)),
            )
        else:
            model = MELOModel(
                k=int(payload.get("k", 1)),
                initial_rating=float(payload["initial_rating"]),
                eta_1=float(payload.get("eta_1", 16.0)),
                eta_2=float(payload.get("eta_2", 1.0)),
                player1_advantage=float(payload["player1_advantage"]),
                c_decay=float(payload.get("c_decay", 0.0)),
                max_c_norm=payload.get("max_c_norm"),
                seed=None,
                save_history=bool(payload.get("save_history", False)),
                track_predictions=bool(payload.get("track_predictions", True)),
            )
        model.sort = bool(payload.get("sort", True))
        players = [str(name) for name in payload.get("players", [])]
        model.players = players
        model._index = {name: i for i, name in enumerate(players)}
        model._rating = np.asarray(payload["ratings"], dtype=np.float64)
        model._games = np.asarray(payload["matches"], dtype=np.int64)
        model._wins = np.asarray(payload["wins"], dtype=np.float64)
        model._draws = np.asarray(payload["draws"], dtype=np.float64)
        model._losses = np.asarray(payload["losses"], dtype=np.float64)
        model._last_period = np.asarray(payload["last_period"], dtype=np.int64)
        model._period_count = int(payload.get("period_count", 0))
        model._clock = float(payload.get("clock", 0.0))
        model._preds_list = [float(v) for v in payload.get("predictions", [])]
        model._outcomes_list = [float(v) for v in payload.get("outcomes", [])]
        model._preds_cache = None
        model._outcomes_cache = None
        model._history_cache = None
        model._snapshots = None
        history = payload.get("history")
        if history is not None:
            model._history_array = np.asarray(history, dtype=np.float64)
            periods = payload.get("periods")
            model._periods_internal = (
                np.asarray(periods, dtype=np.float64)
                if periods is not None
                else np.arange(1, model._history_array.shape[1] + 1, dtype=np.float64)
            )
        else:
            model._history_array = None
            model._periods_internal = None
        if target is MELOModel:
            assert isinstance(model, MELOModel)
            model._c = np.asarray(payload["c_matrix"], dtype=np.float64).reshape(
                len(players), model._dim
            )
            model._c0 = np.asarray(payload["c_initial"], dtype=np.float64).reshape(
                len(players), model._dim
            )
            c_history = payload.get("c_history")
            model._c_history_array = (
                np.asarray(c_history, dtype=np.float64) if c_history is not None else None
            )
            rng_state = payload.get("rng_state")
            if rng_state is not None:
                model._rng = np.random.default_rng(None)
                model._rng.bit_generator.state = rng_state
        return model

    def save(self, path: Any) -> Path:
        """Write the model state to a JSON file."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return destination

    def copy(self) -> BaseRatingModel:
        """Return an independent copy of the model."""
        return type(self).from_dict(self.to_dict())

    def to_frame(self, *, sort: bool | None = None) -> Any:
        """Return the current ratings as a pandas DataFrame."""
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pandas is needed for to_frame(); install pandas") from exc
        order = self.leaderboard() if (self.sort if sort is None else sort) else self.ratings()
        data: dict[str, Any] = {
            "player": [r.name for r in order],
            "rating": [r.rating for r in order],
            "matches": [r.matches for r in order],
            "wins": [r.wins for r in order],
            "draws": [r.draws for r in order],
            "losses": [r.losses for r in order],
            "lag": [r.lag for r in order],
        }
        if getattr(self, "_c", None) is not None:
            for b in range(self._dim):
                data[f"c_{b + 1}"] = [
                    float(r.c_vector[b]) if r.c_vector is not None else float("nan") for r in order
                ]
        return pd.DataFrame(data)

    # ------------------------------------------------------------------
    # shared online-processing helpers
    # ------------------------------------------------------------------
    def _prepare_table(
        self,
        table: MatchTable,
        *,
        player1_advantage: Any,
        weights: Any,
        pre_register_sorted: bool,
    ) -> tuple[Any, ...]:
        n = len(table)
        if pre_register_sorted:
            self._ensure_players(sorted({*table.player_1.tolist(), *table.player_2.tolist()}))
        else:
            self._ensure_players(table.player_1.tolist())
            self._ensure_players(table.player_2.tolist())
        order = np.argsort(table.times, kind="stable")
        inverse = np.empty(n, dtype=np.int64)
        inverse[order] = np.arange(n, dtype=np.int64)
        times = table.times[order]
        p1 = np.array([self._index[name] for name in table.player_1[order]], dtype=np.int64)
        p2 = np.array([self._index[name] for name in table.player_2[order]], dtype=np.int64)
        outcome = table.outcome[order]
        adv_in = self.player1_advantage if player1_advantage is None else player1_advantage
        adv = _as_float_array(adv_in, "player1_advantage", n)[order]
        w_in = 1.0 if weights is None else weights
        w = _as_float_array(w_in, "weights", n)[order]
        if np.any(w < 0.0):
            raise ValueError("weights must be non-negative")
        unique_times, first_indices = np.unique(times, return_index=True)
        # period id for each sorted match
        period_id = np.searchsorted(unique_times, times).astype(np.int64)
        period_ends = np.flatnonzero(np.r_[period_id[1:] != period_id[:-1], True])
        return (
            order,
            inverse,
            times,
            p1,
            p2,
            outcome,
            adv,
            w,
            (unique_times, period_id, period_ends),
        )

    def _finish_history_arrays(
        self,
        unique_times: np.ndarray,
        hist: np.ndarray,
        c_hist: np.ndarray | None,
    ) -> None:
        self._history_array = hist
        self._periods_internal = unique_times
        if c_hist is not None:
            self._c_history_array = c_hist
        self._snapshots = None
        self._invalidate_history()

    def _append_snapshot(
        self,
        stamp: float,
        rating: list[float],
        games: list[int],
        lag: list[int],
        c_flat: list[float] | None,
    ) -> None:
        if self._history_array is not None:
            # Convert fit-built arrays into snapshots before appending.
            assert self._periods_internal is not None
            hist = self._history_array
            c_arr = getattr(self, "_c_history_array", None)
            self._snapshots = []
            for t_idx in range(hist.shape[1]):
                self._snapshots.append(
                    (
                        float(self._periods_internal[t_idx]),
                        hist[:, t_idx, 0].copy(),
                        hist[:, t_idx, 1].astype(np.int64).copy(),
                        hist[:, t_idx, 2].astype(np.int64).copy(),
                        None if c_arr is None else c_arr[:, t_idx, :].copy(),
                    )
                )
            self._history_array = None
            self._periods_internal = None
            self._c_history_array = None
        if self._snapshots is None:
            self._snapshots = []
        c_snapshot: Any = None
        if c_flat is not None:
            c_snapshot = list(c_flat)
        self._snapshots.append(
            (
                float(stamp),
                np.asarray(rating, dtype=np.float64).copy(),
                np.asarray(games, dtype=np.int64).copy(),
                np.asarray(lag, dtype=np.int64).copy(),
                c_snapshot,
            )
        )
        self._invalidate_history()

    def _next_time(self, at: Any) -> float:
        if at is None:
            self._clock += 1.0
            return self._clock
        stamp = as_day(at)
        self._clock = max(self._clock, stamp)
        return stamp

    # Implemented by subclasses
    def _process_table(
        self,
        table: MatchTable,
        *,
        player1_advantage: Any,
        weights: Any,
        save_history: bool,
        pre_register_sorted: bool,
        append_history: bool,
        initial_ratings: Any = None,
    ) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # public ingestion API
    # ------------------------------------------------------------------
    def fit(self, *args: Any, **kwargs: Any) -> Any:
        """Fit/append a table of match results.  See subclass docstrings."""
        raise NotImplementedError

    def rate(
        self,
        teams: Sequence[TeamLike],
        *,
        ranks: Sequence[float] | None = None,
        at: Any = None,
        weight: float = 1.0,
        player1_advantage: float | None = None,
    ) -> list[list[Rating]]:
        """Record one match between two (or more) teams and return fresh ratings.

        Mirrors openskill/bscores: one player per side unless a team is a list
        of names.  For more than two teams, teams are ordered best-first by
        ``ranks`` (lower is better; tied ranks are draws).  In the common
        two-team case this reduces to a single head-to-head update.
        """
        rosters = [_team_names(team) for team in teams]
        if len(rosters) < 2:
            raise ValueError("rate() needs at least two teams")
        if len(rosters) != 2:
            # Process a ranked multi-team match as one update per pair, using
            # the best-first ordering; this keeps the pairwise Elo semantics.
            positions = (
                np.arange(len(rosters), dtype=np.float64)
                if ranks is None
                else np.asarray(ranks, dtype=np.float64).ravel()
            )
            if positions.shape != (len(rosters),):
                raise ValueError(f"ranks must have one entry per team ({len(rosters)})")
            for a in range(len(rosters)):
                for b in range(a + 1, len(rosters)):
                    if positions[a] == positions[b]:
                        outcome = 0.5
                    elif positions[a] < positions[b]:
                        outcome = 1.0
                    else:
                        outcome = 0.0
                    self._rate_pair(
                        rosters[a],
                        rosters[b],
                        outcome,
                        at=at,
                        weight=weight,
                        player1_advantage=player1_advantage,
                    )
            return [[self.rating(name) for name in roster] for roster in rosters]
        if ranks is None:
            outcome = 1.0
        else:
            pos = np.asarray(ranks, dtype=np.float64).ravel()
            if pos.shape != (2,):
                raise ValueError("ranks must have 2 entries for a head-to-head match")
            outcome = 1.0 if pos[0] < pos[1] else (0.0 if pos[1] < pos[0] else 0.5)
        self._rate_pair(
            rosters[0],
            rosters[1],
            outcome,
            at=at,
            weight=weight,
            player1_advantage=player1_advantage,
        )
        return [[self.rating(name) for name in roster] for roster in rosters]

    def _rate_pair(
        self,
        team_a: Any,
        team_b: Any,
        outcome: float,
        *,
        at: Any,
        weight: float,
        player1_advantage: float | None,
    ) -> None:
        names_a = _team_names(team_a)
        names_b = _team_names(team_b)
        if len(names_a) > 1 or len(names_b) > 1:
            self._rate_team_pair(
                names_a, names_b, outcome, at=at, weight=weight, player1_advantage=player1_advantage
            )
            return
        a = names_a[0]
        b = names_b[0]
        time = self._next_time(at)
        table = parse_parallel([a], [b], [outcome], [time])
        self._process_table(
            table,
            player1_advantage=player1_advantage,
            weights=weight,
            save_history=self.save_history,
            pre_register_sorted=False,
            append_history=True,
            initial_ratings=None,
        )

    def _rate_team_pair(
        self,
        names_a: list[str],
        names_b: list[str],
        outcome: float,
        *,
        at: Any,
        weight: float,
        player1_advantage: float | None,
    ) -> None:
        """Update one match between two multi-member teams (equal-weight average)."""
        self._ensure_players(names_a)
        self._ensure_players(names_b)
        idx_a = [self._index[name] for name in names_a]
        idx_b = [self._index[name] for name in names_b]
        time = self._next_time(at)
        rating_a = float(np.mean([self._rating[i] for i in idx_a]))
        rating_b = float(np.mean([self._rating[i] for i in idx_b]))
        has_c = getattr(self, "_c", None) is not None
        c_a: np.ndarray | None
        c_b: np.ndarray | None
        if has_c:
            c_a = np.mean(self._c[idx_a], axis=0)
            c_b = np.mean(self._c[idx_b], axis=0)
        else:
            c_a = c_b = None
        if player1_advantage is None:
            advantage = self.player1_advantage
        else:
            advantage = float(np.asarray(player1_advantage).ravel()[0])
        probability = self._pair_probability(rating_a, rating_b, c_a, c_b, advantage)
        delta = float(outcome) - probability
        wd = float(weight) * delta
        self._period_count += 1
        period = self._period_count
        eta = float(self.eta_1) if isinstance(self, MELOModel) else float(self.eta)  # type: ignore[attr-defined]
        for i in idx_a:
            self._rating[i] += eta * wd
            self._last_period[i] = period
        for j in idx_b:
            self._rating[j] -= eta * wd
            self._last_period[j] = period
        if has_c:
            eta_2 = getattr(self, "eta_2", 0.0)
            omega = self._omega
            shift_a = eta_2 * wd * (omega @ c_b)
            shift_b = -eta_2 * wd * (omega @ c_a)
            for i in idx_a:
                self._c[i] += shift_a
            for j in idx_b:
                self._c[j] += shift_b
            c_decay = float(getattr(self, "c_decay", 0.0))
            max_c_norm = getattr(self, "max_c_norm", None)
            if c_decay:
                for i in idx_a + idx_b:
                    self._c[i] *= 1.0 - c_decay
            if max_c_norm is not None:
                for i in idx_a + idx_b:
                    norm = float(np.linalg.norm(self._c[i]))
                    if norm > max_c_norm:
                        self._c[i] *= max_c_norm / norm
        for i in idx_a + idx_b:
            self._games[i] += 1
        if outcome == 1.0:
            for i in idx_a:
                self._wins[i] += 1.0
            for j in idx_b:
                self._losses[j] += 1.0
        elif outcome == 0.0:
            for i in idx_a:
                self._losses[i] += 1.0
            for j in idx_b:
                self._wins[j] += 1.0
        elif outcome == 0.5:
            for i in idx_a + idx_b:
                self._draws[i] += 1.0
        self._append_predictions(np.array([probability]), np.array([outcome]))
        self._clock = max(self._clock, time)
        if self.save_history:
            lag = self._lag_values().tolist()
            c_flat = self._c.reshape(-1).tolist() if has_c else None
            self._append_snapshot(
                time,
                self._rating.tolist(),
                self._games.tolist(),
                lag,
                c_flat,
            )

    def rate_result(
        self,
        winner: Any,
        loser: Any,
        *,
        at: Any = None,
        weight: float = 1.0,
        draw: bool = False,
        player1_advantage: float | None = None,
    ) -> tuple[Rating, Rating]:
        """Record one head-to-head result and return the two refreshed ratings."""
        ranks = [0.0, 0.0] if draw else [0.0, 1.0]
        updated = self.rate(
            [winner, loser], ranks=ranks, at=at, weight=weight, player1_advantage=player1_advantage
        )
        return updated[0][0], updated[1][0]

    def rate_many(
        self,
        player_1: Names,
        player_2: Names,
        outcome: Numbers,
        times: Any = None,
        *,
        weights: Numbers | float | None = None,
        player1_advantage: Numbers | float | None = None,
    ) -> Any:
        """Record many results in one call and return ``self``."""
        return self.add_matches(
            player_1, player_2, outcome, times, weights=weights, player1_advantage=player1_advantage
        )

    def add_matches(
        self,
        home: Names,
        away: Names,
        outcome: Numbers,
        times: Any = None,
        *,
        weights: Numbers | float | None = None,
        player1_advantage: Numbers | float | None = None,
        save_history: bool | None = None,
    ) -> Any:
        """Record a fixture list (online, in chronological order)."""
        if times is None:
            start = self._clock
            table = parse_parallel(home, away, outcome, None)
            table = MatchTable(
                times=start + np.arange(1, len(table) + 1, dtype=np.float64),
                player_1=table.player_1,
                player_2=table.player_2,
                outcome=table.outcome,
            )
            self._clock = float(table.times[-1]) if len(table) else self._clock
        else:
            table = parse_parallel(home, away, outcome, times)
            self._clock = (
                max(self._clock, float(np.max(table.times))) if len(table) else self._clock
            )
        self._process_table(
            table,
            player1_advantage=player1_advantage,
            weights=weights,
            save_history=self.save_history if save_history is None else bool(save_history),
            pre_register_sorted=False,
            append_history=True,
            initial_ratings=None,
        )
        return self

    def add_match_table(
        self,
        data: Any,
        *,
        weights: Numbers | float | None = None,
        player1_advantage: Numbers | float | None = None,
        save_history: bool | None = None,
    ) -> Any:
        """Record a DataFrame/array of matches (see :func:`add_matches`)."""
        table = parse_match_data(data)
        self.add_matches(
            table.player_1,
            table.player_2,
            table.outcome,
            table.times,
            weights=weights,
            player1_advantage=player1_advantage,
            save_history=save_history,
        )
        return self

    def predict_proba(
        self,
        home: Any,
        away: Any,
        *,
        min_games: int = 0,
        default_ratings: float | None = None,
        player1_advantage: Any = None,
        threshold: float | None = None,
    ) -> np.ndarray:
        """Predict player-1 win probabilities for paired match arrays.

        Parameters
        ----------
        home, away
            Parallel sequences of player names.  Names not seen by the model
            are treated as having zero matches.
        min_games
            Sides with fewer than this many matches are treated as unrated:
            they use ``default_ratings`` if supplied, otherwise the prediction
            is ``NaN``.
        default_ratings
            Rating substituted for under-trained sides.
        player1_advantage
            Scalar or per-match advantage for the first side; ``None`` uses the
            model's configured advantage.
        threshold
            If supplied, return ``0.0/1.0`` classifications instead of
            probabilities (``NaN`` is preserved).
        """
        h = np.asarray(home, dtype=object).ravel()
        a = np.asarray(away, dtype=object).ravel()
        if h.size != a.size:
            raise ValueError(f"home/away length mismatch: {h.size} vs {a.size}")
        n = h.size
        if n == 0:
            raise ValueError("at least one match pair is required")
        adv_in = self.player1_advantage if player1_advantage is None else player1_advantage
        adv = _as_float_array(adv_in, "player1_advantage", n)

        ratings_a = np.empty(n, dtype=np.float64)
        ratings_b = np.empty(n, dtype=np.float64)
        valid = np.ones(n, dtype=bool)
        has_c = getattr(self, "_c", None) is not None
        c_a: np.ndarray | None = None
        c_b: np.ndarray | None = None
        if has_c:
            c_a = np.zeros((n, self._dim), dtype=np.float64)
            c_b = np.zeros((n, self._dim), dtype=np.float64)
            assert c_a is not None and c_b is not None
        for t, (name_a, name_b) in enumerate(zip(h, a)):
            for side, name in ((0, name_a), (1, name_b)):
                idx = self._index.get(name)
                low = idx is None or self._games[idx] < min_games
                if low:
                    if default_ratings is None:
                        valid[t] = False
                        rating = np.nan
                    else:
                        rating = float(default_ratings)
                else:
                    rating = float(self._rating[idx])
                if side == 0:
                    ratings_a[t] = rating
                    if c_a is not None and idx is not None:
                        c_a[t] = self._c[idx]
                else:
                    ratings_b[t] = rating
                    if c_b is not None and idx is not None:
                        c_b[t] = self._c[idx]
        probs = self._probabilities_from_arrays(ratings_a, ratings_b, c_a, c_b, adv)
        probs = np.where(valid, probs, np.nan)
        if threshold is not None:
            probs = np.where(np.isnan(probs), probs, (probs >= threshold).astype(np.float64))
        return probs

    def prediction_matrix(
        self,
        agents: Sequence[str],
        *,
        decimals: int | None = 4,
        as_frame: bool = False,
        min_games: int = 0,
        default_ratings: float | None = None,
        player1_advantage: float | None = None,
    ) -> Any:
        """Pairwise win-probability matrix for ``agents``.

        Rows correspond to the first side, columns to the second side; entry
        ``[i, j]`` is the predicted probability that agent ``i`` beats agent
        ``j``.
        """
        names = sorted(set(agents))
        n = len(names)
        if n == 0:
            raise ValueError("agents must not be empty")
        p1 = np.repeat(names, n)
        p2 = np.tile(names, n)
        probs = self.predict_proba(
            p1,
            p2,
            min_games=min_games,
            default_ratings=default_ratings,
            player1_advantage=player1_advantage,
        )
        matrix = probs.reshape(n, n)
        if decimals is not None:
            matrix = np.round(matrix, decimals)
        if as_frame:
            import pandas as pd

            return pd.DataFrame(matrix, index=names, columns=names)
        return matrix


class EloModel(BaseRatingModel):
    """Streaming Elo rating model.

    Parameters
    ----------
    initial_rating
        Rating assigned to players before their first match (default 0, so
        ratings are zero-centred).
    eta
        Learning rate (the Elo K-factor).
    player1_advantage
        Default rating-point advantage for player 1 (first move / home ground).
        Can be overridden per call.
    save_history
        Record a per-time-period snapshot of ratings, games and lag.  Off by
        default for streaming; ``fit(..., save_history=True)`` always works.
    track_predictions
        Keep the pre-match probability and outcome of every processed result,
        so :attr:`predictions`, :attr:`outcomes` and :attr:`log_loss` are
        available.

    Examples
    --------
    >>> from melo import EloModel
    >>> model = EloModel()
    >>> model.rate(["a", "b"], at=1)
    [[Rating(name='a', rating=8, matches=1)], [Rating(name='b', rating=-8, matches=1)]]
    >>> round(model.predict_win([["a"], ["b"]])[0], 3)
    0.523
    >>> model.rate_result("b", "a", at=2)
    (Rating(name='b', rating=0.368153, matches=2), Rating(name='a', rating=-0.368153, matches=2))
    """

    model_type = "ELO"

    def __init__(
        self,
        *,
        initial_rating: float = 0.0,
        eta: float = 16.0,
        player1_advantage: float = 0.0,
        save_history: bool = False,
        track_predictions: bool = True,
    ) -> None:
        super().__init__(
            initial_rating=initial_rating,
            player1_advantage=player1_advantage,
            save_history=save_history,
            track_predictions=track_predictions,
        )
        if eta < 0:
            raise ValueError("eta must be non-negative")
        self.eta = float(eta)

    def _pair_probability(
        self, rating_a: float, rating_b: float, c_a: Any, c_b: Any, advantage: float
    ) -> float:
        return float(sigmoid(ALPHA_ELO * (rating_a + advantage - rating_b)))

    def _probabilities_from_arrays(
        self,
        rating_a: np.ndarray,
        rating_b: np.ndarray,
        c_a: np.ndarray | None,
        c_b: np.ndarray | None,
        advantage: np.ndarray,
    ) -> np.ndarray:
        return np.asarray(
            sigmoid(ALPHA_ELO * (rating_a + advantage - rating_b)),
            dtype=np.float64,
        )

    def _process_table(
        self,
        table: MatchTable,
        *,
        player1_advantage: Any,
        weights: Any,
        save_history: bool,
        pre_register_sorted: bool,
        append_history: bool,
        initial_ratings: Any = None,
    ) -> None:
        if initial_ratings is not None:
            self._seed_from(initial_ratings)
        n = len(table)
        order, inverse, times, p1, p2, outcome, adv, w, period_info = self._prepare_table(
            table,
            player1_advantage=player1_advantage,
            weights=weights,
            pre_register_sorted=pre_register_sorted,
        )
        unique_times, period_id, period_ends = period_info
        n_periods = int(unique_times.size)
        n_players = len(self.players)
        base_period = self._period_count

        # history destination
        hist = None
        if save_history and not append_history:
            hist = np.empty((n_players, n_periods, 3), dtype=np.float64)

        r = self._rating.tolist()
        games = self._games.tolist()
        wins = self._wins.tolist()
        draws = self._draws.tolist()
        losses = self._losses.tolist()
        last_period = self._last_period.tolist()

        p1_list = p1.tolist()
        p2_list = p2.tolist()
        y_list = outcome.tolist()
        adv_list = adv.tolist()
        w_list = w.tolist()

        preds_sorted = np.empty(n, dtype=np.float64)
        alpha = ALPHA_ELO
        eta = self.eta
        period_end_pos = 0
        end_index = int(period_ends[0]) if n_periods else -1
        exp = math.exp

        for t in range(n):
            i = p1_list[t]
            j = p2_list[t]
            y = y_list[t]
            z = alpha * (r[i] + adv_list[t] - r[j])
            if z >= 0.0:
                p = 1.0 / (1.0 + exp(-z))
            else:
                ez = exp(z)
                p = ez / (1.0 + ez)
            preds_sorted[t] = p
            delta = eta * w_list[t] * (y - p)
            r[i] += delta
            r[j] -= delta

            games[i] += 1
            games[j] += 1
            if y == 1.0:
                wins[i] += 1.0
                losses[j] += 1.0
            elif y == 0.0:
                losses[i] += 1.0
                wins[j] += 1.0
            elif y == 0.5:
                draws[i] += 1.0
                draws[j] += 1.0

            if t == end_index:
                p_idx = int(period_id[t])
                global_period = base_period + p_idx + 1
                # last_period for players in this period
                # collect current period players (simple scan from previous end)
                prev_end = -1 if p_idx == 0 else int(period_ends[p_idx - 1])
                for m in range(prev_end + 1, t + 1):
                    last_period[p1_list[m]] = global_period
                    last_period[p2_list[m]] = global_period
                if save_history:
                    lag_vec = [
                        (global_period - last_period[k]) if games[k] > 0 else 0
                        for k in range(n_players)
                    ]
                    if hist is not None:
                        hist[:, p_idx, 0] = r
                        hist[:, p_idx, 1] = games
                        hist[:, p_idx, 2] = lag_vec
                    else:
                        self._append_snapshot(float(unique_times[p_idx]), r, games, lag_vec, None)
                if period_end_pos + 1 < n_periods:
                    period_end_pos += 1
                    end_index = int(period_ends[period_end_pos])

        # write back state
        self._rating[:] = r
        self._games[:] = games
        self._wins[:] = wins
        self._draws[:] = draws
        self._losses[:] = losses
        self._last_period[:] = last_period
        self._period_count = base_period + n_periods
        self._clock = max(self._clock, float(unique_times[-1]) if n_periods else self._clock)

        # scatter predictions back to input order
        preds_input = np.empty(n, dtype=np.float64)
        preds_input[order] = preds_sorted
        outcomes_input = table.outcome
        self._append_predictions(preds_input, outcomes_input)

        if hist is not None:
            self._finish_history_arrays(unique_times, hist, None)

    def fit(
        self,
        home: Any = None,
        away: Any = None,
        outcome: Any = None,
        times: Any = None,
        *,
        data: Any = None,
        player1_advantage: Any = None,
        weights: Any = None,
        save_history: bool | None = None,
        sort: bool = True,
        initial_ratings: Any = None,
        initial_rating: float | None = None,
        eta: float | None = None,
    ) -> EloModel:
        """Fit the model to match results.

        Accepts parallel arrays ``fit(home, away, outcome, times)`` or a table
        passed as ``fit(data)`` / ``fit(data=...)``.  A table may be a
        DataFrame, mapping, array with columns
        ``(time, player_1, player_2, outcome)``, or :class:`MatchTable`.
        """
        if initial_rating is not None:
            self.initial_rating = float(initial_rating)
        if eta is not None:
            if eta < 0:
                raise ValueError("eta must be non-negative")
            self.eta = float(eta)
        table = _coerce_fit_input(home, away, outcome, times, data)
        self.sort = bool(sort)
        save = self.save_history if save_history is None else bool(save_history)
        self._process_table(
            table,
            player1_advantage=player1_advantage,
            weights=weights,
            save_history=save,
            pre_register_sorted=True,
            append_history=False,
            initial_ratings=initial_ratings,
        )
        return self


def _coerce_fit_input(
    home: Any,
    away: Any,
    outcome: Any,
    times: Any,
    data: Any,
) -> MatchTable:
    if data is not None:
        if home is not None or away is not None or outcome is not None or times is not None:
            raise ValueError("pass either data= or home/away/outcome/times, not both")
        return parse_match_data(data)
    if home is None:
        raise ValueError("fit() needs match data or home/away/outcome arrays")
    if away is None and outcome is None and times is None:
        return parse_match_data(home)
    if away is None or outcome is None:
        raise ValueError("home, away and outcome are all required")
    return parse_parallel(home, away, outcome, times)


class MELOModel(BaseRatingModel):
    r"""Streaming multidimensional Elo (mELO2k) rating model.

    Each player carries an Elo rating ``r_i`` and a ``2k``-dimensional vector
    ``c_i``.  Predictions add a signed-area interaction term::

        p_ij = sigmoid(alpha * (r_i + advantage - r_j + c_i Omega c_j'))

    ``k`` controls how many 2-D blocks of non-transitive (cyclic) structure can
    be represented.  ``k=1`` captures a single rock-paper-scissors cycle;
    ``k=2`` can represent rock-paper-scissors-fire-water.

    Parameters
    ----------
    k
        Number of 2-D interaction blocks (must be a positive integer).
    initial_rating, eta_1, eta_2, player1_advantage
        Initial rating, rating learning rate, C-matrix learning rate and
        player-1 advantage.
    initial_c_matrix
        Optional initial ``C`` matrix: a previous mELO model, a mapping from
        player name to vector, or an array of shape ``(n_players, 2k)``.
    seed
        Seed for the uniform ``[-10, 10]`` initialisation of ``C``.  Defaults
        to ``0`` for reproducible fits; pass ``None`` for nondeterminism.
    save_history, track_predictions
        As for :class:`EloModel`.

    Examples
    --------
    >>> from melo import MELOModel
    >>> model = MELOModel(k=1, eta_1=16.0, eta_2=1.0, seed=0)
    >>> model.rate(["paper", "rock"], at=1)[0][0].matches
    1
    >>> 0.0 < model.predict_win([["paper"], ["rock"]])[0] < 1.0
    True
    """

    model_type = "mELO"

    def __init__(
        self,
        *,
        k: int = 1,
        initial_rating: float = 0.0,
        eta_1: float = 16.0,
        eta_2: float = 1.0,
        player1_advantage: float = 0.0,
        initial_c_matrix: Any = None,
        c_decay: float = 0.0,
        max_c_norm: float | None = None,
        seed: int | np.integer | None = 0,
        save_history: bool = False,
        track_predictions: bool = True,
    ) -> None:
        super().__init__(
            initial_rating=initial_rating,
            player1_advantage=player1_advantage,
            save_history=save_history,
            track_predictions=track_predictions,
        )
        cols = _c_matrix_columns(initial_c_matrix) if initial_c_matrix is not None else None
        if cols is not None:
            inferred = cols // 2
            if inferred != k and k == 1:
                k = inferred
        self._set_k(k)
        if eta_1 < 0 or eta_2 < 0:
            raise ValueError("learning rates must be non-negative")
        self.eta_1 = float(eta_1)
        self.eta_2 = float(eta_2)
        if not 0.0 <= c_decay < 1.0:
            raise ValueError(f"c_decay must lie in [0, 1), got {c_decay}")
        if max_c_norm is not None and max_c_norm <= 0.0:
            raise ValueError(f"max_c_norm must be positive, got {max_c_norm}")
        self.c_decay = float(c_decay)
        self.max_c_norm = None if max_c_norm is None else float(max_c_norm)
        self._rng = np.random.default_rng(seed)
        self._c = np.zeros((0, self._dim), dtype=np.float64)
        self._c0 = np.zeros((0, self._dim), dtype=np.float64)
        self._c_history_array: np.ndarray | None = None
        if initial_c_matrix is not None:
            # Applied once players are registered by fit/seed_from.
            self._pending_initial_c = initial_c_matrix
        else:
            self._pending_initial_c = None

    # convenient aliases
    @property
    def k(self) -> int:
        """The mELO complexity parameter."""
        return self._k

    @property
    def eta(self) -> float:
        """Alias for :attr:`eta_1` (matching EloModel)."""
        return self.eta_1

    @property
    def c_matrix(self) -> np.ndarray | None:
        """The current ``n x 2k`` C matrix (a copy)."""
        return self._c.copy()

    @property
    def advantage_matrix(self) -> np.ndarray:
        """Player-by-player advantage matrix ``A = C Omega C'``."""
        return _advantage_matrix(self._c, self.k)

    def advantage_submatrix(self, names: Sequence[str] | None = None) -> np.ndarray:
        """Advantage matrix for ``names`` (default: all players, model order)."""
        matrix = self.advantage_matrix
        if names is None:
            return matrix
        indices = [self._index[name] for name in names]
        return matrix[np.ix_(indices, indices)]

    def _set_k(self, k: int) -> None:
        if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
            raise TypeError(f"k must be a positive integer, got {k!r}")
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        if len(self.players) > 0 and getattr(self, "_k", int(k)) != int(k):
            raise ValueError("cannot change k after players have been rated")
        self._k = int(k)
        self._dim = 2 * self._k
        self._omega = omega_matrix(self._k)

    def _on_players_added(self, start: int, stop: int) -> None:
        total = stop
        dim = self._dim
        new_c = np.zeros((total, dim), dtype=np.float64)
        new_c0 = np.zeros((total, dim), dtype=np.float64)
        if start:
            new_c[:start] = self._c
            new_c0[:start] = self._c0
        fresh = self._rng.uniform(-10.0, 10.0, size=((stop - start), dim))
        new_c[start:stop] = fresh
        new_c0[start:stop] = fresh
        self._c, self._c0 = new_c, new_c0

    def _set_c_row(self, idx: int, row: np.ndarray) -> None:
        row = np.asarray(row, dtype=np.float64).ravel()
        if row.size != self._dim:
            raise ValueError(f"expected a C row of length {self._dim}, got {row.size}")
        if self._c.shape[0] <= idx:
            return
        self._c[idx] = row
        self._c0[idx] = row

    def _apply_pending_initial_c(self) -> None:
        if self._pending_initial_c is None:
            return
        self._apply_initial_c(self._pending_initial_c)
        self._pending_initial_c = None

    def _apply_initial_c(self, initial_c_matrix: Any) -> None:
        if hasattr(initial_c_matrix, "c_matrix") and initial_c_matrix.c_matrix is not None:
            previous = initial_c_matrix
            prev_players = list(getattr(previous, "players", []))
            prev_c = np.asarray(previous.c_matrix, dtype=np.float64)
            if prev_c.shape[1] != self._dim:
                raise ValueError(
                    f"initial_c_matrix has {prev_c.shape[1]} columns "
                    f"but k={self.k} needs {self._dim}"
                )
            prev_index = {name: i for i, name in enumerate(prev_players)}
            for idx, name in enumerate(self.players):
                if name in prev_index:
                    self._set_c_row(idx, prev_c[prev_index[name]])
            return
        if isinstance(initial_c_matrix, dict):
            for name, row in initial_c_matrix.items():
                match_idx = self._index.get(name)
                if match_idx is None:
                    continue
                self._set_c_row(match_idx, np.asarray(row, dtype=np.float64))
            return
        if hasattr(initial_c_matrix, "columns") and hasattr(initial_c_matrix, "iloc"):
            arr = np.asarray(initial_c_matrix.to_numpy(), dtype=np.float64)
            index = {str(name): i for i, name in enumerate(initial_c_matrix.index)}
        else:
            arr = np.asarray(initial_c_matrix, dtype=np.float64)
            index = None
        if arr.ndim != 2 or arr.shape[1] != self._dim:
            raise ValueError(
                f"initial_c_matrix must have shape (n_players, {self._dim}) "
                f"for k={self.k}, got {arr.shape}"
            )
        if index is not None:
            for idx, name in enumerate(self.players):
                if name in index:
                    self._set_c_row(idx, arr[index[name]])
        else:
            if arr.shape[0] != len(self.players):
                raise ValueError(
                    f"initial_c_matrix has {arr.shape[0]} rows but there are "
                    f"{len(self.players)} players"
                )
            for idx in range(len(self.players)):
                self._set_c_row(idx, arr[idx])

    # ------------------------------------------------------------------
    # prediction
    # ------------------------------------------------------------------
    def _pair_probability(
        self, rating_a: float, rating_b: float, c_a: Any, c_b: Any, advantage: float
    ) -> float:
        area = 0.0
        if c_a is not None and c_b is not None:
            a = np.asarray(c_a, dtype=np.float64)
            b = np.asarray(c_b, dtype=np.float64)
            area = float(np.sum(a[0::2] * b[1::2] - a[1::2] * b[0::2]))
        return float(sigmoid(ALPHA_ELO * (rating_a + advantage - rating_b + area)))

    def _probabilities_from_arrays(
        self,
        rating_a: np.ndarray,
        rating_b: np.ndarray,
        c_a: np.ndarray | None,
        c_b: np.ndarray | None,
        advantage: np.ndarray,
    ) -> np.ndarray:
        area = np.zeros(rating_a.size, dtype=np.float64)
        if c_a is not None and c_b is not None:
            area = np.sum(c_a[:, 0::2] * c_b[:, 1::2] - c_a[:, 1::2] * c_b[:, 0::2], axis=1)
        return np.asarray(
            sigmoid(ALPHA_ELO * (rating_a + advantage - rating_b + area)),
            dtype=np.float64,
        )

    # ------------------------------------------------------------------
    # online update
    # ------------------------------------------------------------------
    def _process_table(
        self,
        table: MatchTable,
        *,
        player1_advantage: Any,
        weights: Any,
        save_history: bool,
        pre_register_sorted: bool,
        append_history: bool,
        initial_ratings: Any = None,
    ) -> None:
        if initial_ratings is not None:
            self._seed_from(initial_ratings)
        n = len(table)
        order, inverse, times, p1, p2, outcome, adv, w, period_info = self._prepare_table(
            table,
            player1_advantage=player1_advantage,
            weights=weights,
            pre_register_sorted=pre_register_sorted,
        )
        if self._pending_initial_c is not None:
            self._apply_pending_initial_c()
        unique_times, period_id, period_ends = period_info
        n_periods = int(unique_times.size)
        n_players = len(self.players)
        base_period = self._period_count
        dim = self._dim

        hist = None
        c_hist = None
        c_snapshots: list[list[float]] | None = None
        if save_history and not append_history:
            hist = np.empty((n_players, n_periods, 3), dtype=np.float64)
            c_snapshots = []

        r = self._rating.tolist()
        c = self._c.reshape(-1).tolist()
        games = self._games.tolist()
        wins = self._wins.tolist()
        draws = self._draws.tolist()
        losses = self._losses.tolist()
        last_period = self._last_period.tolist()

        p1_list = p1.tolist()
        p2_list = p2.tolist()
        y_list = outcome.tolist()
        adv_list = adv.tolist()
        w_list = w.tolist()

        preds_sorted = np.empty(n, dtype=np.float64)
        alpha = ALPHA_ELO
        eta_1 = self.eta_1
        eta_2 = self.eta_2
        c_decay = self.c_decay
        max_c_norm = self.max_c_norm
        retain = 1.0 - c_decay
        exp = math.exp
        period_end_pos = 0
        end_index = int(period_ends[0]) if n_periods else -1

        for t in range(n):
            i = p1_list[t]
            j = p2_list[t]
            y = y_list[t]
            bi = i * dim
            bj = j * dim
            area = 0.0
            for b in range(0, dim, 2):
                area += c[bi + b] * c[bj + b + 1] - c[bi + b + 1] * c[bj + b]
            z = alpha * (r[i] + adv_list[t] - r[j] + area)
            if z >= 0.0:
                p = 1.0 / (1.0 + exp(-z))
            else:
                ez = exp(z)
                p = ez / (1.0 + ez)
            preds_sorted[t] = p
            delta = y - p
            if i != j:
                wd = w_list[t] * delta
                r[i] += eta_1 * wd
                r[j] -= eta_1 * wd
                step = eta_2 * wd
                for b in range(0, dim, 2):
                    ci0 = c[bi + b]
                    ci1 = c[bi + b + 1]
                    cj0 = c[bj + b]
                    cj1 = c[bj + b + 1]
                    # c_i += step * Omega c_j ; c_j -= step * Omega c_i
                    c[bi + b] = ci0 + step * cj1
                    c[bi + b + 1] = ci1 - step * cj0
                    c[bj + b] = cj0 - step * ci1
                    c[bj + b + 1] = cj1 + step * ci0
                if c_decay:
                    for b in range(0, dim, 2):
                        c[bi + b] *= retain
                        c[bi + b + 1] *= retain
                        c[bj + b] *= retain
                        c[bj + b + 1] *= retain
                if max_c_norm is not None:
                    for base in (bi, bj):
                        norm = math.sqrt(sum(c[base + b] * c[base + b] for b in range(dim)))
                        if norm > max_c_norm:
                            scale = max_c_norm / norm
                            for b in range(dim):
                                c[base + b] *= scale

            games[i] += 1
            games[j] += 1
            if y == 1.0:
                wins[i] += 1.0
                losses[j] += 1.0
            elif y == 0.0:
                losses[i] += 1.0
                wins[j] += 1.0
            elif y == 0.5:
                draws[i] += 1.0
                draws[j] += 1.0

            if t == end_index:
                p_idx = int(period_id[t])
                global_period = base_period + p_idx + 1
                prev_end = -1 if p_idx == 0 else int(period_ends[p_idx - 1])
                for m in range(prev_end + 1, t + 1):
                    last_period[p1_list[m]] = global_period
                    last_period[p2_list[m]] = global_period
                if save_history:
                    lag_vec = [
                        (global_period - last_period[k]) if games[k] > 0 else 0
                        for k in range(n_players)
                    ]
                    if hist is not None:
                        hist[:, p_idx, 0] = r
                        hist[:, p_idx, 1] = games
                        hist[:, p_idx, 2] = lag_vec
                        assert c_snapshots is not None
                        c_snapshots.append(c.copy())
                    else:
                        self._append_snapshot(float(unique_times[p_idx]), r, games, lag_vec, c)
                if period_end_pos + 1 < n_periods:
                    period_end_pos += 1
                    end_index = int(period_ends[period_end_pos])

        # write back
        self._rating[:] = r
        self._games[:] = games
        self._wins[:] = wins
        self._draws[:] = draws
        self._losses[:] = losses
        self._last_period[:] = last_period
        self._c[:] = np.asarray(c, dtype=np.float64).reshape(n_players, dim)
        self._period_count = base_period + n_periods
        self._clock = max(self._clock, float(unique_times[-1]) if n_periods else self._clock)

        preds_input = np.empty(n, dtype=np.float64)
        preds_input[order] = preds_sorted
        self._append_predictions(preds_input, table.outcome)

        if hist is not None:
            assert c_snapshots is not None
            c_hist = (
                np.asarray(c_snapshots, dtype=np.float64)
                .reshape(n_periods, n_players, dim)
                .transpose(1, 0, 2)
            )
            self._finish_history_arrays(unique_times, hist, c_hist)

    def fit(
        self,
        home: Any = None,
        away: Any = None,
        outcome: Any = None,
        times: Any = None,
        *,
        data: Any = None,
        k: int | None = None,
        player1_advantage: Any = None,
        weights: Any = None,
        save_history: bool | None = None,
        sort: bool = True,
        initial_ratings: Any = None,
        initial_c_matrix: Any = None,
        initial_rating: float | None = None,
        eta_1: float | None = None,
        eta_2: float | None = None,
        c_decay: float | None = None,
        max_c_norm: float | None = None,
        seed: int | np.integer | None = None,
    ) -> MELOModel:
        """Fit an mELO model to a whole table of matches.

        See :meth:`EloModel.fit` for the accepted input forms.  ``initial_c_matrix``
        warm-starts the C matrix; if ``k`` is omitted it is inferred from the
        supplied C matrix (or the constructor's ``k``).
        """
        if k is not None:
            self._set_k(k)
        if initial_rating is not None:
            self.initial_rating = float(initial_rating)
        if eta_1 is not None:
            if eta_1 < 0:
                raise ValueError("eta_1 must be non-negative")
            self.eta_1 = float(eta_1)
        if eta_2 is not None:
            if eta_2 < 0:
                raise ValueError("eta_2 must be non-negative")
            self.eta_2 = float(eta_2)
        if c_decay is not None:
            if not 0.0 <= c_decay < 1.0:
                raise ValueError(f"c_decay must lie in [0, 1), got {c_decay}")
            self.c_decay = float(c_decay)
        if max_c_norm is not None:
            if max_c_norm <= 0.0:
                raise ValueError(f"max_c_norm must be positive, got {max_c_norm}")
            self.max_c_norm = float(max_c_norm)
        if seed is not None and len(self.players) == 0:
            self._rng = np.random.default_rng(seed)
        table = _coerce_fit_input(home, away, outcome, times, data)
        self.sort = bool(sort)
        save = self.save_history if save_history is None else bool(save_history)
        if initial_c_matrix is not None:
            self._pending_initial_c = initial_c_matrix
        # If seeding from a previous mELO model and starting fresh, infer k.
        if (
            initial_ratings is not None
            and len(self.players) == 0
            and k is None
            and initial_c_matrix is None
        ):
            prev_k = getattr(initial_ratings, "k", None)
            if prev_k is not None and int(prev_k) != self.k:
                self._set_k(int(prev_k))
        self._process_table(
            table,
            player1_advantage=player1_advantage,
            weights=weights,
            save_history=save,
            pre_register_sorted=True,
            append_history=False,
            initial_ratings=initial_ratings,
        )
        return self

    def advantage_for(self, player_1: str, player_2: str) -> float:
        """The learned non-transitive advantage of ``player_1`` over ``player_2``."""
        i = self._index.get(player_1)
        j = self._index.get(player_2)
        if i is None or j is None:
            return 0.0
        a = self._c[i]
        b = self._c[j]
        return float(np.sum(a[0::2] * b[1::2] - a[1::2] * b[0::2]))


def _c_matrix_columns(obj: Any) -> int | None:
    if hasattr(obj, "c_matrix") and obj.c_matrix is not None:
        arr = np.asarray(obj.c_matrix)
        return int(arr.shape[1]) if arr.ndim == 2 else None
    if isinstance(obj, dict):
        for value in obj.values():
            return int(np.asarray(value).size)
        return None
    if hasattr(obj, "to_numpy"):
        arr = np.asarray(obj.to_numpy())
    else:
        try:
            arr = np.asarray(obj, dtype=np.float64)
        except (TypeError, ValueError):
            return None
    if arr.ndim == 2:
        return int(arr.shape[1])
    return None


def prediction_matrix(
    model: BaseRatingModel,
    agents: Sequence[str],
    *,
    decimals: int | None = 4,
    as_frame: bool = False,
    min_games: int = 0,
    default_ratings: float | None = None,
    player1_advantage: float | None = None,
) -> Any:
    """Pairwise win-probability matrix for a set of agents.

    Rows correspond to player 1, columns to player 2; ``M[i, j]`` is the
    predicted probability that agent ``i`` beats agent ``j``.

    Parameters
    ----------
    agents
        Player names; duplicates are removed and the order is sorted.
    decimals
        Round the probabilities to this many decimals.  ``None`` keeps full
        precision.
    as_frame
        Return a ``pandas.DataFrame`` instead of a numpy array.
    min_games, default_ratings, player1_advantage
        Forwarded to :meth:`BaseRatingModel.predict`.

    Examples
    --------
    >>> from melo import MELOModel
    >>> from melo.datasets import load_rps
    >>> model = MELOModel(k=1).fit(data=load_rps())
    >>> mat = prediction_matrix(model, ["PAPER", "ROCK", "SCISSORS"], decimals=2)
    >>> mat.shape
    (3, 3)
    >>> bool((mat > 0.9).sum() >= 3)
    True
    """
    names = sorted(set(agents))
    n = len(names)
    if n == 0:
        raise ValueError("agents must not be empty")
    p1 = np.repeat(names, n)
    p2 = np.tile(names, n)
    probs = model.predict_proba(
        p1,
        p2,
        min_games=min_games,
        default_ratings=default_ratings,
        player1_advantage=player1_advantage,
    )
    mat = probs.reshape(n, n)
    if decimals is not None:
        mat = np.round(mat, decimals)
    if as_frame:
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pandas is needed for as_frame=True") from exc
        return pd.DataFrame(mat, index=names, columns=names)
    return mat


def load_model(path: Any) -> BaseRatingModel:
    """Load a model previously saved with ``model.save(path)``."""
    source = Path(path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    return BaseRatingModel.from_dict(payload)

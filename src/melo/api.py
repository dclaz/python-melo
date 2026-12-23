"""Convenience functions for fitting models in one call.

The stateful classes (:class:`melo.EloModel`, :class:`melo.MELOModel`) are the
primary API.  These helpers construct a model, fit it to a match table and
return it::

    from melo import fit_melo
    from melo.datasets import load_rps

    model = fit_melo(load_rps(), k=1)
    model.leaderboard()
    model.prediction_matrix(["PAPER", "ROCK", "SCISSORS"])
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .models import EloModel, MELOModel, _c_matrix_columns

__all__ = ["fit_elo", "fit_melo"]


def fit_elo(
    match_data: Any = None,
    *,
    initial_ratings: Any = None,
    initial_rating: float = 0.0,
    eta: float = 16.0,
    player1_advantage: float | np.ndarray = 0.0,
    save_history: bool = True,
    sort: bool = True,
    **kwargs: Any,
) -> EloModel:
    """Fit an Elo model to a match table.

    Parameters
    ----------
    match_data
        DataFrame, mapping, array with columns
        ``(time, player_1, player_2, outcome)``, or a table object.
    initial_ratings
        Previous model/result or rating table used to warm-start ratings.
    initial_rating
        Rating for players not present in ``initial_ratings``.
    eta
        Learning rate (Elo K-factor).
    player1_advantage
        Advantage in rating points for the first side; scalar or one value per
        match.
    save_history
        Record the per-period rating history.
    sort
        Sort ``to_frame()`` by rating (default) rather than by name.

    Examples
    --------
    >>> from melo import fit_elo
    >>> from melo.datasets import load_rps
    >>> model = fit_elo(load_rps())
    >>> model.log_loss > 0.69
    True
    """
    if match_data is None:
        raise ValueError("match_data is required")
    adv = player1_advantage
    first_adv = float(np.asarray(adv).ravel()[0]) if np.ndim(adv) else float(adv)
    model = EloModel(
        initial_rating=initial_rating,
        eta=eta,
        player1_advantage=first_adv,
        save_history=save_history,
        track_predictions=kwargs.pop("track_predictions", True),
    )
    model.fit(
        data=match_data,
        player1_advantage=adv,
        save_history=save_history,
        sort=sort,
        initial_ratings=initial_ratings,
        **kwargs,
    )
    return model


def fit_melo(
    match_data: Any = None,
    *,
    initial_ratings: Any = None,
    initial_c_matrix: Any = None,
    initial_rating: float = 0.0,
    k: int | None = None,
    eta_1: float = 16.0,
    eta_2: float = 1.0,
    player1_advantage: float | np.ndarray = 0.0,
    c_decay: float = 0.0,
    max_c_norm: float | None = None,
    save_history: bool = True,
    sort: bool = True,
    seed: int | np.integer | None = 0,
    **kwargs: Any,
) -> MELOModel:
    """Fit a multidimensional Elo (mELO) model to a match table.

    Parameters
    ----------
    match_data
        Same accepted forms as :func:`fit_elo`.
    initial_ratings, initial_c_matrix
        Optional warm start for ratings and C: a previous model, a
        mapping/DataFrame keyed by player, or an ``(n_players, 2k)`` array.
        :func:`melo.estimate_c_from_data` produces both.
    k
        Number of 2-D interaction blocks.  Inferred from ``initial_c_matrix``
        when omitted; otherwise 1.
    eta_1, eta_2
        Learning rates for ratings and the C matrix.
    c_decay
        Multiplicative shrinkage on both players' C rows after each match.
    max_c_norm
        Optional L2-norm ceiling on each player's C row after each update.
    player1_advantage
        Advantage in rating points for the first side.
    save_history
        Record rating and C histories for diagnostics and plots.
    seed
        Seed for the uniform ``[-10, 10]`` initialisation of C.  Default ``0``
        makes fits reproducible; pass ``None`` for a fresh random draw.

    Examples
    --------
    >>> from melo import fit_melo
    >>> from melo.datasets import load_rps
    >>> model = fit_melo(load_rps(), k=1)
    >>> round(float(model.log_loss), 3) < 0.05
    True
    >>> model.k
    1
    """
    if match_data is None:
        raise ValueError("match_data is required")
    if k is None:
        cols = _c_matrix_columns(initial_c_matrix) if initial_c_matrix is not None else None
        if cols is not None:
            k = cols // 2
        elif initial_ratings is not None and getattr(initial_ratings, "k", None) is not None:
            k = int(initial_ratings.k)
        else:
            k = 1
    adv = player1_advantage
    first_adv = float(np.asarray(adv).ravel()[0]) if np.ndim(adv) else float(adv)
    model = MELOModel(
        k=k,
        initial_rating=initial_rating,
        eta_1=eta_1,
        eta_2=eta_2,
        player1_advantage=first_adv,
        c_decay=c_decay,
        max_c_norm=max_c_norm,
        seed=seed,
        save_history=save_history,
        track_predictions=kwargs.pop("track_predictions", True),
    )
    model.fit(
        data=match_data,
        k=k,
        player1_advantage=adv,
        save_history=save_history,
        sort=sort,
        initial_ratings=initial_ratings,
        initial_c_matrix=initial_c_matrix,
        c_decay=c_decay,
        max_c_norm=max_c_norm,
        seed=seed,
        **kwargs,
    )
    return model

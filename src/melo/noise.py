"""Outcome noise utilities.

``flip_outcomes`` flips a proportion of results to study how mELO behaves as
the signal-to-noise ratio falls.  Draws (``0.5``) are randomly resolved to a
win or a loss before flipping.
"""

from __future__ import annotations

import numpy as np

__all__ = ["flip_outcomes", "signal_to_noise_ratio"]


def flip_outcomes(outcomes, flip_probability: float = 0.1, *, rng=None) -> np.ndarray:
    """Flip a proportion of binary match outcomes.

    Parameters
    ----------
    outcomes
        Outcomes in ``{0, 0.5, 1}``.  Draws are first resolved randomly to
        0 or 1.
    flip_probability
        Probability that an outcome is flipped (the bit error rate ``kappa``).
    rng
        A ``numpy.random.Generator``, an integer seed, or ``None``.

    Returns
    -------
    numpy.ndarray
        Outcomes in ``{0.0, 1.0}``.

    Examples
    --------
    >>> import numpy as np
    >>> flip_outcomes([0, 1, 0, 1], flip_probability=0, rng=1)
    array([0., 1., 0., 1.])
    >>> rng = np.random.default_rng(0)
    >>> noisy = flip_outcomes(np.ones(1000), flip_probability=0.1, rng=rng)
    >>> round(float(noisy.mean()), 2)
    0.91
    """
    y = np.asarray(outcomes, dtype=np.float64).ravel()
    if y.size == 0:
        return np.zeros(0, dtype=np.float64)
    if not np.all(np.isin(y, (0.0, 0.5, 1.0))):
        raise ValueError("outcomes must be one of 0, 0.5, or 1")
    if not 0.0 <= flip_probability <= 1.0:
        raise ValueError(f"flip_probability must lie in [0, 1], got {flip_probability}")
    generator = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    resolved = y.copy()
    draws = resolved == 0.5
    if np.any(draws):
        resolved[draws] = generator.integers(0, 2, size=int(draws.sum())).astype(np.float64)
    flips = generator.random(y.size) < float(flip_probability)
    return np.where(flips, 1.0 - resolved, resolved)


def signal_to_noise_ratio(kappa: float) -> float:
    """Signal-to-noise ratio for a bit-error rate ``kappa`` in ``[0, 0.5]``.

    ``SNR = |0.5 - kappa| / sqrt(kappa * (1 - kappa))``.  ``kappa = 0`` is a
    noiseless signal (infinite SNR); ``kappa = 0.5`` is a coin flip (SNR 0).
    """
    k = float(kappa)
    if not 0.0 <= k <= 0.5:
        raise ValueError(f"kappa must lie in [0, 0.5], got {kappa}")
    if k == 0.0:
        return float("inf")
    if k == 0.5:
        return 0.0
    return float(abs(0.5 - k) / np.sqrt(k * (1.0 - k)))

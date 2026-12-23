"""The mELO interaction matrix Omega and helpers.

:func:`omega_matrix` builds the ``2k x 2k`` block-diagonal skew-symmetric
matrix used by the mELO model::

    Omega = sum_{b=1}^{k} (e_{2b-1} e_{2b}' - e_{2b} e_{2b-1}')

Each ``2 x 2`` block is the 90-degree rotation ``[[0, 1], [-1, 0]]``.  If
``c_i`` is player ``i``'s row of the ``C`` matrix, the non-transitive advantage
of ``i`` over ``j`` is the signed area ``c_i Omega c_j'``.
"""

from __future__ import annotations

import numpy as np

__all__ = ["omega_matrix", "advantage_matrix", "omega_apply", "signed_area"]


def _validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"k must be a positive integer, got {k!r}")
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    return int(k)


def omega_matrix(k: int) -> np.ndarray:
    """Construct the ``2k x 2k`` Omega matrix for a given complexity ``k``.

    Examples
    --------
    >>> omega_matrix(1)
    array([[ 0.,  1.],
           [-1.,  0.]])
    >>> omega_matrix(2)
    array([[ 0.,  1.,  0.,  0.],
           [-1.,  0.,  0.,  0.],
           [ 0.,  0.,  0.,  1.],
           [ 0.,  0., -1.,  0.]])
    """
    k = _validate_k(k)
    omega = np.zeros((2 * k, 2 * k), dtype=np.float64)
    for b in range(k):
        omega[2 * b, 2 * b + 1] = 1.0
        omega[2 * b + 1, 2 * b] = -1.0
    return omega


def omega_apply(vectors: np.ndarray, k: int | None = None) -> np.ndarray:
    """Apply Omega to a vector or stack of row vectors.

    ``vectors`` has shape ``(..., 2k)``.  For every pair of coordinates
    ``(x, y)`` this returns ``(y, -x)`` -- the same operation as
    ``vectors @ Omega.T``.
    """
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim == 0 or arr.shape[-1] % 2 != 0:
        raise ValueError("vectors must have an even last dimension (2k)")
    if k is not None and arr.shape[-1] != 2 * _validate_k(k):
        raise ValueError(f"expected last dimension {2 * k}, got {arr.shape[-1]}")
    out = np.empty_like(arr)
    out[..., 0::2] = arr[..., 1::2]
    out[..., 1::2] = -arr[..., 0::2]
    return out


def signed_area(c_i: np.ndarray, c_j: np.ndarray) -> float:
    """Signed area ``c_i Omega c_j'`` for two flat ``2k`` vectors.

    The sum of the signed areas of the parallelograms formed by the ``k``
    coordinate pairs.
    """
    a = np.asarray(c_i, dtype=np.float64).ravel()
    b = np.asarray(c_j, dtype=np.float64).ravel()
    if a.shape != b.shape or a.size % 2 != 0:
        raise ValueError("c_i and c_j must both have even length 2k")
    return float(sum(a[2 * i] * b[2 * i + 1] - a[2 * i + 1] * b[2 * i] for i in range(a.size // 2)))


def advantage_matrix(c_matrix: np.ndarray, k: int | None = None) -> np.ndarray:
    """Return the advantage/disadvantage matrix ``A = C Omega C'``.

    ``A[i, j]`` is the signed advantage player ``i`` has over player ``j``;
    it is skew-symmetric with a zero diagonal.
    """
    c = np.asarray(c_matrix, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] % 2 != 0:
        raise ValueError("C must be a 2-D matrix with an even number of columns")
    if k is not None:
        k = _validate_k(k)
        if c.shape[1] != 2 * k:
            raise ValueError(f"C must have {2 * k} columns for k={k}")
    omega = omega_matrix(c.shape[1] // 2)
    adv = c @ omega @ c.T
    # enforce exact skew-symmetry against rounding noise
    return 0.5 * (adv - adv.T)

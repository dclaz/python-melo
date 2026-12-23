"""Antisymmetric matrix tools: Hodge and real Schur decompositions.

The paper's key observation is that a table of pairwise win-loss logits is an
antisymmetric ("flow") matrix.  Hodge theory splits it into a *transitive*
part, explained by a single Elo rating per player, and a *cyclic* part that
single ratings cannot explain.  The real Schur decomposition writes the cyclic
part as a sum of ``2 x 2`` signed-area blocks -- exactly the structure mELO
learns with its ``C`` matrix.

Examples
--------
>>> import numpy as np
>>> from melo.decomposition import hodge_decomposition, grad
>>> r = np.array([2.0, 0.0, -2.0])
>>> flow = grad(r)
>>> h = hodge_decomposition(flow)
>>> np.allclose(h.transitive, flow, atol=1e-12)
True
>>> float(np.max(np.abs(h.cyclic))) < 1e-12
True
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ._data import parse_match_data
from .omega import omega_matrix

__all__ = [
    "grad",
    "div",
    "rot",
    "curl",
    "hodge_decomposition",
    "HodgeDecomposition",
    "schur_decomposition",
    "SchurDecomposition",
    "required_k",
    "advantage_matrix",
    "estimate_c_matrix",
    "CEstimate",
    "empirical_probability_matrix",
    "estimate_advantage_matrix",
    "CInitialization",
    "estimate_c_from_data",
    "orthogonality_diagnostics",
]

ALPHA_ELO = float(np.log(10.0) / 400.0)


def _as_square(A: Any) -> np.ndarray:
    arr = np.asarray(A, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"expected a square matrix, got shape {arr.shape}")
    return arr


def grad(r: Any) -> np.ndarray:
    """Combinatorial gradient of a rating vector: ``r 1' - 1 r'``."""
    ratings = np.asarray(r, dtype=np.float64).ravel()
    return ratings[:, None] - ratings[None, :]


def div(A: Any) -> np.ndarray:
    """Divergence of a flow: row averages ``A 1 / n``."""
    arr = _as_square(A)
    return arr.sum(axis=1) / arr.shape[0]


def curl(A: Any) -> np.ndarray:
    """The curl three-tensor ``curl(A)[i,j,k] = A[i,j] + A[j,k] - A[i,k]``."""
    arr = _as_square(A)
    n = arr.shape[0]
    out = np.empty((n, n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            out[i, j, :] = arr[i, j] + arr[j, :] - arr[i, :]
    return out


def rot(A: Any) -> np.ndarray:
    """Rotation projection: ``rot(A)[i,j] = (1/n) sum_k curl(A)[i,j,k]``.

    For an antisymmetric ``A`` this equals ``A - grad(div(A))``.
    """
    arr = _as_square(A)
    r = div(arr)
    return arr - grad(r)  # the n factors cancel; equivalent to the curl average


@dataclass(frozen=True)
class HodgeDecomposition:
    """Result of splitting an antisymmetric flow into transitive + cyclic parts."""

    ratings: np.ndarray
    """Divergence vector, the Elo ratings implied by the flow."""

    transitive: np.ndarray
    """``grad(ratings)`` -- the component Elo can explain."""

    cyclic: np.ndarray
    """``rot(A)`` -- the non-transitive component mELO learns."""

    def reconstruct(self) -> np.ndarray:
        """Return ``transitive + cyclic``."""
        return self.transitive + self.cyclic

    @property
    def div(self) -> np.ndarray:
        """Alias for :attr:`ratings`."""
        return self.ratings


def hodge_decomposition(A: Any) -> HodgeDecomposition:
    """Split an antisymmetric matrix into gradient and rotation components."""
    arr = _as_square(A)
    if not np.allclose(arr, -arr.T, atol=1e-8):
        raise ValueError("Hodge decomposition expects an antisymmetric matrix")
    ratings = div(arr)
    transitive = grad(ratings)
    cyclic = arr - transitive
    return HodgeDecomposition(ratings=ratings, transitive=transitive, cyclic=cyclic)


@dataclass(frozen=True)
class SchurDecomposition:
    """Real Schur decomposition of an antisymmetric matrix.

    ``A = Q Lambda Q'`` with ``Q`` orthonormal (``n x 2r``), ``Lambda``
    block-diagonal ``2 x 2`` blocks ``lambda_b J`` and ``J = [[0, 1], [-1, 0]]``.
    ``lambdas`` are the positive block magnitudes, sorted descending.
    """

    q: np.ndarray
    lambda_matrix: np.ndarray
    lambdas: np.ndarray
    rank: int

    def reconstruct(self) -> np.ndarray:
        """Return ``Q @ Lambda @ Q.T``."""
        return self.q @ self.lambda_matrix @ self.q.T


def _default_tol(A: np.ndarray) -> float:
    scale = max(1.0, float(np.max(np.abs(A))) if A.size else 1.0)
    return 1e-10 * scale


def schur_decomposition(A: Any, *, tol: float | None = None) -> SchurDecomposition:
    """Real Schur decomposition specialised to antisymmetric matrices.

    Antisymmetric matrices have eigenvalues ``{0, +/-i lambda_b}``.  For each
    positive imaginary eigenvalue ``i lambda`` with eigenvector ``u + i w``,
    the orthonormal pair ``(u/||u||, w/||w||)`` spans a rotation-invariant plane
    on which ``A`` acts as ``lambda J``.  Stacking these pairs gives the
    factorisation ``A = Q lambda-block Q'``.

    Examples
    --------
    >>> import numpy as np
    >>> from melo.omega import omega_matrix
    >>> C = np.array([[1.0, 2.0], [3.0, -1.0], [-2.0, 0.5]])
    >>> A = C @ omega_matrix(1) @ C.T
    >>> s = schur_decomposition(A)
    >>> np.allclose(s.reconstruct(), A, atol=1e-10)
    True
    """
    arr = _as_square(A)
    if not np.allclose(arr, -arr.T, atol=1e-8):
        raise ValueError("schur_decomposition expects an antisymmetric matrix")
    n = arr.shape[0]
    if tol is None:
        tol = _default_tol(arr)
    if n == 0 or np.max(np.abs(arr)) <= tol:
        return SchurDecomposition(
            q=np.zeros((n, 0)), lambda_matrix=np.zeros((0, 0)), lambdas=np.zeros(0), rank=0
        )

    evals, evecs = np.linalg.eig(arr)
    blocks: list[tuple[float, np.ndarray, np.ndarray]] = []
    for k in range(n):
        lam = float(evals[k].imag)
        if lam > tol:
            v = evecs[:, k]
            u = v.real
            w = v.imag
            nu = float(np.linalg.norm(u))
            nw = float(np.linalg.norm(w))
            if nu <= 0.0 or nw <= 0.0:
                continue
            qa = u / nu
            qb = w / nw
            # Re-orthogonalise against floating point drift, preserving orientation.
            qb = qb - (qa @ qb) * qa
            qb /= np.linalg.norm(qb)
            # A q_a should be -lam q_b; sign of w is arbitrary, so choose the
            # orientation that makes q_a' A q_b = +lam.
            if float(qa @ (arr @ qb)) < 0.0:
                qb = -qb
            blocks.append((lam, qa, qb))
    blocks.sort(key=lambda item: item[0], reverse=True)

    r = len(blocks)
    Q = np.zeros((n, 2 * r), dtype=np.float64)
    Lambda = np.zeros((2 * r, 2 * r), dtype=np.float64)
    lambdas = np.zeros(r, dtype=np.float64)
    for b, (lam, qa, qb) in enumerate(blocks):
        Q[:, 2 * b] = qa
        Q[:, 2 * b + 1] = qb
        Lambda[2 * b, 2 * b + 1] = lam
        Lambda[2 * b + 1, 2 * b] = -lam
        lambdas[b] = lam
    return SchurDecomposition(q=Q, lambda_matrix=Lambda, lambdas=lambdas, rank=2 * r)


def required_k(A: Any, *, tol: float | None = None) -> int:
    """Number of ``k`` blocks needed to represent ``A`` exactly."""
    return int(schur_decomposition(A, tol=tol).lambdas.size)


def advantage_matrix(C: Any, *, k: int | None = None) -> np.ndarray:
    """Return the advantage matrix ``A = C Omega C'``."""
    c = np.asarray(C, dtype=np.float64)
    if c.ndim != 2 or c.shape[1] % 2 != 0:
        raise ValueError("C must have an even number of columns")
    k_eff = c.shape[1] // 2 if k is None else int(k)
    return c @ omega_matrix(k_eff) @ c.T


@dataclass(frozen=True)
class CEstimate:
    """Result of estimating an mELO ``C`` matrix from an advantage matrix."""

    c_matrix: np.ndarray
    """The estimated ``n x 2k`` matrix."""

    error: float
    """Squared Frobenius reconstruction error ``||A - C Omega C'||_F^2``."""

    required_k: int
    """Number of 2-D blocks (``k``) needed to represent ``A`` exactly."""

    lambdas: np.ndarray
    """All nonzero block magnitudes found in ``A``, sorted descending."""

    @property
    def reconstruction(self) -> np.ndarray:
        """``C Omega C'``."""
        return advantage_matrix(self.c_matrix)


def estimate_c_matrix(
    A_mat: Any,
    k: int = 1,
    *,
    tol: float | None = None,
) -> CEstimate:
    """Estimate an mELO ``C`` matrix from a skew-symmetric advantage matrix.

    This is the deterministic, optimal low-rank approximation: the real Schur
    decomposition gives the best rank-``2k`` antisymmetric approximation, so
    for ``k >= required_k`` the reconstruction error is zero.  Blocks are kept
    in descending order of magnitude.

    Examples
    --------
    >>> import numpy as np
    >>> from melo.omega import omega_matrix
    >>> rng = np.random.default_rng(7)
    >>> C_true = rng.normal(size=(5, 2))
    >>> A = C_true @ omega_matrix(1) @ C_true.T
    >>> result = estimate_c_matrix(A, k=1)
    >>> result.required_k
    1
    >>> round(result.error, 10)
    0.0
    >>> np.allclose(result.reconstruction, A)
    True
    """
    arr = _as_square(A_mat)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError(f"k must be a positive integer, got {k!r}")
    k = int(k)
    s = schur_decomposition(arr, tol=tol)
    n = arr.shape[0]
    C = np.zeros((n, 2 * k), dtype=np.float64)
    usable = min(k, s.lambdas.size)
    for b in range(usable):
        scale = float(np.sqrt(max(s.lambdas[b], 0.0)))
        C[:, 2 * b] = scale * s.q[:, 2 * b]
        C[:, 2 * b + 1] = scale * s.q[:, 2 * b + 1]
    reconstruction = advantage_matrix(C, k=k)
    error = float(np.sum((arr - reconstruction) ** 2))
    return CEstimate(
        c_matrix=C,
        error=error,
        required_k=int(s.lambdas.size),
        lambdas=s.lambdas.copy(),
    )


def empirical_probability_matrix(
    data: Any,
    *,
    players: Any = None,
    smoothing: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Empirical pairwise win-probability matrix from match data.

    Returns ``(P, N, players)`` where ``P[i,j]`` is the observed probability
    that player ``i`` beats player ``j`` and ``N[i,j]`` is the number of
    matches between them (counted from both orientations).  Unobserved pairs
    are given the neutral value ``0.5``.
    """
    table = parse_match_data(data)
    if players is None:
        names = sorted({*table.player_1.tolist(), *table.player_2.tolist()})
    else:
        names = list(players)
    index = {name: i for i, name in enumerate(names)}
    n = len(names)
    wins = np.zeros((n, n), dtype=np.float64)
    games = np.zeros((n, n), dtype=np.float64)
    for p1, p2, y in zip(table.player_1, table.player_2, table.outcome):
        i = index.get(p1)
        j = index.get(p2)
        if i is None or j is None or i == j:
            continue
        value = float(y)
        wins[i, j] += value
        wins[j, i] += 1.0 - value
        games[i, j] += 1.0
        games[j, i] += 1.0
    if smoothing < 0.0:
        raise ValueError("smoothing must be non-negative")
    p = np.full((n, n), 0.5, dtype=np.float64)
    played = games > 0
    if smoothing:
        p[played] = (wins[played] + smoothing) / (games[played] + 2.0 * smoothing)
    else:
        p[played] = wins[played] / games[played]
    np.fill_diagonal(p, 0.5)
    return p, games, names


def _logit_advantage_matrix(p: np.ndarray, *, alpha: float, clip: float) -> np.ndarray:
    tiny = np.finfo(np.float64).tiny
    pc = np.clip(p, tiny, 1.0 - tiny)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        A = np.log(pc / (1.0 - pc)) / alpha
    A = np.clip(A, -clip, clip)
    np.fill_diagonal(A, 0.0)
    return 0.5 * (A - A.T)


def estimate_advantage_matrix(
    data: Any,
    *,
    alpha: float = ALPHA_ELO,
    clip: float = 1000.0,
    players: Any = None,
    smoothing: float = 0.0,
) -> np.ndarray:
    """Estimate the advantage/disadvantage matrix from match data.

    Combines the empirical win matrix with the paper's logit transform:
    ``A_ij = logit(p_ij) / alpha``, clipped to ``[-clip, clip]``.  With the
    default ``alpha = log(10) / 400`` entries are on the Elo rating scale; pass
    ``alpha=1`` for raw log-odds.

    Unobserved pairs are neutral (``0``), and the diagonal is zero.  The
    result is skew-symmetric.

    Examples
    --------
    >>> from melo.datasets import load_rps
    >>> A = estimate_advantage_matrix(load_rps())
    >>> A.shape
    (3, 3)
    >>> bool(abs(A[0, 1]) > 500)
    True
    """
    p, _, _ = empirical_probability_matrix(data, players=players, smoothing=smoothing)
    return _logit_advantage_matrix(p, alpha=alpha, clip=clip)


@dataclass(frozen=True)
class CInitialization:
    """Data-driven initialisation of an mELO model's ratings and C matrix.

    Returned by :func:`estimate_c_from_data`.  ``ratings`` is the divergence of
    the empirical logit matrix (Hodge transitive component) and ``c_matrix`` is
    the Schur low-rank factor of either the cyclic component (the paper's
    recommendation in Appendix F.3) or the full advantage matrix.
    """

    players: list[str]
    ratings: np.ndarray
    c_matrix: np.ndarray
    advantage_matrix: np.ndarray
    cyclic: np.ndarray
    error: float
    required_k: int
    lambdas: np.ndarray
    cyclic_only: bool

    def rating_map(self) -> dict[str, float]:
        """Map player name to its initial rating estimate."""
        return {name: float(value) for name, value in zip(self.players, self.ratings)}

    def c_by_player(self) -> dict[str, np.ndarray]:
        """Map player name to its initial C row."""
        return {name: self.c_matrix[i].copy() for i, name in enumerate(self.players)}

    def to_records(self) -> list[dict[str, Any]]:
        """Records accepted by ``EloModel.fit(..., initial_ratings=...)``."""
        return [
            {"name": name, "rating": float(rating), "matches": 0, "lag": 0}
            for name, rating in zip(self.players, self.ratings)
        ]

    def to_ratings(self) -> list[Any]:
        """Return the rating estimates as :class:`melo.models.Rating` objects."""
        from .models import Rating

        return [
            Rating(name=name, rating=float(rating), c_vector=self.c_matrix[i].copy())
            for i, (name, rating) in enumerate(zip(self.players, self.ratings))
        ]


def estimate_c_from_data(
    data: Any,
    k: int = 1,
    *,
    cyclic_only: bool = True,
    alpha: float = ALPHA_ELO,
    clip: float = 1000.0,
    players: Any = None,
    smoothing: float = 0.0,
    tol: float | None = None,
) -> CInitialization:
    """Initialise ratings and C from an empirical match table.

    This is the paper's decomposition recipe for warm-starting mELO:

    1. build the empirical win-probability logit matrix ``A``;
    2. split it with the Hodge decomposition into transitive
       ``grad(r)`` and cyclic ``rot(A)`` components;
    3. take the real Schur decomposition of the cyclic component and keep the
       ``k`` largest 2-D signed-area blocks as ``C``.

    ``cyclic_only=True`` follows Appendix F.3, which recommends removing the
    transitive component before the Schur decomposition because the online
    rating vector learns it separately.  Set ``cyclic_only=False`` to factor
    the full ``A`` instead.

    Examples
    --------
    >>> from melo.datasets import load_rps
    >>> init = estimate_c_from_data(load_rps(), k=1)
    >>> init.required_k
    1
    >>> init.c_matrix.shape
    (3, 2)
    >>> bool(init.error < 1e-12)
    True
    """
    p, _, names = empirical_probability_matrix(data, players=players, smoothing=smoothing)
    A = _logit_advantage_matrix(p, alpha=alpha, clip=clip)
    h = hodge_decomposition(A)
    target = h.cyclic if cyclic_only else A
    est = estimate_c_matrix(target, k=k, tol=tol)
    error = float(np.sum((target - est.reconstruction) ** 2))
    return CInitialization(
        players=list(names),
        ratings=h.ratings.copy(),
        c_matrix=est.c_matrix,
        advantage_matrix=A,
        cyclic=h.cyclic.copy(),
        error=error,
        required_k=est.required_k,
        lambdas=est.lambdas,
        cyclic_only=bool(cyclic_only),
    )


def orthogonality_diagnostics(
    c_matrix: Any,
    ratings: Any = None,
) -> dict[str, float]:
    """Measure how orthogonal the C coordinates are.

    The paper describes the rows of the C factor as orthogonal to each other,
    to the rating vector ``r`` and to the all-ones vector.  In our
    ``n x 2k`` row-vector convention this means the columns of ``C`` are
    orthonormal, have zero mean, and are orthogonal to ``r``.  Returns the
    largest normalised violation of each condition (0 is ideal).

    Examples
    --------
    >>> from melo.datasets import load_rps
    >>> init = estimate_c_from_data(load_rps(), k=1)
    >>> report = orthogonality_diagnostics(init.c_matrix, init.ratings)
    >>> bool(report["column_offdiag_max"] < 1e-10)
    True
    """
    arr = np.asarray(c_matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError("c_matrix must be a 2-D matrix")
    norms = np.linalg.norm(arr, axis=0)
    norms_safe = np.where(norms > 0, norms, 1.0)
    normalised = arr / norms_safe
    gram = normalised.T @ normalised
    offdiag = gram - np.diag(np.diag(gram))
    constant = normalised.sum(axis=0) / np.sqrt(arr.shape[0])
    report = {
        "column_norm_min": float(norms.min()) if norms.size else 0.0,
        "column_norm_max": float(norms.max()) if norms.size else 0.0,
        "column_offdiag_max": float(np.max(np.abs(offdiag))) if offdiag.size else 0.0,
        "constant_overlap_max": float(np.max(np.abs(constant))) if constant.size else 0.0,
    }
    if ratings is not None:
        r = np.asarray(ratings, dtype=np.float64).ravel()
        if r.size != arr.shape[0]:
            raise ValueError("ratings must have one entry per row of C")
        r_norm = float(np.linalg.norm(r))
        if r_norm > 0:
            overlap = (r @ normalised) / r_norm
            report["rating_overlap_max"] = float(np.max(np.abs(overlap)))
        else:
            report["rating_overlap_max"] = 0.0
    return report

"""Matplotlib figures for mELO models, diagnostics and the paper's geometry.

Requires matplotlib.  Every function accepts an optional ``ax`` and returns the
axes it drew on, so figures compose.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .decomposition import schur_decomposition
from .diagnostics import calibration_curve
from .models import BaseRatingModel, MELOModel

__all__ = [
    "plot_ratings",
    "plot_c_vectors",
    "plot_advantage_matrix",
    "plot_prediction_matrix",
    "plot_dominance_graph",
    "plot_schur_geometry",
    "plot_melo_geometry",
    "plot_noise_surface",
    "plot_noise_curve",
    "plot_calibration",
    "plot_tuning",
    "plot_c_norms",
    "plot_learning_curve",
    "plot_model_comparison",
]


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "plotting needs matplotlib; install it with: pip install matplotlib"
        ) from exc
    return plt


def _axes(ax: Any, **kwargs: Any) -> Any:
    if ax is not None:
        return ax
    plt = _plt()
    _, ax = plt.subplots(**kwargs)
    return ax


def _period_values(model: BaseRatingModel) -> np.ndarray:
    times = model.periods
    hist = model.rating_history
    if times is None:
        assert hist is not None
        return np.arange(1, hist.shape[1] + 1, dtype=np.float64)
    return np.asarray(times, dtype=np.float64)


def plot_ratings(
    model: BaseRatingModel,
    *,
    players: Sequence[str] | None = None,
    top: int | None = 6,
    ax: Any = None,
    title: str | None = None,
    xlabel: str = "Time period",
    ylabel: str | None = None,
    cutoff_lines: Sequence[float] | None = None,
    figsize: tuple[float, float] = (10, 5),
    **kwargs: Any,
) -> Any:
    """Plot rating trajectories from a fitted model's history.

    Parameters
    ----------
    model
        A model fitted with ``save_history=True``.
    players
        Which players to draw.  Defaults to the highest-rated ``top`` players
        at the end of the history.
    top
        Number of players to draw when ``players`` is omitted.
    cutoff_lines
        Optional x positions for vertical dashed lines (e.g. train/test splits).
    """
    hist = model.rating_history
    if hist is None:
        raise ValueError("model has no history; fit with save_history=True")
    ax = _axes(ax, figsize=figsize)
    times = _period_values(model)
    final_ratings = hist[:, -1, 0]
    if players is None:
        order = np.argsort(-final_ratings, kind="stable")
        count = len(order) if top is None else min(top, len(order))
        names = [model.players[i] for i in order[:count]]
    else:
        names = list(players)
    palette = _plt().get_cmap("tab10")
    for j, name in enumerate(names):
        if name not in model.players:
            continue
        idx = model.players.index(name)
        ax.plot(times, hist[idx, :, 0], label=name, color=palette(j % 10), **kwargs)
    if cutoff_lines:
        for pos in cutoff_lines:
            ax.axvline(pos, color="0.35", linestyle="--", linewidth=1)
    suffix = f" (k={model.k})" if isinstance(model, MELOModel) else ""
    ax.set_title(title or f"{model.model_type} ratings{suffix}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel or "Rating")
    if names:
        ax.legend(fontsize="small", ncol=2, loc="best")
    ax.grid(alpha=0.25)
    return ax


def plot_c_vectors(
    model: MELOModel,
    *,
    players: Sequence[str] | None = None,
    ax: Any = None,
    ncols: int = 3,
    figsize: tuple[float, float] | None = None,
    **kwargs: Any,
) -> Any:
    """Faceted evolution of every player's C-vector components.

    One panel per player and one line per coordinate of ``c_i``.
    """
    if not isinstance(model, MELOModel):
        raise TypeError("plot_c_vectors() needs a MELOModel")
    c_hist = model.c_history
    if c_hist is None:
        raise ValueError("model has no C history; fit with save_history=True")
    plt = _plt()
    times = _period_values(model)
    if players is None:
        if len(model.players) <= 8:
            names = list(model.players)
        else:
            final = (
                model.rating_history[:, -1, 0]
                if model.rating_history is not None
                else model._rating
            )
            order = np.argsort(-final, kind="stable")[:8]
            names = [model.players[i] for i in order]
    else:
        names = list(players)
    if ax is None:
        nrows = int(np.ceil(len(names) / ncols))
        figsize = figsize or (3.4 * ncols, 2.3 * nrows)
        _, axes = plt.subplots(nrows, ncols, figsize=figsize, sharex=True)
        axes = np.atleast_1d(axes).ravel()
    else:
        axes = np.atleast_1d(ax).ravel()
    palette = plt.get_cmap("tab10")
    for panel, name in enumerate(names):
        axis = axes[panel]
        idx = model.players.index(name)
        for b in range(c_hist.shape[2]):
            axis.plot(times, c_hist[idx, :, b], color=palette(b % 10), label=f"c_{b + 1}")
        axis.set_title(name, fontsize="medium")
        axis.grid(alpha=0.25)
    for extra in axes[len(names) :]:
        extra.set_visible(False)
    if len(names) and c_hist.shape[2] <= 8:
        axes[0].legend(fontsize="x-small", ncol=2)
    for axis in axes[: len(names)]:
        axis.set_xlabel("Time period")
    axes[0].set_ylabel("C component")
    return axes if len(names) > 1 else axes[0]


def plot_advantage_matrix(
    model: MELOModel,
    *,
    players: Sequence[str] | None = None,
    ax: Any = None,
    cmap: str = "RdBu_r",
    annotate: bool = True,
    fmt: str = "{:.0f}",
    figsize: tuple[float, float] = (8, 6),
    **kwargs: Any,
) -> Any:
    """Heatmap of the advantage matrix ``A = C Omega C'``."""
    if not isinstance(model, MELOModel):
        raise TypeError("plot_advantage_matrix() needs a MELOModel")
    names = list(model.players) if players is None else list(players)
    A = model.advantage_submatrix(names)
    ax = _axes(ax, figsize=figsize)
    vmax = float(np.max(np.abs(A))) if A.size else 1.0
    if vmax == 0.0:
        vmax = 1.0
    image = ax.imshow(A, cmap=cmap, vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    ax.set_title("Advantage matrix A = C Ω C'")
    if annotate and len(names) <= 20:
        for i in range(len(names)):
            for j in range(len(names)):
                value = A[i, j]
                color = "white" if abs(value) > 0.6 * vmax else "black"
                ax.text(
                    j,
                    i,
                    fmt.format(value),
                    ha="center",
                    va="center",
                    fontsize="x-small",
                    color=color,
                )
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Rating-point advantage")
    return ax


def plot_prediction_matrix(
    matrix: Any,
    agents: Sequence[str],
    *,
    ax: Any = None,
    cmap: str = "RdBu_r",
    annotate: bool = True,
    fmt: str = "{:.3f}",
    figsize: tuple[float, float] = (6, 5),
    **kwargs: Any,
) -> Any:
    """Heatmap of a pairwise win-probability matrix."""
    mat = np.asarray(matrix, dtype=np.float64)
    names = list(agents)
    ax = _axes(ax, figsize=figsize)
    image = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(names)))
    ax.set_yticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_yticklabels(names)
    ax.set_title("Predicted win probability (row beats column)")
    if annotate:
        for i in range(len(names)):
            for j in range(len(names)):
                value = mat[i, j]
                color = "white" if abs(value - 0.5) > 0.35 else "black"
                ax.text(
                    j, i, fmt.format(value), ha="center", va="center", fontsize="small", color=color
                )
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="P(row beats column)")
    return ax


def plot_dominance_graph(
    names: Sequence[str],
    probabilities: Any,
    *,
    ax: Any = None,
    threshold: float = 0.5,
    figsize: tuple[float, float] = (6, 6),
    node_colors: Sequence[Any] | None = None,
    title: str = "Dominance graph",
    show_labels: bool = True,
    **kwargs: Any,
) -> Any:
    """Draw a directed dominance graph from a win-probability matrix.

    An arrow ``i -> j`` means ``i`` beats ``j`` with probability above
    ``threshold``.  Arrow width and opacity scale with the probability margin.
    """
    from matplotlib.patches import Circle, FancyArrowPatch

    names = list(names)
    P = np.asarray(probabilities, dtype=np.float64)
    n = len(names)
    if P.shape != (n, n):
        raise ValueError(f"probabilities must have shape ({n}, {n}), got {P.shape}")
    ax = _axes(ax, figsize=figsize)
    if n == 1:
        angles = np.array([0.0])
    else:
        angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, n, endpoint=False)
    positions = np.column_stack([np.cos(angles), np.sin(angles)])
    palette = _plt().get_cmap("tab10")
    colors = list(node_colors) if node_colors is not None else [palette(i % 10) for i in range(n)]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            p = P[i, j]
            if p <= threshold:
                continue
            # Draw each unordered pair once, oriented toward the winner.
            if p == 0.5:
                continue
            margin = abs(p - 0.5) * 2.0
            start = positions[i] + 0.13 * (positions[j] - positions[i])
            end = positions[j] - 0.15 * (positions[j] - positions[i])
            arrow = FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=12 + 10 * margin,
                linewidth=0.8 + 2.2 * margin,
                color="0.25",
                alpha=0.45 + 0.5 * margin,
                connectionstyle="arc3,rad=0.12",
                shrinkA=0,
                shrinkB=0,
                zorder=1,
            )
            ax.add_patch(arrow)
    for i, name in enumerate(names):
        ax.add_patch(
            Circle(
                positions[i], 0.16, facecolor=colors[i], edgecolor="white", linewidth=1.5, zorder=3
            )
        )
        if show_labels:
            ax.text(
                positions[i, 0],
                positions[i, 1],
                name,
                ha="center",
                va="center",
                fontsize="small",
                fontweight="bold",
                zorder=4,
            )
    ax.set_xlim(-1.35, 1.35)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title)
    return ax


def plot_schur_geometry(
    transitive: Any,
    cyclic: Any = None,
    *,
    ax: Any = None,
    labels: Sequence[str] | None = None,
    figsize: tuple[float, float] = (11, 5),
    **kwargs: Any,
) -> Any:
    """Visualise the real Schur decomposition behind mELO.

    Each row of the leading two columns of ``Q`` is plotted as a point.  Rows
    from a transitive matrix lie on a straight line; rows from a cyclic matrix
    lie on a circle centred at the origin.  The signed area between two rows is
    the mELO interaction term ``c_i Omega c_j``.
    """
    plt = _plt()
    panels = [(transitive, "Transitive component (linear)")]
    if cyclic is not None:
        panels.append((cyclic, "Cyclic component (circular)"))
    if ax is None:
        fig, axes = plt.subplots(1, len(panels), figsize=figsize)
        axes = np.atleast_1d(axes)
    else:
        axes = np.atleast_1d(ax)
    for axis, (matrix, title) in zip(axes, panels):
        s = schur_decomposition(np.asarray(matrix, dtype=np.float64))
        if s.q.shape[1] < 2:
            axis.set_title(title + " (zero)")
            axis.axis("off")
            continue
        pts = s.q[:, :2]
        axis.axhline(0, color="0.8", linewidth=0.8)
        axis.axvline(0, color="0.8", linewidth=0.8)
        axis.scatter(
            pts[:, 0],
            pts[:, 1],
            c=[plt.get_cmap("tab10")(i % 10) for i in range(len(pts))],
            s=45,
            zorder=3,
        )
        for i, (x, y) in enumerate(pts):
            label = labels[i] if labels is not None and i < len(labels) else str(i)
            axis.annotate(
                label, (x, y), xytext=(4, 4), textcoords="offset points", fontsize="small"
            )
            axis.plot([0, x], [0, y], color="0.7", linewidth=0.6, zorder=0)
        if len(pts) >= 2:
            a, b = pts[0], pts[1]
            poly = np.array([[0, 0], a, a + b, b])
            axis.fill(poly[:, 0], poly[:, 1], color="tab:orange", alpha=0.15, zorder=1)
        axis.set_aspect("equal")
        axis.set_title(title)
        axis.set_xlabel("Schur coordinate 1")
        axis.set_ylabel("Schur coordinate 2")
        axis.grid(alpha=0.2)
    return axes if len(axes) > 1 else axes[0]


def plot_melo_geometry(
    c_matrix: Any,
    names: Sequence[str] | None = None,
    *,
    ax: Any = None,
    figsize: tuple[float, float] = (6, 6),
    annotate_area: tuple[int, int] = (0, 1),
    **kwargs: Any,
) -> Any:
    """Plot player C-vectors in the first 2-D block (``k >= 1``).

    Each arrow is one player's ``(c_1, c_2)`` pair; the shaded parallelogram
    highlights the signed area ``c_i Omega c_j`` for two players.
    """
    from matplotlib.patches import Polygon

    C = np.asarray(c_matrix, dtype=np.float64)
    if C.ndim != 2 or C.shape[1] < 2:
        raise ValueError("c_matrix must have shape (n_players, >=2)")
    n = C.shape[0]
    names = list(names) if names is not None else [str(i) for i in range(n)]
    ax = _axes(ax, figsize=figsize)
    plt = _plt()
    cmap = plt.get_cmap("tab10")
    vectors = C[:, :2]
    for i in range(n):
        ax.annotate(
            "",
            xy=vectors[i],
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color=cmap(i % 10), lw=1.6, shrinkA=0, shrinkB=0),
            zorder=3,
        )
        ax.text(
            vectors[i, 0] * 1.06,
            vectors[i, 1] * 1.06,
            names[i],
            fontsize="small",
            color=cmap(i % 10),
            ha="center",
            va="center",
        )
    i, j = annotate_area
    if 0 <= i < n and 0 <= j < n and i != j:
        a, b = vectors[i], vectors[j]
        ax.add_patch(
            Polygon(
                [[0, 0], a, a + b, b],
                closed=True,
                facecolor="gold",
                alpha=0.2,
                edgecolor="goldenrod",
                linestyle="--",
            )
        )
        area = float(a[0] * b[1] - a[1] * b[0])
        ax.set_title(f"mELO geometry: c_i Ω c_j = {area:.1f}")
    else:
        ax.set_title("mELO geometry")
    ax.axhline(0, color="0.8", linewidth=0.8)
    ax.axvline(0, color="0.8", linewidth=0.8)
    reach = float(np.max(np.abs(vectors))) * 1.35 if vectors.size else 1.0
    reach = max(reach, 1e-9)
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach, reach)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_xlabel("c₁")
    ax.set_ylabel("c₂")
    return ax


def plot_noise_surface(
    surface: Any,
    eta_1: Sequence[float],
    eta_2: Sequence[float],
    *,
    ax: Any = None,
    cmap: str = "viridis_r",
    title: str = "Brier score surface",
    figsize: tuple[float, float] = (7, 5),
    **kwargs: Any,
) -> Any:
    """Heatmap of Brier score over the two mELO learning rates."""
    S = np.asarray(surface, dtype=np.float64)
    e1 = np.asarray(eta_1, dtype=np.float64)
    e2 = np.asarray(eta_2, dtype=np.float64)
    if S.shape != (e1.size, e2.size):
        raise ValueError(f"surface shape {S.shape} does not match grids ({e1.size}, {e2.size})")
    ax = _axes(ax, figsize=figsize)
    # eta_2 on the y axis, eta_1 on the x axis
    image = ax.imshow(
        S.T, origin="lower", aspect="auto", cmap=cmap, extent=(e1[0], e1[-1], e2[0], e2[-1])
    )
    ax.set_xlabel("Rating learning rate (η₁)")
    ax.set_ylabel("C learning rate (η₂)")
    ax.set_title(title)
    ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Brier score")
    return ax


def plot_noise_curve(
    result: Any,
    *,
    ax: Any = None,
    figsize: tuple[float, float] = (7, 5),
    **kwargs: Any,
) -> Any:
    """Plot Brier error against noise level for each training size."""
    kappas = np.asarray(result.kappas, dtype=np.float64)
    sizes = np.asarray(result.sizes, dtype=np.int64)
    brier = np.asarray(result.brier, dtype=np.float64)
    ax = _axes(ax, figsize=figsize)
    plt = _plt()
    for j, n in enumerate(sizes):
        ax.plot(
            kappas, brier[:, j], marker="o", label=f"n = {n}", color=plt.get_cmap("tab10")(j % 10)
        )
    ax.set_xlabel("Outcome flip probability κ")
    ax.set_ylabel("Brier score against true p*")
    ax.set_title("mELO estimation error under outcome noise")
    ax.invert_xaxis()
    ax.legend(fontsize="small")
    ax.grid(alpha=0.25)
    return ax


def plot_calibration(
    outcome: Any,
    prediction: Any,
    *,
    bins: int = 10,
    strategy: str = "uniform",
    confidence_bands: bool = False,
    ax: Any = None,
    figsize: tuple[float, float] = (5, 5),
    **kwargs: Any,
) -> Any:
    """Reliability diagram with the perfect-calibration diagonal."""
    curve = calibration_curve(outcome, prediction, bins=bins, strategy=strategy)
    ax = _axes(ax, figsize=figsize)
    ax.plot([0, 1], [0, 1], color="0.5", linestyle="--", label="perfect")
    if confidence_bands:
        counts = np.maximum(curve.counts, 1.0)
        err = 1.96 * np.sqrt(curve.observed * (1.0 - curve.observed) / counts)
        ax.fill_between(
            curve.mean_predicted,
            np.clip(curve.observed - err, 0.0, 1.0),
            np.clip(curve.observed + err, 0.0, 1.0),
            color="tab:blue",
            alpha=0.2,
            label="95% band",
        )
    ax.plot(curve.mean_predicted, curve.observed, marker="o", color="tab:blue", label="model")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Calibration")
    ax.legend(fontsize="small")
    ax.grid(alpha=0.25)
    return ax


def plot_tuning(
    result: Any,
    *,
    key: str = "eta_2",
    ax: Any = None,
    figsize: tuple[float, float] = (6, 4),
    **kwargs: Any,
) -> Any:
    """Plot the best score achieved by each value of one tuned parameter."""
    sensitivity = result.sensitivity(key)
    xs = [value for value, _ in sensitivity]
    ys = [score for _, score in sensitivity]
    ax = _axes(ax, figsize=figsize)
    ax.plot(xs, ys, marker="o")
    ax.set_xlabel(key)
    ax.set_ylabel(result.metric)
    ax.set_title(f"{result.model.upper()} sensitivity to {key}")
    ax.grid(alpha=0.25)
    return ax


def plot_c_norms(
    model: MELOModel,
    *,
    ax: Any = None,
    figsize: tuple[float, float] = (10, 4),
    log_scale: bool = False,
    **kwargs: Any,
) -> Any:
    """Plot the RMS and maximum C-row norms over time.

    Useful for diagnosing C-matrix growth or verifying that ``c_decay`` /
    ``max_c_norm`` keep it under control.
    """
    if not isinstance(model, MELOModel):
        raise TypeError("plot_c_norms() needs a MELOModel")
    c_hist = model.c_history
    if c_hist is None:
        raise ValueError("model has no C history; fit with save_history=True")
    c_hist = np.asarray(c_hist, dtype=np.float64)
    norms = np.linalg.norm(c_hist, axis=2)  # (players, periods)
    max_norm = norms.max(axis=0)
    rms_norm = np.sqrt(np.mean(norms**2, axis=0))
    times = _period_values(model)
    ax = _axes(ax, figsize=figsize)
    ax.plot(times, max_norm, label="max row norm")
    ax.plot(times, rms_norm, label="RMS row norm")
    if log_scale:
        ax.set_yscale("log")
    ax.set_title("C-matrix norm over time")
    ax.set_xlabel("Time period")
    ax.set_ylabel("||c_i||₂")
    ax.legend(fontsize="small")
    ax.grid(alpha=0.25)
    return ax


def plot_learning_curve(
    model: BaseRatingModel,
    *,
    window: int | None = None,
    kind: str = "log_loss",
    ax: Any = None,
    figsize: tuple[float, float] = (10, 4),
    **kwargs: Any,
) -> Any:
    """Plot causal loss over the processed matches.

    With ``window=None`` this is the running mean from the first match; with
    an integer ``window`` it is a rolling mean of that many matches.
    """
    outcomes = model.outcomes
    predictions = model.predictions
    if outcomes.size == 0:
        raise ValueError("model has no recorded predictions")
    if kind == "brier_score":
        losses = (outcomes - predictions) ** 2
    elif kind == "log_loss":
        tol = float(np.finfo(np.float64).epsneg)
        p = np.clip(predictions, tol, 1.0 - tol)
        losses = -(outcomes * np.log(p) + (1.0 - outcomes) * np.log(1.0 - p))
    else:
        raise ValueError("kind must be 'log_loss' or 'brier_score'")
    if window is None:
        values = np.cumsum(losses) / np.arange(1, losses.size + 1)
        x = np.arange(1, losses.size + 1)
    else:
        if window < 1:
            raise ValueError("window must be positive")
        kernel = np.ones(int(window)) / float(window)
        values = np.convolve(losses, kernel, mode="valid")
        x = np.arange(int(window), losses.size + 1)
    ax = _axes(ax, figsize=figsize)
    ax.plot(x, values)
    ax.set_title(f"Causal learning curve ({kind})")
    ax.set_xlabel("Match")
    ax.set_ylabel(kind.replace("_", " "))
    ax.grid(alpha=0.25)
    return ax


def plot_model_comparison(
    comparison: Any,
    *,
    metric: str | None = None,
    ax: Any = None,
    figsize: tuple[float, float] = (8, 4),
    **kwargs: Any,
) -> Any:
    """Bar chart of a :class:`melo.tuning.ModelComparison`."""
    metric = comparison.metric if metric is None else metric
    rows = comparison.rows
    if not rows or metric not in rows[0]:
        raise ValueError(f"metric {metric!r} not found in comparison")
    labels = [str(row["model"]) for row in rows]
    values = [float(row[metric]) for row in rows]
    ax = _axes(ax, figsize=figsize)
    ax.bar(labels, values, color=_plt().get_cmap("tab10")(np.arange(len(labels)) % 10))
    ax.set_ylabel(metric.replace("_", " "))
    ax.set_title(f"Model comparison ({metric})")
    ax.grid(axis="y", alpha=0.25)
    return ax

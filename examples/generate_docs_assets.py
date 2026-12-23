"""Regenerate every figure and number used in the documentation.

Run from the repository root:

    python examples/generate_docs_assets.py

The script is deterministic (all random seeds are fixed) and writes PNGs plus
``docs/images/stats.json``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from melo import (
    estimate_c_from_data,
    evaluate,
    explain_prediction,
    fit_elo,
    fit_melo,
    fit_model,
    grid_search,
    optimize_hyperparameters,
    orthogonality_diagnostics,
    prediction_components,
)
from melo.datasets import load_afl, load_rps, load_rpsfw
from melo.plotting import (
    plot_advantage_matrix,
    plot_c_vectors,
    plot_calibration,
    plot_melo_geometry,
    plot_noise_curve,
    plot_noise_surface,
    plot_prediction_matrix,
    plot_ratings,
    plot_schur_geometry,
    plot_tuning,
)
from melo.simulation import (
    RPSFW_NAMES,
    brier_against_truth,
    brier_surface,
    noise_brier_curve,
    rpsfw_test_data,
    simulate_rpsfw,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig_or_ax, name: str) -> None:
    if isinstance(fig_or_ax, np.ndarray):
        fig_or_ax = fig_or_ax.flat[0]
    if hasattr(fig_or_ax, "figure"):
        figure = fig_or_ax.figure
    elif hasattr(fig_or_ax, "savefig"):
        figure = fig_or_ax
    else:
        figure = fig_or_ax.flat[0].figure
    figure.tight_layout()
    figure.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _decomposition_stats(model, test_df) -> dict[str, float]:
    components = prediction_components(model, test_df["home_team"], test_df["away_team"])
    return {
        "std_rating_logit": float(np.std(components["rating_logit"])),
        "std_interaction_logit": float(np.std(components["interaction_logit"])),
        "variance_share_rating": float(components["variance_share_rating"]),
    }


def main() -> None:
    stats: dict[str, object] = {}
    started = time.perf_counter()

    # ---------------------------------------------------------------- RPS
    rps = load_rps()
    elo_rps = fit_elo(rps)
    melo_rps = fit_melo(rps, k=1, seed=0)
    stats["rps"] = {
        "n": len(rps),
        "elo_log_loss": elo_rps.log_loss,
        "melo_log_loss": melo_rps.log_loss,
        "elo_ratings": {r.name: round(r.rating, 1) for r in elo_rps.leaderboard()},
        "melo_ratings": {r.name: round(r.rating, 1) for r in melo_rps.leaderboard()},
        "melo_preds_head": [round(float(v), 3) for v in melo_rps.predictions[:6]],
        "elo_preds_head": [round(float(v), 3) for v in elo_rps.predictions[:6]],
    }
    matrix = melo_rps.prediction_matrix(["PAPER", "ROCK", "SCISSORS"], decimals=3)
    stats["rps"]["prediction_matrix"] = matrix.tolist()
    stats["rps"]["advantage_matrix"] = np.round(melo_rps.advantage_matrix, 1).tolist()
    stats["rps"]["players"] = list(melo_rps.players)
    stats["rps"]["explain_paper_rock"] = explain_prediction(melo_rps, "PAPER", "ROCK")

    save(
        plot_ratings(
            elo_rps,
            title="ELO ratings: rock-paper-scissors stay close to zero",
            ylabel="Elo rating",
        ),
        "rps_elo_ratings.png",
    )
    save(
        plot_ratings(melo_rps, title="mELO (k=1) ratings: rock-paper-scissors", ylabel="Rating"),
        "rps_melo_ratings.png",
    )
    save(
        plot_prediction_matrix(matrix, ["PAPER", "ROCK", "SCISSORS"]),
        "rps_prediction_matrix.png",
    )
    save(plot_c_vectors(melo_rps, ncols=3), "rps_melo_c_vectors.png")

    # -------------------------------------------------------------- RPSFW
    rpsfw = load_rpsfw()
    m1 = fit_melo(rpsfw, k=1, seed=0, save_history=True)
    m2 = fit_melo(rpsfw, k=2, seed=0, save_history=True)
    names_fw = ["FIRE", "PAPER", "ROCK", "SCISSORS", "WATER"]
    matrix2 = m2.prediction_matrix(names_fw, decimals=3)
    stats["rpsfw"] = {
        "n": len(rpsfw),
        "k1_log_loss": m1.log_loss,
        "k2_log_loss": m2.log_loss,
        "k2_matrix": matrix2.tolist(),
        "names": names_fw,
        "k2_advantage": np.round(m2.advantage_submatrix(names_fw), 1).tolist(),
    }
    save(
        plot_ratings(
            m2,
            title="mELO (k=2) ratings: rock-paper-scissors-fire-water",
            ylabel="Rating",
        ),
        "rpsfw_k2_ratings.png",
    )
    save(plot_c_vectors(m2, players=names_fw, ncols=3), "rpsfw_k2_c_vectors.png")
    save(plot_c_vectors(m1, players=names_fw, ncols=3), "rpsfw_k1_c_vectors.png")
    save(plot_advantage_matrix(m2, players=names_fw), "rpsfw_k2_adv_heatmap.png")
    save(plot_prediction_matrix(matrix2, names_fw), "rpsfw_k2_prediction_matrix.png")
    save(
        plot_melo_geometry(
            m2.c_matrix,
            names_fw,
            annotate_area=(names_fw.index("FIRE"), names_fw.index("WATER")),
        ),
        "melo_geometry.png",
    )
    # ------------------------------------------------ geometry of Schur/Hodge
    T = np.array(
        [
            [0.0, 1.0, 2.0, 3.0],
            [-1.0, 0.0, 1.0, 2.0],
            [-2.0, -1.0, 0.0, 1.0],
            [-3.0, -2.0, -1.0, 0.0],
        ],
    )
    C = np.array(
        [
            [0.0, 1.0, 0.0, -1.0],
            [-1.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 1.0],
            [1.0, 0.0, -1.0, 0.0],
        ],
    )
    save(plot_schur_geometry(T, C, labels=["A", "B", "C", "D"]), "schur_geometry.png")

    # ------------------------------------------ C initialisation convergence
    sizes = [20, 40, 80, 120, 200, 375]
    rpsfw_names = list(RPSFW_NAMES)

    def init_curve(data, test, *, eta_1: float, eta_2: float, seeds=(0, 1, 2, 3, 4)):
        random_curve, schur_curve = [], []
        for n in sizes:
            prefix = data.iloc[:n].reset_index(drop=True)
            random_scores = []
            for seed in seeds:
                model = fit_model(prefix, model="melo", k=2, eta_1=eta_1, eta_2=eta_2, seed=seed)
                random_scores.append(brier_against_truth(model, test))
            random_curve.append(float(np.mean(random_scores)))
            init = estimate_c_from_data(prefix, k=2, players=rpsfw_names)
            warm = fit_model(
                prefix,
                model="melo",
                k=2,
                eta_1=eta_1,
                eta_2=eta_2,
                seed=0,
                initial_ratings=init.to_records(),
                initial_c_matrix=init.c_matrix,
            )
            schur_curve.append(brier_against_truth(warm, test))
        return random_curve, schur_curve

    clean_random, clean_schur = init_curve(
        rpsfw, rpsfw_test_data(0.0, as_frame=False), eta_1=16.0, eta_2=1.0
    )
    noisy_data = simulate_rpsfw(375, 0.10, seed=231)
    noisy_random, noisy_schur = init_curve(
        noisy_data, rpsfw_test_data(0.10, as_frame=False), eta_1=16.0, eta_2=0.25
    )
    init_full = estimate_c_from_data(rpsfw, k=2, players=rpsfw_names)
    stats["c_init"] = {
        "sizes": sizes,
        "clean_random": [round(v, 5) for v in clean_random],
        "clean_schur": [round(v, 5) for v in clean_schur],
        "noisy_random": [round(v, 5) for v in noisy_random],
        "noisy_schur": [round(v, 5) for v in noisy_schur],
        "schur_orthogonality": orthogonality_diagnostics(init_full.c_matrix, init_full.ratings),
        "schur_ratings": {
            name: round(float(v), 1) for name, v in zip(init_full.players, init_full.ratings)
        },
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for axis, random_vals, schur_vals, title in (
        (axes[0], clean_random, clean_schur, "Noiseless RPSFW (κ=0)"),
        (axes[1], noisy_random, noisy_schur, "Noisy RPSFW (κ=0.10)"),
    ):
        axis.plot(sizes, random_vals, marker="o", label="random C init (5 seeds avg)")
        axis.plot(sizes, schur_vals, marker="s", label="Hodge + Schur C init")
        axis.set_title(title)
        axis.set_xlabel("training matches used for fit/initialisation")
        axis.set_ylabel("Brier score against true p*")
        axis.grid(alpha=0.25)
        axis.legend(fontsize="small")
    save(axes[0], "c_init_convergence.png")

    # --------------------------------------------------------------- AFL
    df = load_afl()
    df = df.copy()
    df.insert(0, "match_index", np.arange(1, len(df) + 1))
    cols = ["match_index", "home_team", "away_team", "outcome"]
    warmup_df = df[df["season"] <= 2018][cols]
    val_df = df[(df["season"] >= 2019) & (df["season"] <= 2022)][cols]
    test_df = df[df["season"] >= 2023][cols]
    train_df = df[df["season"] <= 2022][cols]
    all_df = df[cols]
    n_warmup, n_val, n_test = len(warmup_df), len(val_df), len(test_df)
    eval_slice = (n_warmup, n_warmup + n_val)
    test_slice = slice(n_warmup + n_val, len(all_df))

    elo_opt = optimize_hyperparameters(
        train_df,
        model="elo",
        initial=[16.0, 100.0],
        method="L-BFGS-B",
        bounds=[(0.1, 200.0), (-100.0, 300.0)],
        evaluation=eval_slice,
        options={"maxiter": 40},
    )
    melo_opt = optimize_hyperparameters(
        train_df,
        model="melo",
        initial=[16.0, 0.2, 100.0],
        method="L-BFGS-B",
        bounds=[(0.1, 100.0), (0.01, 2.0), (40.0, 120.0)],
        base_params={"k": 1, "seed": 1337},
        evaluation=eval_slice,
        options={"maxiter": 40},
    )
    melo_k2_opt = optimize_hyperparameters(
        train_df,
        model="melo",
        initial=[16.0, 0.05, 100.0],
        method="L-BFGS-B",
        bounds=[(0.1, 100.0), (0.01, 2.0), (40.0, 120.0)],
        base_params={"k": 2, "seed": 1337},
        evaluation=eval_slice,
        options={"maxiter": 40},
    )
    elo_full = fit_model(
        all_df,
        model="elo",
        eta=elo_opt.params["eta"],
        player1_advantage=elo_opt.params["player1_advantage"],
    )
    melo_full = fit_model(
        all_df,
        model="melo",
        k=1,
        eta_1=melo_opt.params["eta_1"],
        eta_2=melo_opt.params["eta_2"],
        player1_advantage=melo_opt.params["player1_advantage"],
        seed=1337,
    )
    melo_k2_full = fit_model(
        all_df,
        model="melo",
        k=2,
        eta_1=melo_k2_opt.params["eta_1"],
        eta_2=melo_k2_opt.params["eta_2"],
        player1_advantage=melo_k2_opt.params["player1_advantage"],
        seed=1337,
    )
    melo_k2_default = fit_model(all_df, model="melo", k=2)
    melo_k2_warm = fit_model(
        all_df,
        model="melo",
        k=2,
        eta_1=melo_k2_opt.params["eta_1"],
        eta_2=melo_k2_opt.params["eta_2"],
        player1_advantage=melo_k2_opt.params["player1_advantage"],
        seed=1337,
        initial_c_matrix=estimate_c_from_data(train_df, k=2).c_matrix,
        initial_ratings=estimate_c_from_data(train_df, k=2).to_records(),
    )
    elo_default = fit_model(all_df, model="elo")
    melo_default = fit_model(all_df, model="melo", k=1)
    elo_test = evaluate(elo_full.outcomes[test_slice], elo_full.predictions[test_slice])
    melo_test = evaluate(melo_full.outcomes[test_slice], melo_full.predictions[test_slice])
    stats["afl"] = {
        "rows": len(df),
        "n_warmup": n_warmup,
        "n_validation": n_val,
        "n_test": n_test,
        "elo_opt": {"params": elo_opt.params, "train_log_loss": elo_opt.score},
        "melo_opt": {"params": melo_opt.params, "train_log_loss": melo_opt.score},
        "elo_test": elo_test,
        "melo_test": melo_test,
        "elo_default_test_log_loss": float(
            evaluate(elo_default.outcomes[test_slice], elo_default.predictions[test_slice])[
                "log_loss"
            ]
        ),
        "melo_default_test_log_loss": float(
            evaluate(melo_default.outcomes[test_slice], melo_default.predictions[test_slice])[
                "log_loss"
            ]
        ),
        "melo_k2_opt": {"params": melo_k2_opt.params, "train_log_loss": melo_k2_opt.score},
        "melo_k2_test": evaluate(
            melo_k2_full.outcomes[test_slice], melo_k2_full.predictions[test_slice]
        ),
        "melo_k2_default_test_log_loss": float(
            evaluate(melo_k2_default.outcomes[test_slice], melo_k2_default.predictions[test_slice])[
                "log_loss"
            ]
        ),
        "melo_k2_train_init_test": evaluate(
            melo_k2_warm.outcomes[test_slice], melo_k2_warm.predictions[test_slice]
        ),
        "advantage_rms": {
            "melo_k1": float(np.sqrt(np.mean(melo_full.advantage_matrix**2))),
            "melo_k2": float(np.sqrt(np.mean(melo_k2_full.advantage_matrix**2))),
        },
        "prediction_decomposition": {
            "elo": _decomposition_stats(elo_full, test_df),
            "melo_k1": _decomposition_stats(melo_full, test_df),
            "melo_k2": _decomposition_stats(melo_k2_full, test_df),
        },
        "final_rating_std": {
            "elo": float(np.std(elo_full._rating[elo_full._games > 0])),
            "melo_k1": float(np.std(melo_full._rating[melo_full._games > 0])),
            "melo_k2": float(np.std(melo_k2_full._rating[melo_k2_full._games > 0])),
        },
        "top8_range": {
            "elo": float(
                elo_full.leaderboard(top=8)[0].rating - elo_full.leaderboard(top=8)[-1].rating
            ),
            "melo_k1": float(
                melo_full.leaderboard(top=8)[0].rating - melo_full.leaderboard(top=8)[-1].rating
            ),
            "melo_k2": float(
                melo_k2_full.leaderboard(top=8)[0].rating
                - melo_k2_full.leaderboard(top=8)[-1].rating
            ),
        },
    }

    elo_hist = fit_elo(
        all_df,
        eta=elo_opt.params["eta"],
        player1_advantage=elo_opt.params["player1_advantage"],
        save_history=True,
    )
    melo_hist = fit_melo(
        all_df,
        k=1,
        eta_1=melo_opt.params["eta_1"],
        eta_2=melo_opt.params["eta_2"],
        player1_advantage=melo_opt.params["player1_advantage"],
        seed=1337,
        save_history=True,
    )
    cutoffs = [n_warmup, n_warmup + n_val]
    save(
        plot_ratings(
            elo_hist,
            top=8,
            cutoff_lines=cutoffs,
            title="Elo ratings on AFL data (lines: validation / test splits)",
            ylabel="Elo rating",
        ),
        "afl_elo_ratings.png",
    )
    save(
        plot_ratings(
            melo_hist,
            top=8,
            cutoff_lines=cutoffs,
            title="mELO (k=1) ratings on AFL data",
            ylabel="Rating",
        ),
        "afl_melo_ratings.png",
    )
    save(plot_advantage_matrix(melo_hist), "afl_adv_heatmap.png")
    save(plot_c_vectors(melo_hist, ncols=6), "afl_c_vectors.png")
    save(plot_advantage_matrix(melo_k2_full), "afl_k2_adv_heatmap.png")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    model_names = ["Elo", "mELO k=1", "mELO k=2"]
    test_logloss = [
        elo_test["log_loss"],
        melo_test["log_loss"],
        float(
            evaluate(melo_k2_full.outcomes[test_slice], melo_k2_full.predictions[test_slice])[
                "log_loss"
            ]
        ),
    ]
    test_accuracy = [
        elo_test["accuracy"],
        melo_test["accuracy"],
        float(
            evaluate(melo_k2_full.outcomes[test_slice], melo_k2_full.predictions[test_slice])[
                "accuracy"
            ]
        ),
    ]
    axes[0].bar(model_names, test_logloss, color=["tab:gray", "tab:blue", "tab:orange"])
    axes[0].set_ylabel("test log-loss")
    axes[0].set_title("AFL test log-loss (lower is better)")
    axes[1].bar(model_names, test_accuracy, color=["tab:gray", "tab:blue", "tab:orange"])
    axes[1].set_ylabel("test accuracy")
    axes[1].set_title("AFL test accuracy")
    save(axes[0], "afl_model_comparison.png")
    save(
        plot_calibration(elo_full.outcomes[test_slice], elo_full.predictions[test_slice], bins=8),
        "afl_elo_calibration.png",
    )
    save(
        plot_calibration(melo_full.outcomes[test_slice], melo_full.predictions[test_slice], bins=8),
        "afl_melo_calibration.png",
    )

    # rating convergence / prediction-signal decomposition
    def _active_rating_std(history) -> np.ndarray:
        out = np.full(history.shape[1], np.nan, dtype=np.float64)
        for idx in range(history.shape[1]):
            active = history[:, idx, 1] > 0
            if np.any(active):
                out[idx] = float(np.std(history[active, idx, 0]))
        return out

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    model_order = ["elo", "melo_k1", "melo_k2"]
    labels = ["Elo", "mELO k=1", "mELO k=2"]
    rating_share = [
        stats["afl"]["prediction_decomposition"][key]["variance_share_rating"]
        for key in model_order
    ]
    interaction_share = [1.0 - share for share in rating_share]
    axes[0].bar(labels, rating_share, label="rating term")
    axes[0].bar(labels, interaction_share, bottom=rating_share, label="C interaction")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("share of test logit variance")
    axes[0].set_title("Prediction signal: rating vs C")
    axes[0].legend(fontsize="small")
    periods = elo_hist.periods
    axes[1].plot(periods, _active_rating_std(elo_hist.rating_history), label="Elo")
    axes[1].plot(periods, _active_rating_std(melo_hist.rating_history), label="mELO k=1")
    for pos in cutoffs:
        axes[1].axvline(pos, color="0.4", linestyle="--", linewidth=1)
    axes[1].set_xlabel("match index")
    axes[1].set_ylabel("rating std (active teams)")
    axes[1].set_title("Rating dispersion on AFL data")
    axes[1].legend(fontsize="small")
    axes[1].grid(alpha=0.25)
    save(axes[0], "afl_signal_decomposition.png")

    # ------------------------------------------------------ tuning sensitivity
    tune = grid_search(
        train_df,
        {"eta_2": [0.02, 0.05, 0.1, 0.25, 0.5, 0.8]},
        model="melo",
        base_params={
            "k": 1,
            "eta_1": melo_opt.params["eta_1"],
            "player1_advantage": melo_opt.params["player1_advantage"],
            "seed": 1337,
        },
        evaluation=eval_slice,
    )
    stats["afl"]["eta2_sensitivity"] = [
        (value, score) for value, score in tune.sensitivity("eta_2")
    ]
    save(plot_tuning(tune, key="eta_2"), "afl_tuning_sensitivity.png")
    tune_k2 = grid_search(
        train_df,
        {"eta_2": [0.02, 0.05, 0.1, 0.25, 0.5, 0.8]},
        model="melo",
        base_params={
            "k": 2,
            "eta_1": melo_k2_opt.params["eta_1"],
            "player1_advantage": melo_k2_opt.params["player1_advantage"],
            "seed": 1337,
        },
        evaluation=eval_slice,
    )
    stats["afl"]["k2_eta2_sensitivity"] = [
        (value, score) for value, score in tune_k2.sensitivity("eta_2")
    ]

    # ------------------------------------------------------------- noise
    eta_1_grid = np.linspace(5.0, 35.0, 12)
    eta_2_grid = np.linspace(0.02, 0.8, 12)
    for kappa in (0.05, 0.20):
        data = simulate_rpsfw(1000, kappa, seed=231, as_frame=False)
        test = rpsfw_test_data(kappa, as_frame=False)
        S = brier_surface(data, test, eta_1_grid, eta_2_grid, k=2, seed=0)
        best = np.unravel_index(int(np.argmin(S)), S.shape)
        save(
            plot_noise_surface(
                S, eta_1_grid, eta_2_grid, title=f"Brier score against true p*: κ={kappa}, n=1000"
            ),
            f"noise_surface_k{int(kappa * 100):03d}.png",
        )
        if kappa == 0.05:
            stats["noise_surfaces"] = {
                "eta_1": eta_1_grid.tolist(),
                "eta_2": eta_2_grid.tolist(),
                "kappa_0.05_min": {
                    "brier": float(S.min()),
                    "eta_1": float(eta_1_grid[best[0]]),
                    "eta_2": float(eta_2_grid[best[1]]),
                },
            }
    curve = noise_brier_curve(
        [0.01, 0.05, 0.10, 0.20, 0.30, 0.40],
        [250, 500, 1000, 2000],
        k=2,
        eta_1=16.0,
        eta_2=0.25,
        replications=3,
        seed=231,
    )
    stats["noise_curve"] = {
        "kappas": curve.kappas.tolist(),
        "sizes": curve.sizes.tolist(),
        "brier": curve.brier.round(4).tolist(),
    }
    save(plot_noise_curve(curve), "noise_brier_curve.png")

    stats["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2, default=str))
    print(json.dumps(stats, indent=2, default=str))
    print(f"Wrote figures to {OUT} in {stats['elapsed_seconds']}s")


if __name__ == "__main__":
    main()

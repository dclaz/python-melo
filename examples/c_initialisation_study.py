"""Compare random and Hodge+Schur C initialisation on RPSFW."""

from __future__ import annotations

import numpy as np

from melo import brier_against_truth, estimate_c_from_data, fit_melo, fit_model
from melo.datasets import load_rpsfw
from melo.simulation import RPSFW_NAMES, rpsfw_test_data, simulate_rpsfw

SIZES = [20, 40, 80, 120, 200, 375]
NAMES = list(RPSFW_NAMES)


def run_curve(data, test, *, eta_1: float, eta_2: float) -> tuple[list[float], list[float]]:
    random_curve, schur_curve = [], []
    for n in SIZES:
        prefix = data.iloc[:n].reset_index(drop=True)
        random_scores = [
            brier_against_truth(
                fit_model(prefix, model="melo", k=2, eta_1=eta_1, eta_2=eta_2, seed=seed),
                test,
            )
            for seed in range(5)
        ]
        random_curve.append(float(np.mean(random_scores)))
        init = estimate_c_from_data(prefix, k=2, players=NAMES)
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


def main() -> None:
    clean = load_rpsfw()
    clean_random, clean_schur = run_curve(
        clean, rpsfw_test_data(0.0, as_frame=False), eta_1=16.0, eta_2=1.0
    )
    noisy = simulate_rpsfw(375, 0.10, seed=231)
    noisy_random, noisy_schur = run_curve(
        noisy, rpsfw_test_data(0.10, as_frame=False), eta_1=16.0, eta_2=0.25
    )
    print(
        f"{'n':>5s} {'clean rand':>11s} {'clean Schur':>12s} "
        f"{'noisy rand':>11s} {'noisy Schur':>12s}"
    )
    for i, n in enumerate(SIZES):
        print(
            f"{n:5d} {clean_random[i]:11.5f} {clean_schur[i]:12.5f} "
            f"{noisy_random[i]:11.5f} {noisy_schur[i]:12.5f}"
        )
    init = estimate_c_from_data(clean, k=2, players=NAMES)
    warm = fit_melo(clean, k=2, initial_c_matrix=init.c_matrix, initial_ratings=init.to_records())
    print("\nFull-data warm start log-loss:", round(float(warm.log_loss), 5))

    # Isolate C-only, ratings-only and combined initialisation.
    for label, data, test, eta_2 in (
        ("clean", clean, rpsfw_test_data(0.0, as_frame=False), 1.0),
        ("noisy", noisy, rpsfw_test_data(0.10, as_frame=False), 0.25),
    ):
        print(f"\nInitialisation breakdown ({label})")
        print(f"{'n':>5s} {'random':>9s} {'C only':>9s} {'ratings':>9s} {'both':>9s}")
        for n in (40, 80, 120):
            prefix = data.iloc[:n].reset_index(drop=True)
            init = estimate_c_from_data(prefix, k=2, players=NAMES)
            random_vals = [
                brier_against_truth(
                    fit_model(prefix, model="melo", k=2, eta_1=16.0, eta_2=eta_2, seed=s),
                    test,
                )
                for s in range(5)
            ]
            c_only = brier_against_truth(
                fit_model(
                    prefix,
                    model="melo",
                    k=2,
                    eta_1=16.0,
                    eta_2=eta_2,
                    seed=0,
                    initial_c_matrix=init.c_matrix,
                ),
                test,
            )
            r_only = brier_against_truth(
                fit_model(
                    prefix,
                    model="melo",
                    k=2,
                    eta_1=16.0,
                    eta_2=eta_2,
                    seed=0,
                    initial_ratings=init.to_records(),
                ),
                test,
            )
            both = brier_against_truth(
                fit_model(
                    prefix,
                    model="melo",
                    k=2,
                    eta_1=16.0,
                    eta_2=eta_2,
                    seed=0,
                    initial_c_matrix=init.c_matrix,
                    initial_ratings=init.to_records(),
                ),
                test,
            )
            print(f"{n:5d} {np.mean(random_vals):9.5f} {c_only:9.5f} {r_only:9.5f} {both:9.5f}")


if __name__ == "__main__":
    main()

"""Run a compact version of the noise-study experiment."""

from __future__ import annotations

import numpy as np

from melo.simulation import (
    brier_against_truth,
    brier_surface,
    noise_brier_curve,
    rpsfw_test_data,
    simulate_rpsfw,
)
from melo.tuning import fit_model

data = simulate_rpsfw(1000, 0.10, seed=231, as_frame=False)
test = rpsfw_test_data(0.10, as_frame=False)
eta_1 = np.linspace(5, 35, 8)
eta_2 = np.linspace(0.02, 0.8, 8)
surface = brier_surface(data, test, eta_1, eta_2, k=2, seed=0)
best = np.unravel_index(int(np.argmin(surface)), surface.shape)
print(
    f"Brier surface {surface.shape}: min {surface.min():.4f} at "
    f"eta_1={eta_1[best[0]]:.1f}, eta_2={eta_2[best[1]]:.3f}"
)

model = fit_model(data, model="melo", k=2, eta_1=16, eta_2=0.25, seed=0)
print("Selected model Brier against truth:", round(brier_against_truth(model, test), 4))

curve = noise_brier_curve(
    [0.05, 0.10, 0.20, 0.30],
    [500, 1000],
    k=2,
    eta_1=16,
    eta_2=0.25,
    replications=2,
    seed=231,
)
print(curve.to_frame().to_string(index=False))

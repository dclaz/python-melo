"""Rock-paper-scissors-fire-water: k=1 fails, k=2 succeeds."""

from __future__ import annotations

from melo import MELOModel
from melo.datasets import load_rpsfw

rpsfw = load_rpsfw()
names = ["FIRE", "PAPER", "ROCK", "SCISSORS", "WATER"]
for k in (1, 2):
    model = MELOModel(k=k).fit(rpsfw.throw_1, rpsfw.throw_2, rpsfw.outcome, rpsfw.time_index)
    print(f"\n=== mELO k={k} (log-loss {model.log_loss:.4f}) ===")
    print(model.prediction_matrix(names, decimals=3))

model_k2 = MELOModel(k=2).fit(rpsfw.throw_1, rpsfw.throw_2, rpsfw.outcome, rpsfw.time_index)
print("\nAdvantage matrix for k=2:")
print(model_k2.advantage_submatrix(names).round(1))

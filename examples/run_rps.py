"""Rock-paper-scissors: Elo fails, mELO k=1 succeeds."""

from __future__ import annotations

from melo import EloModel, MELOModel
from melo.datasets import load_rps

rps = load_rps()
elo = EloModel().fit(rps.throw_1, rps.throw_2, rps.outcome, rps.time_index)
melo = MELOModel(k=1).fit(rps.throw_1, rps.throw_2, rps.outcome, rps.time_index, save_history=True)

print("=== Elo ===")
print(elo.leaderboard())
print("Elo predictions on the first six matches:")
head = rps.head(6)
print(elo.predict_proba(head.throw_1, head.throw_2).round(3))

print("\n=== mELO (k=1) ===")
print(melo)
print("mELO predictions on the first six matches:")
print(melo.predict_proba(head.throw_1, head.throw_2).round(3))
print("Prediction matrix:")
print(melo.prediction_matrix(["PAPER", "ROCK", "SCISSORS"], decimals=3))
print("Advantage matrix:")
print(melo.advantage_matrix.round(1))
print(f"\nTraining log-loss: Elo={elo.log_loss:.4f}, mELO={melo.log_loss:.4f}")

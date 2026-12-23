"""Compare Elo and mELO k=1/k=2 on the same AFL test window."""

from __future__ import annotations

import numpy as np

from melo import EloModel, MELOModel, compare_models
from melo.datasets import load_afl

df = load_afl(as_frame=True)
df.insert(0, "match_index", np.arange(1, len(df) + 1))
all_df = df[["match_index", "home_team", "away_team", "outcome"]]
n_test = int((df["season"] >= 2023).sum())
test_start = len(df) - n_test

models = {
    "Elo": EloModel(eta=44.49, player1_advantage=48.43).fit(data=all_df),
    "mELO k=1": MELOModel(k=1, eta_1=43.98, eta_2=0.143, player1_advantage=49.38, seed=1337).fit(
        data=all_df
    ),
    "mELO k=2": MELOModel(k=2, eta_1=44.11, eta_2=0.035, player1_advantage=49.65, seed=1337).fit(
        data=all_df
    ),
}
comparison = compare_models(models, evaluation=(test_start, len(df)), baseline="Elo")
print(comparison.to_frame().round(4).to_string(index=False))
print("\nBest model:", comparison.best_model_name)
print("mELO k=1 vs Elo DM:", comparison.diebold_mariano("mELO k=1", "Elo"))

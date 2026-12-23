"""AFL application on the bundled 2009-2026 archive.

Warm-up 2009-2018, validation 2019-2022, held-out test 2023-2026.  Elo and
mELO with k=1 and k=2 are tuned on the validation window and reported on the
held-out test window.
"""

from __future__ import annotations

import numpy as np

from melo import (
    EloModel,
    MELOModel,
    evaluate,
    optimize_hyperparameters,
    prediction_components,
)
from melo.datasets import load_afl

df = load_afl()
df.insert(0, "match_index", np.arange(1, len(df) + 1))
cols = ["match_index", "home_team", "away_team", "outcome"]
train_df = df[df["season"] <= 2022][cols]
test_df = df[df["season"] >= 2023][cols]
all_df = df[cols]
n_warmup = int((df["season"] <= 2018).sum())
n_val = int(df["season"].between(2019, 2022).sum())
n_test = int((df["season"] >= 2023).sum())
eval_slice = (n_warmup, n_warmup + n_val)
test_slice = slice(n_warmup + n_val, len(df))
print(f"matches: warm-up={n_warmup}, validation={n_val}, test={n_test}, total={len(df)}")

elo_opt = optimize_hyperparameters(
    train_df,
    model="elo",
    initial=[16.0, 100.0],
    method="L-BFGS-B",
    bounds=[(0.1, 200.0), (-100.0, 300.0)],
    evaluation=eval_slice,
)
print("Elo optimum:", elo_opt)
elo_full = EloModel(
    eta=elo_opt.params["eta"],
    player1_advantage=elo_opt.params["player1_advantage"],
).fit(data=all_df)
final_models = {"Elo": elo_full}
results = {"Elo": evaluate(elo_full.outcomes[test_slice], elo_full.predictions[test_slice])}

for k in (1, 2):
    opt = optimize_hyperparameters(
        train_df,
        model="melo",
        initial=[16.0, 0.2 if k == 1 else 0.05, 100.0],
        method="L-BFGS-B",
        bounds=[(0.1, 100.0), (0.01, 2.0), (40.0, 120.0)],
        base_params={"k": k, "seed": 1337},
        evaluation=eval_slice,
    )
    print(f"mELO k={k} optimum:", opt)
    full = MELOModel(
        k=k,
        eta_1=opt.params["eta_1"],
        eta_2=opt.params["eta_2"],
        player1_advantage=opt.params["player1_advantage"],
        seed=1337,
    ).fit(data=all_df)
    final_models[f"mELO k={k}"] = full
    results[f"mELO k={k}"] = evaluate(full.outcomes[test_slice], full.predictions[test_slice])

print("\nValidation/test log-loss and test accuracy")
for name, scores in results.items():
    print(
        f"{name:8s} test log-loss={scores['log_loss']:.4f} "
        f"test brier={scores['brier_score']:.4f} "
        f"test accuracy={scores['accuracy']:.3f}"
    )

print("\nPrediction signal decomposition on the test matches")
for name, model in final_models.items():
    comp = prediction_components(model, test_df["home_team"], test_df["away_team"])
    print(
        f"{name:8s} std(rating logit)={comp['rating_logit'].std():.3f} "
        f"std(interaction logit)={comp['interaction_logit'].std():.3f} "
        f"rating variance share={comp['variance_share_rating']:.3f}"
    )

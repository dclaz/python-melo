# Application of mELO ratings to AFL matches

This page applies Elo and mELO to the bundled AFL archive: 3,533 matches
between 18 teams from 2009-06-19 through 2026-08-02.  The dataset includes
venues, scores, margins, seasons, rounds and finals.

**Stationarity matters.**  If teams' true abilities change quickly relative to
the amount of data, statistical methods will struggle to estimate them.  AFL
also has noisy outcomes and many different matchups, so this is a deliberately
hard test for the C matrix.

## Method

We use a chronological three-way split:

* **Warm-up**: 2009–2018 (1,922 matches) — the model builds ratings and C.
* **Validation**: 2019–2022 (783 matches) — hyperparameters are tuned here.
* **Test**: 2023–2026 (828 matches) — scored once with the winning
  configuration.

Outcomes are `{0, 0.5, 1}` for away win, draw and home win.  Performance is
measured by log-loss (binary cross-entropy)

$$
\mathcal L(\Theta) = -\frac{1}{n}\sum_i
\left[y_i \log p_i + (1-y_i)\log(1-p_i)\right],
$$

and by classification accuracy.  All predictions are causal: each match is
predicted from the state before its result is folded in, so fitting a causal
model on the full archive and scoring the 2023–2026 slice is a genuine
out-of-sample back-test.

## The data

```python
from melo.datasets import load_afl

afl = load_afl()
print(len(afl), afl["date"].min().date(), afl["date"].max().date())
# 3533 2009-06-19 2026-08-02
print(afl[["season", "round", "home_team", "away_team", "venue", "outcome"]].head(3))
```

The numpy-backed archive (`load_afl(as_frame=False)`) also exposes
`date_time`, `home_score`, `away_score`, `margin`, `final` and `round_label`.

## Fitting and tuning the models

Elo optimises `(eta, player1_advantage)`; mELO with `k=1` and `k=2` optimises
`(eta_1, eta_2, player1_advantage)` with the C matrix seeded for reproducibility.
The package's `optimize_hyperparameters` wraps `scipy.optimize.minimize` and
evaluates each candidate causally on the validation slice.

```python
import numpy as np
from melo import EloModel, MELOModel, evaluate, optimize_hyperparameters
from melo.datasets import load_afl

df = load_afl()
df.insert(0, "match_index", np.arange(1, len(df) + 1))
cols = ["match_index", "home_team", "away_team", "outcome"]
train_df = df[df["season"] <= 2022][cols]
all_df = df[cols]
n_warmup = int((df["season"] <= 2018).sum())
n_val = int(df["season"].between(2019, 2022).sum())
n_test = int((df["season"] >= 2023).sum())
eval_slice = (n_warmup, n_warmup + n_val)
test_slice = slice(n_warmup + n_val, len(df))

elo_opt = optimize_hyperparameters(
    train_df, model="elo", initial=[16.0, 100.0], method="L-BFGS-B",
    bounds=[(0.1, 200.0), (-100.0, 300.0)], evaluation=eval_slice,
)
melo_opts = {
    k: optimize_hyperparameters(
        train_df, model="melo", initial=[16.0, 0.2 if k == 1 else 0.05, 100.0],
        method="L-BFGS-B", bounds=[(0.1, 100.0), (0.01, 2.0), (40.0, 120.0)],
        base_params={"k": k, "seed": 1337}, evaluation=eval_slice,
    )
    for k in (1, 2)
}
```

Tuning takes a few seconds on these splits.  Results:

| Model | Hyperparameters | Validation log-loss |
| --- | --- | ---: |
| Elo | `eta=44.49`, `player1_advantage=48.43` | **0.6391** |
| mELO (`k=1`) | `eta_1=43.98`, `eta_2=0.143`, `player1_advantage=49.38` | 0.6410 |
| mELO (`k=2`) | `eta_1=44.11`, `eta_2=0.035`, `player1_advantage=49.65` | 0.6406 |

Refit on the whole archive and score the held-out 2023–2026 matches:

```python
elo_full = EloModel(
    eta=elo_opt.params["eta"],
    player1_advantage=elo_opt.params["player1_advantage"],
).fit(data=all_df)
melo_full = {
    k: MELOModel(
        k=k,
        eta_1=melo_opts[k].params["eta_1"],
        eta_2=melo_opts[k].params["eta_2"],
        player1_advantage=melo_opts[k].params["player1_advantage"],
        seed=1337,
    ).fit(data=all_df)
    for k in (1, 2)
}
evaluate(elo_full.outcomes[test_slice], elo_full.predictions[test_slice])
evaluate(melo_full[1].outcomes[test_slice], melo_full[1].predictions[test_slice])
evaluate(melo_full[2].outcomes[test_slice], melo_full[2].predictions[test_slice])
```

| Model | Test log-loss | Test accuracy |
| --- | ---: | ---: |
| Elo (tuned) | 0.5809 | **68.4%** |
| mELO `k=1` (tuned) | **0.5779** | 67.9% |
| mELO `k=2` (tuned) | 0.5879 | 67.3% |
| Elo (paper defaults) | 0.6116 | — |
| mELO `k=1` (paper defaults) | 0.7591 | — |
| mELO `k=2` (paper defaults) | 19.19 | — |

Three observations:

* The tuned `k=1` model is essentially tied with tuned Elo: slightly better
  test log-loss and slightly lower accuracy.  On this noisy archive the
  complexity of C does not buy a large forecasting gain.
* Increasing to `k=2` improves validation log-loss only marginally (0.6406 vs
  0.6410) and **worsens** held-out test performance (log-loss 0.5879,
  accuracy 67.3%).  The optimiser drives `eta_2` down to 0.035, effectively
  switching most of C off — extra capacity is not supported by the data.
* The paper defaults (`eta_2=1`) badly overfit C: test log-loss is 0.759 for
  `k=1` and explodes to 19.19 for `k=2`.  Tuning `eta_2` (or regularising /
  initialising C) is essential.

## Increasing capacity: k=2

The same tuning and held-out protocol with `k=2` is included in
`examples/run_afl.py`.  Validation improves only marginally, while test
performance is worse than `k=1`:

<p align="center">
  <img src="images/afl_model_comparison.png" width="760" alt="AFL model comparison">
</p>

The C learning rate is pushed almost to zero by validation optimisation:

| `eta_2` (k=2) | best validation log-loss |
| ---: | ---: |
| 0.05 | 0.6408 |
| 0.02 | 0.6411 |
| 0.10 | 0.6425 |
| 0.25 | 0.6450 |
| 0.50 | 0.6673 |
| 0.80 | 0.9069 |

The tuned `k=2` advantage matrix is still larger than `k=1` (RMS 45.1 vs
26.9 rating points), but it is learned from a small `eta_2` and does not
generalise better:

<p align="center">
  <img src="images/afl_k2_adv_heatmap.png" width="620" alt="AFL k=2 advantage matrix heatmap">
</p>

Data-driven C initialisation also does not rescue `k=2` here: the empirical
advantage matrix from the training period has rank 16 (requiring `k=8` to
represent exactly), so a `k=2` Schur truncation leaves a large residual
(`error ~ 6.1e5`).  Warm-starting from that estimate gives a test log-loss of
0.5912, still worse than `k=1` (0.5779).

The practical conclusion is to choose `k` by validation performance rather
than assuming more capacity helps.  For AFL, `k=1` with a small `eta_2` is the
better trade-off; `k=2` is appropriate for genuinely richer cyclic structure
such as rock-paper-scissors-fire-water.

## Rating histories

The vertical dashed lines mark the ends of warm-up (1,922) and validation
(2,705) matches.

<p align="center">
  <img src="images/afl_elo_ratings.png" width="700" alt="Elo ratings on AFL data">
</p>

<p align="center">
  <img src="images/afl_melo_ratings.png" width="700" alt="mELO ratings on AFL data">
</p>

The rating paths are similar; mELO's advantage matrix and C vectors are much
less stable than in rock-paper-scissors-fire-water:

<p align="center">
  <img src="images/afl_adv_heatmap.png" width="620" alt="AFL advantage matrix heatmap">
</p>

<p align="center">
  <img src="images/afl_c_vectors.png" width="820" alt="AFL C vector evolution">
</p>

## Sensitivity to the C learning rate

Holding the other tuned parameters fixed, validation log-loss is minimised
around `eta_2 ~ 0.1–0.25`:

```python
from melo import grid_search

tune = grid_search(
    train_df, {"eta_2": [0.02, 0.05, 0.1, 0.25, 0.5, 0.8]},
    model="melo",
    base_params={"k": 1, "eta_1": melo_opt.params["eta_1"],
                 "player1_advantage": melo_opt.params["player1_advantage"], "seed": 1337},
    evaluation=eval_slice,
)
tune.sensitivity("eta_2")
```

| `eta_2` | best validation log-loss |
| ---: | ---: |
| 0.10 | 0.6414 |
| 0.25 | 0.6420 |
| 0.05 | 0.6442 |
| 0.02 | 0.6505 |
| 0.50 | 0.6508 |
| 0.80 | 0.7105 |

<p align="center">
  <img src="images/afl_tuning_sensitivity.png" width="480" alt="mELO eta_2 sensitivity">
</p>

If `eta_2` is too low the model cannot learn the current regime before it
changes; if it is too high it overfits recent noise.  Even at its optimum the
C adjustment gives only a modest gain over a strong Elo baseline.

## Calibration

<p align="center">
  <img src="images/afl_elo_calibration.png" width="380" alt="Elo calibration on AFL test">
  <img src="images/afl_melo_calibration.png" width="380" alt="mELO calibration on AFL test">
</p>

## Conclusion

On the 2009–2026 AFL archive, a tuned mELO model with `k=1` and tuned Elo are
essentially tied: mELO has slightly lower test log-loss (0.5779 vs 0.5809) and
slightly lower accuracy (67.9% vs 68.4%).  Increasing to `k=2` does not help:
it slightly improves validation loss but gives worse held-out test log-loss
(0.5879) and accuracy (67.3%).  Practical lessons:

* tune `eta_2` (and `eta_1`, home advantage) on a validation window — the
  paper default `eta_2=1` is too aggressive for noisy sports outcomes (and
  diverges for `k=2`);
* choose `k` by validation performance; extra C capacity can overfit noise;
* initialise C thoughtfully, or regularise it, as investigated in
  [07_c_initialisation.md](07_c_initialisation.md).

Possible improvements on real sports data include a richer home-ground
advantage, margin-dependent outcomes, regularisation/orthogonality constraints
on C, and explicit handling of non-stationarity.

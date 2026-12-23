# C-matrix initialisation: what the paper says and what helps

A common source of instability in mELO models is how the interaction matrix
`C` is started.  This page reviews what the paper actually specifies, provides
data-driven initialisation helpers, and reports an empirical investigation.

The method and all section/appendix references below refer to the original
paper: **Balduzzi, D., Tuyls, K., Perolat, J. & Graepel, T. (2018),
*Re-evaluating Evaluation*, NeurIPS 2018 —
[arXiv:1806.02643](https://arxiv.org/abs/1806.02643)**.

## What the paper says (and does not say)

The paper introduces `C` as the low-rank Schur approximation of the cyclic
component of the pairwise logit matrix (Sect. 3.1 and Appendix F):

* It constructs `A ≈ grad(r) + C^T Ω C`, where the rows of `C` are described as
  orthogonal to each other, to `r` and to `1`, and where larger `k` gives a
  better approximation.
* It states that online updates can be computed by gradient descent "with
  orthogonality enforced" (Sect. 3.1).
* Appendix E gives the `mElo2_update(i, j, p_ij, r, c)` routine: it *receives*
  the rating vector and C matrix and returns updates.  **It does not define how
  `c` should be initialised, and it does not include an orthogonality
  enforcement step.**
* Appendix F.3 notes that the Schur decomposition is not guaranteed to be
  compatible with the Hodge decomposition and recommends first extracting the
  transitive component, then performing the Schur decomposition on the cyclic
  component `rot(A)`.

So **initialisation is not really discussed in the paper**.  The natural
principled starting point is the decomposition itself (transitive ratings from
`div(A)`, cyclic C from the Schur decomposition of `rot(A)`), but the paper
never says to use it as an online initialiser, nor how to handle finite-data
zero/one empirical probabilities (whose logits are infinite).

Random `Uniform(-10, 10)` initialisation is therefore a practical choice, not
a paper prescription.  It has three observable costs:

1. **Seed sensitivity** — early predictions and fitted C depend strongly on
   the random draw.
2. **Slow convergence** — the model must learn both ratings and C from online
   updates alone.
3. **Noisy overfitting** — with probabilistic outcomes, a large C learning
   rate (`eta_2 = 1`) can chase flipped results and make C diverge.

## Helpers

### `estimate_c_from_data`

```python
from melo import estimate_c_from_data, orthogonality_diagnostics

init = estimate_c_from_data(data, k=2)
init.players                     # sorted player names
init.ratings                     # divergence (Hodge transitive ratings)
init.c_matrix                    # n x 2k Schur factor of the cyclic component
init.error, init.required_k       # reconstruction error and required k
init.to_records()                 # list of rating records for initial_ratings=
init.c_by_player()               # mapping name -> C row
report = orthogonality_diagnostics(init.c_matrix, init.ratings)
```

The helper:

1. builds the empirical win-probability matrix (optional `smoothing` for 0/1
   counts);
2. applies the logit transform and clips to `±clip` rating points;
3. Hodge-decomposes into `div(A)` (ratings) and `rot(A)` (cyclic);
4. takes the real Schur decomposition of `rot(A)` and keeps the `k` largest
   2-D blocks as `C` (`cyclic_only=True`; pass `False` to factor all of `A`).

Use it as a warm start:

```python
from melo import MELOModel, estimate_c_from_data

init = estimate_c_from_data(data, k=2)
model = MELOModel(k=2).fit(
    data=data,
    initial_c_matrix=init.c_matrix,
    initial_ratings=init.to_records(),
)
```

For exact deterministic data, zero/one probabilities produce infinite logits;
`clip` (default 1000 rating points) bounds them and `smoothing` adds a
pseudocount to each cell, e.g. `estimate_c_from_data(data, k=2, smoothing=1.0)`.

### Orthogonality diagnostics

The paper describes the C coordinates as orthogonal to each other, to `r`, and
to `1`.  `orthogonality_diagnostics(C, ratings)` reports:

* `column_norm_min/max` — scale of each C coordinate;
* `column_offdiag_max` — largest normalised inner product between columns;
* `constant_overlap_max` — largest normalised inner product with the all-ones
  vector;
* `rating_overlap_max` — largest normalised inner product with the rating
  vector.

For the Schur initialisation on RPSFW (`k=2`):

```text
column_offdiag_max   ~9e-16   (orthogonal coordinates)
constant_overlap_max ~4e-16   (zero-mean coordinates)
rating_overlap_max   0.791    (NOT orthogonal to r)
```

The first two follow from the Schur basis.  The nonzero overlap with `r` is
interesting: although the cyclic flow `rot(A)` is orthogonal to `grad(r)` in
flow space, its low-rank factor coordinates need not be orthogonal to the
rating vector.  Projecting C to remove that overlap would change
`C Ω C'`, i.e. destroy the fitted cyclic interactions.  We therefore expose
the diagnostic rather than silently enforcing a projection that worsens the
fit.

## Regularisation: `c_decay` and `max_c_norm`

Initialisation is not the only lever.  Two optional constraints are applied
after every online C update:

- **`c_decay`**: multiplicative shrinkage of both players' C rows, e.g.
  `MELOModel(k=2, c_decay=0.05)`.
- **`max_c_norm`**: hard L2-norm ceiling on each C row, e.g.
  `MELOModel(k=2, max_c_norm=25.0)`.

On the full AFL archive with the paper-default `eta_2=1` (which drives `k=2`
C growth), `examples/regularised_c.py` shows:

| Configuration (`k=2`) | max row norm | training log-loss |
| --- | ---: | ---: |
| no regularisation | 2.4e9 | 16.27 |
| `max_c_norm=25` | 25.0 | 0.774 |
| `c_decay=0.05` | 22.3 | 0.684 |
| `eta_2=0.05` | 11.0 | 0.637 |

Use `plot_c_norms(model)` to inspect C-row norms over time and verify that the
chosen constraint keeps C bounded.

## Empirical investigation

The study in `examples/c_initialisation_study.py` (and the generated figure
`docs/images/c_init_convergence.png`) compares, for RPSFW with `k=2` and paper
defaults:

* **random**: online fit from `Uniform(-10, 10)` C (average of 5 seeds);
* **Hodge + Schur**: `estimate_c_from_data(prefix, k=2)` for both ratings and C,
  then online fit on the same prefix.

It evaluates the Brier score of the 25-pair prediction matrix against the true
probabilities `p*`.



![C initialisation convergence](images/c_init_convergence.png)



| training matches | clean random | clean Schur | noisy (κ=0.1) random | noisy Schur |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 0.1527 | **0.0618** | 0.1064 | **0.0835** |
| 40 | 0.1110 | **0.0206** | 0.0783 | **0.0432** |
| 80 | 0.0065 | **0.0000** | 0.0394 | **0.0133** |
| 120 | 0.0067 | **0.0000** | 0.0316 | 0.0168 |
| 200 | 0.00001 | **0.0000** | 0.0041 | **0.0034** |
| 375 | 0.0000 | **0.0000** | 0.0227 | 0.0200 |

The benefit is largest in the low-data regime: at 80 matches noiseless RPSFW
reaches zero Brier error with Schur initialisation versus 0.0065 for random
initialisation, and noisy data improves from 0.039 to 0.013.  At the full data
size the advantage narrows because online learning has caught up.

### Isolating C vs rating initialisation

Initialising C alone is not always better; ratings and C should be consistent.
At 40/80/120 matches on clean RPSFW:

| n | random | C only | ratings only | both |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 0.1110 | 0.1524 | 0.0680 | **0.0206** |
| 80 | 0.0065 | 0.0800 | 0.0002 | **0.0000** |
| 120 | 0.0067 | **0.0000** | 0.00006 | **0.0000** |

On noisy RPSFW (κ=0.10):

| n | random | C only | ratings only | both |
| ---: | ---: | ---: | ---: | ---: |
| 40 | 0.0783 | **0.0377** | 0.0745 | 0.0432 |
| 80 | 0.0394 | **0.0058** | 0.0634 | 0.0133 |
| 120 | 0.0316 | **0.0072** | 0.0330 | 0.0168 |

On clean data, using both Hodge ratings and Schur C is best; on noisy data,
C-only initialisation can be even better because empirical rating estimates
from noisy prefixes are noisy.  The safe default of the helper is therefore
to return both, letting the caller choose `initial_c_matrix` only or both.

## Recommendations

* **Use `estimate_c_from_data`** as a warm start when historical data is
  available, especially when data per player is limited.
* **Start from both `initial_c_matrix` and `initial_ratings`**, or C only if the ratings
  from empirical logits are noisy.
* **Keep `eta_2` modest** (small relative to `eta_1`) on noisy or
  non-stationary data; initialisation does not remove the need for tuning.
* **Inspect `orthogonality_diagnostics`** if you care about the paper's
  orthogonality description; do not blindly project C, which would alter the
  learned advantage matrix.
* **Handle 0/1 probabilities** explicitly with `smoothing` or `clip` before
  taking logits.

## References

* Balduzzi, D., Tuyls, K., Perolat, J. & Graepel, T. (2018).
  *Re-evaluating Evaluation.* Advances in Neural Information Processing Systems
  31 (NeurIPS 2018). [arXiv:1806.02643](https://arxiv.org/abs/1806.02643).
  <https://arxiv.org/abs/1806.02643>

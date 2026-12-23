# Performance and profiling

mELO is an online algorithm: every match updates the state before the next
match is predicted.  The implementation is therefore built around a very fast
per-match scalar loop, with numpy used for vectorised prediction, metrics,
history construction and bulk data handling.

All numbers below were measured on WSL2 x86_64, CPython 3.13.14, numpy 2.5,
pandas 3.1, SciPy 1.18, single process.  Run them yourself with:

```bash
python benchmarks/benchmark.py
python benchmarks/profile_core.py
```

## Algorithmic choices

A naive formulation computes the full `P x P` interaction matrix `C Omega C'`
on every time step, then indexes the two entries needed for each match.  That
is `O(P^2 k)` work per match.  Three observations drove the Python design:

1. **Only the matched pair is needed during fitting.**  For a match between
   `i` and `j`, the interaction `c_i Omega c_j'` is a sum over `k` blocks,
   `O(k)` work — independent of the number of players.  The full
   `C Omega C'` is computed only when the user calls `advantage_matrix`,
   `model.advantage_matrix` or `model.prediction_matrix`, where it is a
   single BLAS call.
2. **Python lists beat tiny numpy arrays inside the scalar loop.**  The loop
   converts state to Python lists, performs plain float arithmetic and
   `math.exp`, then writes the arrays back once.  Per-match numpy scalar
   indexing is several times slower at these sizes.
3. **Prediction is vectorised over matches.**  `predict` builds arrays of
   player ratings and C rows for all queries and computes the logits,
   interactions and sum in one vectorised expression; `predict_win` handles
   pairwise or multi-way games without a loop over matches.

History handling is tuned too: C snapshots are stored as cheap list copies
during the fit and converted to the final `(players, times, 2k)` array in one
`np.asarray` call, instead of allocating a tiny array on every time period.

## Benchmarks

AFL archive (3,533 matches, 18 teams):

| Workload | ms/run | µs/match |
| --- | ---: | ---: |
| Elo, no history | 5.8 | 1.7 |
| Elo, with history | 16.5 | 4.7 |
| mELO `k=1`, no history | 7.9 | 2.2 |
| mELO `k=1`, with history | 22.7 | 6.4 |
| mELO `k=2`, no history | 5.8 | 1.7 |
| mELO `k=2`, with history | 24.9 | 7.0 |

Synthetic stream, 50 players, 97,996 matches:

| Workload | ms/run | µs/match |
| --- | ---: | ---: |
| Elo | 113 | 1.15 |
| mELO `k=1` | 201 | 2.05 |
| mELO `k=2` | 226 | 2.31 |
| mELO `k=4` | 368 | 3.75 |

The AFL hyperparameter optimisation in [02_afl.md](02_afl.md) (two continuous
optimisations over 2,705 matches and several dozen fits) takes roughly a
second, and the complete documentation asset script — AFL tuning, the
C-initialisation convergence study, 12×12 Brier surfaces and 25 figures —
takes about 10 seconds.

## Profile of the hot path

`benchmarks/profile_core.py` runs 20 fits of mELO `k=1` with history on the
AFL archive.  Sorted by cumulative time:

```text
       221,121 function calls in 0.610 seconds

   ncalls  tottime  percall  cumtime  percall  function
       20    0.001    0.000    0.610    0.030  melo.api.fit_melo
       20    0.014    0.001    0.598    0.030  melo.models.fit
       20    0.451    0.023    0.581    0.029  melo.models._process_table (MELOModel)
      160    0.060    0.000    0.060    0.000  numpy.asarray
       20    0.016    0.001    0.028    0.001  melo.models._prepare_table
   70,660    0.017    0.000    0.017    0.000  list.copy          (C snapshots)
       20    0.001    0.000    0.011    0.001  MELOModel.__init__
   71,531    0.009    0.000    0.009    0.000  list.append
   70,660    0.008    0.000    0.008    0.000  math.exp
```

Interpretation:

* **~74% is the scalar online update loop** (`_process_table` self time).
  This is the irreducible sequential dependency: the next prediction depends
  on the entire previous state.  It includes the signed-area dot product,
  sigmoid, rating update, C update, counters and period bookkeeping.
* **~10% is the one-shot conversion of history snapshots** to the final numpy
  array at the end of the fit.
* **~5% is input preparation** (`_prepare_table`: sorting by time, mapping
  names to integer ids, building period boundaries).
* List copies/appends and `math.exp` are each 1–3%.

### Prediction and matrix operations

* `predict` over many queries is dominated by numpy array construction and the
  vectorised sigmoid; 100k queries take a few milliseconds.
* `advantage_matrix` for 200 players with `k=1` (`C @ Omega @ C.T`) takes
  roughly 60–130 µs depending on the run.
* `predict_win` with two teams is two dictionary lookups and one sigmoid.

## Complexity

Let `N` be matches, `P` players, `k` mELO complexity, `T` unique timestamps.

| Operation | Cost |
| --- | --- |
| Elo online fit | `O(N)` time, `O(P)` memory (+ `O(P T)` history if requested) |
| mELO online fit | `O(N k)` time, `O(P k)` memory (+ `O(P T k)` C history) |
| `predict` on `M` queries | `O(M k)` vectorised |
| `model.advantage_matrix` | `O(P^2 k)` one BLAS multiply |
| `model.prediction_matrix` on `A` agents | `O(A^2 k)` vectorised |
| `estimate_c_matrix` | `O(P^3)` dense eigendecomposition |
| `estimate_c_from_data` | logit + Hodge `O(P^2)`, Schur `O(P^3)` |

## Practical notes

* **Use `save_history=False`** for long streaming workloads and only turn it on
  when you need figures/diagnostics.  History is the main memory cost.
* **Grid search is sequential per fit**, but each fit is milliseconds; for
  large searches run independent configurations in separate processes.
* **Data-driven C initialisation costs one decomposition** and can sharply
  reduce the number of online matches needed to converge; see
  [07_c_initialisation.md](07_c_initialisation.md).
* **For >10 million matches**, the scalar loop is still only a few seconds per
  million; an optional Numba/Cython kernel could remove the remaining Python
  loop overhead if needed, while the core remains pure Python/numpy.

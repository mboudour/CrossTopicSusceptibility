# Code for "Cross-topic susceptibility in multiplex bounded-confidence models"

All figures in the paper are produced by the scripts in this folder. Raw outputs are written to `../data/`
(JSON files with a `meta` block that records software versions, solver, tolerances, seeds, and horizons)
and figures to `../figs/`.

## Requirements

Python 3.11 or later, NumPy, SciPy, Matplotlib, NetworkX. The exact versions used are recorded in the
`meta` block of every `../data/v2_*.json` file.

## Files

| File | Purpose |
|---|---|
| `ctsmodel.py` | Kernel, interaction function, dense right-hand sides, Jacobian, constants κ and G |
| `common_v2.py` | Graph generation (with the repair rule), sparse edge-list right-hand sides, settling with residual and continued-integration checks, Ashman's D |
| `v2_salience.py ER|SBM` | Salience-heterogeneity sweep (Figure: salience), 20 realizations, continuation sweeps, full-system check |
| `v2_bistability.py` | Grid-based branches of the two-person motif (superseded in the figure by the exact curves) |
| `fold_two_person.py` | Exact fold points and cusp of the two-person motif (Proposition: bifurcations of the two-person motif) → `v3_two_person_folds.json` |
| `v3_continuation.py ER 20` | Pseudo-arclength continuation in `h` of the topic-1 equilibrium branch for realization 0 (seed 1000) of the salience experiment, with up/down sweeps and their diagnostics → `v3_continuation_ER_g20.json` (about 20 minutes) |
| `v4_continuation_strict.py ER 20 0.005 r` | Strict-acceptance rerun of the continuation (audit of `v3_continuation.py`) for realization `r` (seed 1000 + r): augmented residual < 1e-12 with no fallback, refinement only from successfully corrected points, exit diagnostics, and fold coefficients `a2` (quadratic) and `b` (transversality) at every turning point → `v4_continuation_ER_g20_r{r}_ds0.005.json` |
| `v2_multistab.py ERrand|SBMpol` | Endpoint dependence on initial conditions on 200-node networks |
| `v2_zealots.py` | Fully anchored individuals with random, high-degree, and low-degree placement |
| `v2_deepdag.py` | Five-topic, two-level cascade |
| `v2_discrete.py` | Discrete-time hard-threshold analogue with stopping and freezing diagnostics |
| `exp1_traj.py` | Illustrative trajectories (seed 21; tolerances 1e-7/1e-9); the figure shows the same 50 individuals in both rows |
| `exp5_spectrum.py` | Validation of the linearization (seed 11) |
| `make_figs.py`, `make_figs_v2.py` | Figures |
| `analysis_summary.py` | Recomputes the summary statistics and tables from the saved data |
| `make_all_figs.sh` | Regenerates every figure from the data files, then runs `analysis_summary.py` |
| `run_queue.sh` | Runs all v2 experiments |

## Conventions

* Networks: undirected Erdős–Rényi `G(n, p)` with `n = 200`, `p = 0.05`, or a two-block SBM
  (`p_in = 0.09`, `p_out = 0.01`). Weights are `A_ij / mean degree`.
* Repair rule: if a sampled graph is disconnected, the first two connected components (in NetworkX order)
  are joined by one edge between uniformly random nodes of each, using the same random generator, until the
  graph is connected. The resulting ensemble is therefore a repaired ER/SBM ensemble, not an
  unconditioned one.
* Seeds: each experiment uses `numpy.random.default_rng(base + realization)`; the bases are recorded in the
  `meta` blocks (salience 1000, multistability 7, zealots 3000, deep DAG 5000, discrete 7000).
* Integration: `scipy.integrate.solve_ivp` (RK45) with `rtol = 1e-8`, `atol = 1e-10`, unless stated
  otherwise. An *endpoint* is the state after integrating to a horizon `T` and continuing for `T_extra`;
  we record the residual `max |F(x)|` and the largest change during the continuation.

## Plotting conventions

* In the right panel of the bistability figure, endpoint distances that are exactly zero are clipped at
  `1e-12` before plotting on the logarithmic axis; values below `1e-7` are at the level of numerical error.
* The left and middle panels of the bistability figure plot the exact curve `S = sigma(D)` and color it by
  the sign of `chi(D) = (1-D) g'(D) + g(D)` (stable where positive).

## Reproducing the results

There are two levels of reproduction.

1. **Figures from saved data.** `./make_all_figs.sh` regenerates the four figure files of the paper (Figures 1, 3, 4 and 5; Figure 2 is drawn in LaTeX) and the five supplementary figures (SM1–SM5) from the
   files in `../data/`. We checked this by deleting `../figs/` and rerunning the script before packaging.
2. **Numerical results from scratch.** `./run_all_experiments.sh` reruns every simulation, the exact fold
   computation for the two-person motif, the pseudo-arclength continuation (default step and a refinement
   with half the maximal step), the fold table, the strict-acceptance continuation for realizations 0, 1 and 2
   (`v4_continuation_strict.py`, roughly 10–30 minutes each; realization 1 has the longest branch), and then all
   figures. It takes several hours on one core.
3. **Summary statistics.** `python3 analysis_summary.py` recomputes, without simulating, the principal statistics
   quoted in the paper and its supplement from `../data/` (numerical-equilibrium and drifting classifications with
   threshold 1e-7, the drifting-endpoint table, normalized gaps, and the continuation table). `make_all_figs.sh`
   runs it and writes `../data/analysis_summary.txt`.

## Pseudo-arclength continuation (`v3_continuation.py`)

* Unknowns `(x, h)` with `x` the 200 topic-1 opinions; predictor along the unit tangent, Newton corrector on
  `F(x,h) = 0` plus the arclength constraint, tolerance `1e-12` in the max-norm.
* Step control: initial step `2e-3`; a step is accepted only if Newton converges, `max|Δx| < 2*ds_max`, and
  `|Δh| < ds_max`; otherwise the step is halved. After acceptance the step grows by a factor `1.2` up to
  `ds_max` (default `0.005`; refinement `0.0025`, run with `python3 v3_continuation.py ER 20 0.0025`).
* Tangent orientation: the new tangent `t` solves `[J, F_h; t_prev^T] t = (0, 1)`, so `t · t_prev > 0`.
* Fold detection: sign change of the `h`-component of the tangent between consecutive accepted points; the
  fold is located by bisection on the arclength (50 steps). For each fold we record the eigenvalue closest
  to zero, the second-smallest eigenvalue modulus (a simple-zero check), the number of positive eigenvalues
  (Morse index) at the accepted points before and after, the tangent components, and the residual.
* Stability: the Jacobian is symmetric (undirected network, uniform `S`); an accepted point is classified as
  stable when all eigenvalues of `numpy.linalg.eigvalsh(J)` are negative (no tolerance; the smallest
  eigenvalue modulus at each point is stored as `min_abs_eig`).
* Outputs: `v3_continuation_ER_g20.json` (branch with arclength `s`, folds, sweeps), `v3_continuation_ER_g20_ds0.0025.json`
  (refined branch), `v3_fold_table.csv` (one row per fold), `v3_fold_summary.json` (counts and the
  comparison between the two step sizes).

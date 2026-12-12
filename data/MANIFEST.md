# Data manifest

For every file in `data/`: the script that generated it, the base random seed, and the solver or
iteration settings. "meta" means that the file itself contains a `meta` block with software versions,
solver, tolerances, seeds and horizons. All scripts are in `../code/`.

ODE integration uses `scipy.integrate.solve_ivp` (RK45). Unless noted, the tolerances are
rtol = 1e-8 and atol = 1e-10 (`common_v2.py`). An *endpoint* is the state after integrating to T and then for a further
T_extra. A *numerical equilibrium* is an endpoint whose residual and continued-integration displacement
are both below 1e-7. The settling helper does not store the solver status flag; the endpoint
diagnostics are stored instead. In the meta blocks of `v2_zealots.json`, `v2_deepdag.json` and
`v2_discrete.json`, the field `seeds` lists the realization index r; the actual seed is `seed_base + r`
(fields `seed_base` and `seed_rule`).

| File | Script | Seeds | Settings | Own metadata |
|---|---|---|---|---|
| `exp1_a.npz`, `exp1_b.npz` | `exp1_traj.py` | 21 | RK45, rtol 1e-7, atol 1e-9 (defaults of `ctsmodel.integrate`); T = 60; arrays only | no |
| `exp5.json` | `exp5_spectrum.py` | 11 | equilibrium: rtol 1e-11, atol 1e-13, T = 3000; perturbations: rtol 1e-12, atol 1e-15 | no |
| `v2_salience_ER.json`, `v2_salience_SBM.json` | `v2_salience.py ER` / `SBM` | 1000 + r, r = 0..19 | T = 400, T_extra = 200 | meta |
| `v2_salience_*_g*_h*.npy` | `v2_salience.py` | 1000 | endpoint arrays for realization 0 | no |
| `v2_bistability.json` | `v2_bistability.py` | none (deterministic) | grid branches of the two-person motif | meta |
| `v3_two_person_folds.json` | `fold_two_person.py` | none (deterministic) | Brent root finding (xtol 1e-15 for folds, 1e-12 for the cusp); central differences, step 1e-4 (first and mixed second derivatives) and 2e-3 (third derivative) | no (derived) |
| `v2_multistab_ERrand.json`, `v2_multistab_SBMpol.json` | `v2_multistab.py` | 7 | T = 2000, T_extra = 1000 | meta |
| `v2_zealots.json` | `v2_zealots.py` | 3000 + r, r = 0..19 | T = 3000, T_extra = 1000 | meta |
| `v2_deepdag.json` | `v2_deepdag.py` | 5000 + r, r = 0..19 | T = 600, T_extra = 300 | meta |
| `v2_discrete.json` | `v2_discrete.py` | 7000 + r, r = 0..19 | synchronous iteration, stopping tolerance 1e-10, 1000 extra steps (the `solver` field in its meta block is inherited from the shared helper and does not apply) | meta |
| `v3_continuation_ER_g20.json` | `v3_continuation.py ER 20` | 1000 | pseudo-arclength, maximal step 0.005, Newton tolerance 1e-12; includes up/down sweeps | meta |
| `v3_continuation_ER_g20_ds0.0025.json` | `v3_continuation.py ER 20 0.0025` | 1000 | maximal step 0.0025 | meta |
| `v3_fold_table.csv`, `v3_fold_summary.json` | `make_fold_table.py` | — | derived from the two files above | no (derived) |
| `v4_continuation_ER_g20_r{0,1,2}_ds0.005.json` | `v4_continuation_strict.py ER 20 0.005 r` | 1000 + r | strict acceptance (augmented residual < 1e-12, at most 30 Newton updates, no fallback); refinement uses only successfully corrected points; stores exit diagnostics and fold coefficients a2 and b | meta |
| `analysis_summary.txt` | `analysis_summary.py` (run by `make_all_figs.sh`) | — | summary statistics recomputed from the files above | no (derived) |

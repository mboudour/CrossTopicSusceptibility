# Cross-topic susceptibility in multiplex bounded-confidence models

Code and data accompanying the article "Cross-topic susceptibility in multiplex bounded-confidence models" by M. Boudourides (2026).

## Contents

| Folder | What it contains |
|---|---|
| `code/` | Python scripts for every numerical result and figure (see `code/README.md`) |
| `data/` | Saved numerical outputs (JSON/NPZ/NPY/CSV); `data/MANIFEST.md` lists the generating script, seed and solver settings of every file |
| `figs/` | The figure files of the article (4) and its supplementary material (5), as PDF |

## Requirements

Python 3.11 or later with NumPy, SciPy, Matplotlib and NetworkX.

## Reproducing the results

```sh
cd code
sh make_all_figs.sh          # redraw all figures and recompute summary statistics from the saved data (about a minute)
sh run_all_experiments.sh    # rerun every computation, then redraw (several hours on one core)
```

The pseudo-arclength continuation can be rerun on its own:

```sh
cd code
python3 v3_continuation.py ER 20          # default step (about 20 minutes)
python3 v3_continuation.py ER 20 0.0025   # refined step (about 45 minutes)
python3 make_fold_table.py
python3 v4_continuation_strict.py ER 20 0.005 0   # strict audit, realization 0 (roughly 10-30 minutes)
python3 v4_continuation_strict.py ER 20 0.005 1   # realization 1 (longest branch)
python3 v4_continuation_strict.py ER 20 0.005 2   # realization 2
```

## License

Code: MIT License (see `LICENSE`). Data and figures: CC BY 4.0.

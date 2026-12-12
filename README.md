# Cross-topic susceptibility in multiplex bounded-confidence models

Code and data accompanying the article

> M. Boudourides, *Cross-topic susceptibility in multiplex bounded-confidence models*,
> submitted to *Networks and Heterogeneous Media* (2026).

## Contents

| Folder | What it contains |
|---|---|
| `code/` | Python scripts for every numerical result and figure (see `code/README.md`) |
| `data/` | Saved numerical outputs (JSON/NPZ/NPY/CSV); every JSON file has a `meta` block with software versions, solver tolerances, seeds and horizons |
| `figs/` | The figures of the article and its supplementary material (PDF) |

## Requirements

Python 3.11 or later with NumPy, SciPy, Matplotlib and NetworkX.

## Reproducing the results

```sh
cd code
sh make_all_figs.sh          # redraw all figures from the saved data (about a minute)
sh run_all_experiments.sh    # rerun every computation, then redraw (several hours on one core)
```

The pseudo-arclength continuation can be rerun on its own:

```sh
cd code
python3 v3_continuation.py ER 20          # default step (about 20 minutes)
python3 v3_continuation.py ER 20 0.0025   # refined step (about 45 minutes)
python3 make_fold_table.py
```

## License

Code: MIT License (see `LICENSE`). Data and figures: CC BY 4.0.

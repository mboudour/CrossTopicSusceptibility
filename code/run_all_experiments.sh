#!/bin/sh
# Regenerate every numerical result in the paper (all files in ../data), then all figures.
# Approximate single-core run times are given in brackets; the total is several hours.
set -e
cd "$(dirname "$0")"
python3 exp1_traj.py                         # Figure 3 data            [minutes]
python3 exp5_spectrum.py                     # Figure 7 data            [~10 min]
python3 v2_salience.py ER                    # Figure 4 (ER)            [~1 h]
python3 v2_salience.py SBM                   # Figure 4 (SBM)           [~1 h]
python3 v2_bistability.py                    # grid branches (two-person motif)
python3 fold_two_person.py                   # Proposition 5.15 numbers [seconds]
python3 v3_continuation.py ER 20             # Figure 4 right: branch + sweeps        [~20 min]
python3 v3_continuation.py ER 20 0.0025      # step-size refinement of the branch      [~45 min]
python3 make_fold_table.py
python3 v4_continuation_strict.py ER 20 0.005 0   # strict audit + fold coefficients (realization 0)
python3 v4_continuation_strict.py ER 20 0.005 1   # further realizations
python3 v4_continuation_strict.py ER 20 0.005 2                   # fold table + refinement comparison
python3 v2_multistab.py ERrand               # Figure 5 right
python3 v2_multistab.py SBMpol
python3 v2_zealots.py                        # Figure 6
python3 v2_deepdag.py                        # Figure 8
python3 v2_discrete.py                       # Figure 9
./make_all_figs.sh

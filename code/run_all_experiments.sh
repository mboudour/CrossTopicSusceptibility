#!/bin/sh
# Regenerate every numerical result in the paper (all files in ../data), then all figures and statistics.
# Approximate single-core run times are given in brackets; the total is several hours.
# Figure numbers: Fig. 1-5 are in the paper (Fig. 2 is drawn in LaTeX), Fig. SM1-SM5 in the supplement.
set -e
cd "$(dirname "$0")"
python3 exp1_traj.py                              # Fig. 3 (trajectories)                 [minutes]
python3 exp5_spectrum.py                          # Fig. SM2 (linearization)              [~10 min]
python3 v2_salience.py ER                         # Fig. 4 (salience, ER)                 [~1 h]
python3 v2_salience.py SBM                        # Fig. 4 (salience, SBM)                [~1 h]
python3 v2_bistability.py                         # grid branches of the two-person motif
python3 fold_two_person.py                        # Proposition 5.15 numbers, Fig. 5      [seconds]
python3 v3_continuation.py ER 20                  # Fig. 4 right, Fig. SM1: branch        [~20 min]
python3 v3_continuation.py ER 20 0.0025           # step-size refinement of the branch    [~45 min]
python3 make_fold_table.py                        # fold table + refinement comparison
python3 v4_continuation_strict.py ER 20 0.005 0   # strict audit + fold coefficients, r=0 [~10-30 min]
python3 v4_continuation_strict.py ER 20 0.005 1   # further realization, r=1 (longest)    [~10-30 min]
python3 v4_continuation_strict.py ER 20 0.005 2   # further realization, r=2              [~10-30 min]
python3 v2_multistab.py ERrand                    # multistability (Section 9)
python3 v2_multistab.py SBMpol
python3 v2_zealots.py                             # Fig. SM5, Table SM (drifting endpoints)
python3 v2_deepdag.py                             # Fig. SM3
python3 v2_discrete.py                            # Fig. SM4
./make_all_figs.sh

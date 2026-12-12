#!/bin/bash
cd "$(dirname "$0")"
python3 v2_salience.py ER > ../data/v2_salience_ER.log 2>&1 &
python3 v2_salience.py SBM > ../data/v2_salience_SBM.log 2>&1
wait
python3 v2_multistab.py SBMpol > ../data/v2_multistab_SBMpol.log 2>&1 &
python3 v2_multistab.py ERrand > ../data/v2_multistab_ERrand.log 2>&1
wait
python3 v2_zealots.py > ../data/v2_zealots.log 2>&1 &
python3 v2_deepdag.py > ../data/v2_deepdag.log 2>&1
python3 v2_discrete.py > ../data/v2_discrete.log 2>&1
wait
echo ALLDONE > ../data/queue.done

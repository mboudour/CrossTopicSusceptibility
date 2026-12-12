#!/bin/sh
# Regenerate every figure in the paper from the data files in ../data.
set -e
cd "$(dirname "$0")"
python3 make_figs.py
python3 make_figs_v2.py

#!/bin/sh
# Regenerate every figure from the data files in ../data, then print the summary statistics.
set -e
cd "$(dirname "$0")"
python3 make_figs.py
python3 make_figs_v2.py
python3 analysis_summary.py > ../data/analysis_summary.txt
echo "Summary statistics written to ../data/analysis_summary.txt"

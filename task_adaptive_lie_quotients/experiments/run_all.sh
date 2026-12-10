#!/usr/bin/env bash
# Runs every CPU-scale experiment in sequence (about 75 minutes on 2 CPU cores; minutes on a GPU).
# Results go to results/*.json, logs to results/logs/, figures to results/figures/.
set -e
cd "$(dirname "$0")"
mkdir -p ../results/logs
run() { echo ">>> $1"; python3 "$@" > "../results/logs/${1%.py}${2:+_${2#--}}.log" 2>&1; }
run e1_recovery.py
run e1_recovery.py --nuisance 0 --methods finite cyclic identity --name e1_recovery_no_nuisance
run e2_overlap_spectrum.py
run e2_overlap_spectrum.py --oracle
run e3_handedness.py
run e3_handedness.py --oracle
run e4_composition_bound.py
run e5_layerwise.py
run e8_posthoc.py
run e6_continuous.py
run e7_efficiency.py
python3 make_figures.py
echo "all done"

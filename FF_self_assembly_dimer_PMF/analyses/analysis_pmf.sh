#!/bin/bash
# analysis_pmf.sh -- per-iteration PMF analysis (plan_FF_dimer_PMF.md SS7.2).
#
# Invoked by opt_wet_m3.py::run_incremental_iteration_analysis with the run
# directory as $1. Env vars set by the caller: GMX_BIN, GMX_MAXBACKUP,
# FF_ANALYSIS_ITER_FILTER (the "iterN" label whose ref_traj should be
# analysed this pass).
#
# What it does: parses the run's log/ files and regenerates the overview
# figures via plot_pmf_iteration.py. A full gmx-wham independent cross-check
# per resample (plan's stated design) is future work -- see
# checks/check_estimator_exactness.py and Phase 5's own gmx-wham comparison
# for the estimator-agreement gate, which is already covered without this
# script.
set -u
RUN_DIR="$1"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${FF_PLOT_PYTHON:-python3}"

echo "analysis_pmf.sh: run_dir=$RUN_DIR iter_filter=${FF_ANALYSIS_ITER_FILTER:-<all>}"
"$PY" "$HERE/plot_pmf_iteration.py" "$RUN_DIR"

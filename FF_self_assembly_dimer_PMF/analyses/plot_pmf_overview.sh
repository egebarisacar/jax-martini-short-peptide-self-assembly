#!/bin/bash
# plot_pmf_overview.sh -- shared by run_iteration_plotting (per-iteration,
# FF_ANALYSIS_ITER_FILTER set) and run_overview_analysis (final, unset).
# Both just regenerate the same overview figures from the run's log/ files
# (plan_FF_dimer_PMF.md SS7.2); there is nothing iteration-specific to do
# differently here since plot_pmf_iteration.py always reads the full logs.
set -u
RUN_DIR="$1"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${FF_PLOT_PYTHON:-python3}"

echo "plot_pmf_overview.sh: run_dir=$RUN_DIR iter_filter=${FF_ANALYSIS_ITER_FILTER:-<final>}"
"$PY" "$HERE/plot_pmf_iteration.py" "$RUN_DIR"

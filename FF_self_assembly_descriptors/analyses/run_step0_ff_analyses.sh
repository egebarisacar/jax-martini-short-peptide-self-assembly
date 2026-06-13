#!/usr/bin/env bash

set -euo pipefail

cyan='\033[1;36m'
green='\033[1;32m'
yellow='\033[1;33m'
red='\033[1;31m'
reset='\033[0m'

log_info() {
  printf '%b%s%b %s\n' "$cyan" "[INFO]" "$reset" "$1"
}

log_ok() {
  printf '%b%s%b %s\n' "$green" "[OK]" "$reset" "$1"
}

log_warn() {
  printf '%b%s%b %s\n' "$yellow" "[WARN]" "$reset" "$1"
}

die() {
  printf '%b%s%b %s\n' "$red" "[ERROR]" "$reset" "$1" >&2
  exit 1
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STEP0_DIR="${1:-/home/go34rit/Thesis/EvalMARTINI3_ShortPeptides/simulations/FF/step0}"
RUNS="${RUNS:-1200}"
GMX_BIN="${GMX_BIN:-gmx}"
RESULTS_DIR="${RESULTS_DIR:-$SCRIPT_DIR/../analysis_results/step0}"
LAST_MICROSECOND_PS="${LAST_MICROSECOND_PS:-1000000}"

require_file() {
  [[ -f "$1" ]] || die "Required file not found: $1"
}

trajectory_end_ps() {
  local trajectory_file="$1"
  local check_output
  local end_ps

  check_output="$($GMX_BIN check -f "$trajectory_file" 2>&1)" || die "$GMX_BIN check failed for $trajectory_file"
  end_ps="$(printf '%s\n' "$check_output" | awk '/Last frame/{print $NF}' | tail -n 1)"
  [[ -n "$end_ps" ]] || die "Could not determine trajectory end time for $trajectory_file"

  python3 - "$end_ps" <<'PY'
import sys
print(int(round(float(sys.argv[1]))))
PY
}

last_microsecond_bounds() {
  local trajectory_file="$1"
  local end_ps
  local start_ps

  end_ps="$(trajectory_end_ps "$trajectory_file")"
  if (( end_ps < LAST_MICROSECOND_PS )); then
    log_warn "Trajectory $trajectory_file is shorter than 1 microsecond; using the whole trajectory instead"
    start_ps=0
  else
    start_ps=$(( end_ps - LAST_MICROSECOND_PS ))
  fi

  printf '%s %s\n' "$start_ps" "$end_ps"
}

rename_required() {
  local from="$1"
  local to="$2"

  [[ -e "$from" ]] || die "Expected analysis output not found: $from"
  mv -f "$from" "$to"
}

write_summary_reports() {
  local run="$1"
  local summary_dir="$RESULTS_DIR/$run/summary"
  local sasa_dir="$RESULTS_DIR/$run/sasa"
  local rdf_dir="$RESULTS_DIR/$run/rdf"
  local xtc_file="$STEP0_DIR/ff${run}_md.xtc"
  local trr_file="$STEP0_DIR/ff${run}_md.trr"
  local rdf_start_ps
  local rdf_end_ps
  local grad_start_ps
  local grad_end_ps

  read -r rdf_start_ps rdf_end_ps <<<"$(last_microsecond_bounds "$xtc_file")"
  read -r grad_start_ps grad_end_ps <<<"$(last_microsecond_bounds "$trr_file")"

  python3 - "$run" "$summary_dir" "$sasa_dir/sasa_${run}.xvg" "$rdf_dir/rdf_BB_${run}.xvg" "$rdf_dir/rdf_PHE_${run}.xvg" "$rdf_start_ps" "$rdf_end_ps" "$grad_start_ps" "$grad_end_ps" <<'PY'
import sys
from pathlib import Path

run = sys.argv[1]
summary_dir = Path(sys.argv[2])
sasa_path = Path(sys.argv[3])
rdf_bb_path = Path(sys.argv[4])
rdf_phe_path = Path(sys.argv[5])
rdf_start_ps = int(sys.argv[6])
rdf_end_ps = int(sys.argv[7])
grad_start_ps = int(sys.argv[8])
grad_end_ps = int(sys.argv[9])

paper_ap = 1.0
paper_threshold = 2.0
paper_peak_low = 0.50
paper_peak_high = 0.55
paper_tube_peak = 0.60


def load_xvg(path: Path):
    xs = []
    ys = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line or line[0] in '#@':
                continue
            values = [float(item) for item in line.split()]
            xs.append(values[0])
            ys.append(values[1:])
    return xs, ys


def peak_within(path: Path, upper_nm: float):
    xs, ys = load_xvg(path)
    values = [row[0] for row in ys]
    pairs = [(value, radius) for radius, value in zip(xs, values) if radius <= upper_nm]
    return max(pairs, key=lambda item: item[0])


sasa_xs, sasa_ys = load_xvg(sasa_path)
sasa_values = [row[0] for row in sasa_ys]
sasa0 = sasa_values[0]
sasaf = sasa_values[-1]
ap_raw = sasa0 / sasaf
ap_rounded = round(ap_raw, 1)

rdf_bb_peak_val, rdf_bb_peak_r = peak_within(rdf_bb_path, 3.0)
rdf_phe_peak_val, rdf_phe_peak_r = peak_within(rdf_phe_path, 3.0)

ap_match = abs(ap_raw - paper_ap) <= 0.15
phe_match = paper_peak_low <= rdf_phe_peak_r <= paper_peak_high
verdict = "qualitatively consistent with the paper's original Martini 3 FF failure mode" if ap_match and phe_match else "not cleanly consistent with the paper's original Martini 3 FF result"

(summary_dir / f"ap_summary_{run}.txt").write_text(
    f"Run: {run}\nPaper-style AP summary\n======================\nSASA0: {sasa0:.6f}\nSASAf: {sasaf:.6f}\nAP raw (SASA0/SASAf): {ap_raw:.6f}\nAP rounded to 1 decimal: {ap_rounded:.1f}\nPaper reference for original Martini 3 FF: AP ~ {paper_ap:.1f}\nAggregation threshold used in the paper: AP >= {paper_threshold:.1f}\nInterpretation: {'minimal aggregation / soluble-like behavior' if ap_raw < paper_threshold else 'aggregated behavior'}\n"
)

(summary_dir / f"paper_comparison_{run}.txt").write_text(
    f"Run: {run}\nPaper comparison\n================\nExpected original Martini 3 FF behavior:\n- AP ~ {paper_ap:.1f}\n- no tube formation\n- side-chain RDF peak in T-containing sets around {paper_peak_low:.2f}-{paper_peak_high:.2f} nm\nObserved in this run:\n- AP raw = {ap_raw:.6f}\n- AP rounded = {ap_rounded:.1f}\n- backbone RDF first peak = {rdf_bb_peak_val:.6f} at {rdf_bb_peak_r:.3f} nm\n- side-chain RDF first peak = {rdf_phe_peak_val:.6f} at {rdf_phe_peak_r:.3f} nm\nAnalysis windows used:\n- RDF: {rdf_start_ps} to {rdf_end_ps} ps\n- temperature groups: {grad_start_ps} to {grad_end_ps} ps\nVerdict:\n- {verdict}\nReference tube-forming RDF peak: ~{paper_tube_peak:.2f} nm\n"
)
PY
}

run_sasa() {
  local run="$1"
  local out_dir="$RESULTS_DIR/$run/sasa"

  mkdir -p "$out_dir"
  (
    cd "$out_dir"
    ln -sf "$STEP0_DIR/ff${run}_md.gro" simulation.gro
    ln -sf "$STEP0_DIR/ff${run}_md.tpr" simulation.tpr
    ln -sf "$STEP0_DIR/ff${run}_md.xtc" simulation.xtc
    GMX_BIN="$GMX_BIN" "$SCRIPT_DIR/analysis_sasa.sh"

    rename_required index.ndx "index_${run}.ndx"
    rename_required sasa.xvg "sasa_${run}.xvg"
    rename_required dG.xvg "dG_${run}.xvg"
    rename_required V-d.xvg "V-d_${run}.xvg"
  )
}

run_rdf() {
  local run="$1"
  local out_dir="$RESULTS_DIR/$run/rdf"
  local start_ps
  local end_ps

  mkdir -p "$out_dir"
  read -r start_ps end_ps <<<"$(last_microsecond_bounds "$STEP0_DIR/ff${run}_md.xtc")"

  (
    cd "$out_dir"
    ln -sf "$STEP0_DIR/ff${run}_md.gro" simulation.gro
    ln -sf "$STEP0_DIR/ff${run}_md.tpr" simulation.tpr
    ln -sf "$STEP0_DIR/ff${run}_md.xtc" simulation.xtc
    GMX_BIN="$GMX_BIN" RDF_START_PS="$start_ps" RDF_END_PS="$end_ps" "$SCRIPT_DIR/analysis_rdf.sh"

    rename_required index.ndx "index_${run}.ndx"
    rename_required rdf_BB.xvg "rdf_BB_${run}.xvg"
    rename_required cn-rdf_BB.xvg "cn-rdf_BB_${run}.xvg"
    rename_required rdf_PHE.xvg "rdf_PHE_${run}.xvg"
    rename_required cn-rdf_PHE.xvg "cn-rdf_PHE_${run}.xvg"
    rename_required sasa.xvg "sasa_BB_from_rdf_${run}.xvg"
    rename_required dG.xvg "dG_BB_from_rdf_${run}.xvg"
    rename_required V-d.xvg "V-d_BB_from_rdf_${run}.xvg"
  )
}

run_gradients() {
  local run="$1"
  local out_dir="$RESULTS_DIR/$run/gradients"
  local start_ps
  local end_ps

  mkdir -p "$out_dir"
  read -r start_ps end_ps <<<"$(last_microsecond_bounds "$STEP0_DIR/ff${run}_md.trr")"

  (
    cd "$out_dir"
    ln -sf "$STEP0_DIR/ff${run}_md.gro" simulation.gro
    ln -sf "$STEP0_DIR/ff${run}_md.tpr" simulation.tpr
    ln -sf "$STEP0_DIR/ff${run}_md.trr" simulation.trr
    GMX_BIN="$GMX_BIN" FF_TOTAL_MOLECULES="$run" START_PS="$start_ps" END_PS="$end_ps" "$SCRIPT_DIR/analysis_gradients.sh"

    rename_required index_calc.ndx "index_calc_${run}.ndx"
    rename_required index.ndx "index_${run}.ndx"

    find . -maxdepth 1 -name 'temp_solvent.xvg' -exec mv -f {} "temp_solvent_${run}.xvg" \;
    find . -maxdepth 1 -name 'temp_slt-*.xvg' -not -name '*_*.xvg' | while read -r file; do
      stem="$(basename "$file" .xvg)"
      mv -f "$file" "${stem}_${run}.xvg"
    done
    find . -maxdepth 1 -name 'avg-temp_slt-*.xvg' -not -name '*_*.xvg' | while read -r file; do
      stem="$(basename "$file" .xvg)"
      mv -f "$file" "${stem}_${run}.xvg"
    done
    find . -maxdepth 1 -name 'stat-temp_slt-*.txt' -not -name '*_*.txt' | while read -r file; do
      stem="$(basename "$file" .txt)"
      mv -f "$file" "${stem}_${run}.txt"
    done
  )
}

main() {
  require_file "$SCRIPT_DIR/analysis_sasa.sh"
  require_file "$SCRIPT_DIR/analysis_rdf.sh"
  require_file "$SCRIPT_DIR/analysis_gradients.sh"

  mkdir -p "$RESULTS_DIR"

  for run in $RUNS; do
    require_file "$STEP0_DIR/ff${run}_md.gro"
    require_file "$STEP0_DIR/ff${run}_md.tpr"
    require_file "$STEP0_DIR/ff${run}_md.xtc"
    require_file "$STEP0_DIR/ff${run}_md.trr"
    mkdir -p "$RESULTS_DIR/$run/summary"

    log_info "Running SASA analysis for $run"
    run_sasa "$run"
    log_info "Running RDF analysis for $run"
    run_rdf "$run"
    log_info "Running gradient analysis for $run"
    run_gradients "$run"
    log_info "Writing summary reports for $run"
    write_summary_reports "$run"
  done

  log_ok "Analysis outputs were written under $RESULTS_DIR"
}

main "$@"
#!/usr/bin/env bash

set -euo pipefail
shopt -s nullglob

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
  printf '%b%s%b %s\n' "$yellow" "[WARN]" "$reset" "$1" >&2
}

die() {
  printf '%b%s%b %s\n' "$red" "[ERROR]" "$reset" "$1" >&2
  exit 1
}

iteration_selected() {
  local iter_name="$1"
  local requested_iter

  if [[ -z "$FF_ANALYSIS_ITER_FILTER" ]]; then
    return 0
  fi

  IFS=',' read -ra requested_iters <<< "$FF_ANALYSIS_ITER_FILTER"
  for requested_iter in "${requested_iters[@]}"; do
    if [[ "$iter_name" == "$requested_iter" ]]; then
      return 0
    fi
  done

  return 1
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
GMX_BIN="${GMX_BIN:-gmx}"
LAST_WINDOW_PS="${LAST_WINDOW_PS:-1000000}"
FF_TEMP_CHUNK_MOLECULES="${FF_TEMP_CHUNK_MOLECULES:-200}"
SASA_DT_PS="${SASA_DT_PS:-25000}"
SOLVENT_DT_PS="${SOLVENT_DT_PS:-12500}"
PEPTIDE_DT_PS="${PEPTIDE_DT_PS:-2500}"
MIN_ANALYSIS_POINTS="${MIN_ANALYSIS_POINTS:-10}"
FF_ANALYSIS_ITER_FILTER="${FF_ANALYSIS_ITER_FILTER:-}"

resolve_run_dir() {
  local input_path="$1"

  if [[ -d "$input_path" ]]; then
    (cd "$input_path" && pwd -P)
    return
  fi

  if [[ -d "$REPO_ROOT/output/$input_path" ]]; then
    (cd "$REPO_ROOT/output/$input_path" && pwd -P)
    return
  fi

  die "Could not resolve optimization run directory from: $input_path"
}

require_file() {
  [[ -f "$1" ]] || die "Required file not found: $1"
}

trajectory_end_ps() {
  local trajectory_file="$1"
  local check_output
  local end_ps

  check_output="$($GMX_BIN check -f "$trajectory_file" 2>&1)" || die "$GMX_BIN check failed for $trajectory_file"
  # Old GROMACS format: "Last frame N time T ps"
  end_ps="$(printf '%s\n' "$check_output" | awk '/Last frame/{print $NF}' | tail -n 1)"
  # New GROMACS (2026+) format: "Time  N_frames  dt_ps" (first frame assumed at t=0)
  if [[ -z "$end_ps" ]]; then
    end_ps="$(printf '%s\n' "$check_output" | awk '/^Time[[:space:]]/{n=$2; dt=$3; print (n-1)*dt}' | tail -n 1)"
  fi
  [[ -n "$end_ps" ]] || die "Could not determine trajectory end time for $trajectory_file"

  python3 - "$end_ps" <<'PY'
import sys
print(int(round(float(sys.argv[1]))))
PY
}

last_window_bounds() {
  local trajectory_file="$1"
  local end_ps
  local start_ps

  end_ps="$(trajectory_end_ps "$trajectory_file")"
  if (( end_ps < LAST_WINDOW_PS )); then
    log_warn "Trajectory $trajectory_file is shorter than ${LAST_WINDOW_PS} ps; using the whole trajectory instead"
    start_ps=0
  else
    start_ps=$(( end_ps - LAST_WINDOW_PS ))
  fi

  printf '%s %s\n' "$start_ps" "$end_ps"
}

choose_effective_dt_ps() {
  local default_dt_ps="$1"
  local window_start_ps="$2"
  local window_end_ps="$3"

  python3 - "$default_dt_ps" "$window_start_ps" "$window_end_ps" "$MIN_ANALYSIS_POINTS" <<'PY'
import math
import sys

default_dt = max(int(float(sys.argv[1])), 1)
window_start = float(sys.argv[2])
window_end = float(sys.argv[3])
min_points = max(int(float(sys.argv[4])), 2)

duration = max(window_end - window_start, 0.0)
if duration <= 0.0:
    print(1)
    raise SystemExit

if duration / default_dt >= min_points:
    print(default_dt)
    raise SystemExit

adaptive = max(1, int(math.floor(duration / min_points)))
print(adaptive)
PY
}

topology_counts() {
  local topology_path="$1"

  python3 - "$topology_path" <<'PY'
import sys
from pathlib import Path

topology_path = Path(sys.argv[1])
water_names = {"W", "WF", "WN", "WP", "WM", "SW", "TW"}
ion_names = {
    "NA", "CL", "K", "CA", "MG", "NA+", "CL-", "K+", "CA2+", "MG2+",
    "SOD", "CLA",
}

solute = 0
water = 0
in_molecules = False

for raw_line in topology_path.read_text().splitlines():
    line = raw_line.strip()
    if not line or line.startswith(";"):
        continue
    if line.startswith("["):
        in_molecules = line.replace(" ", "") == "[molecules]"
        continue
    if not in_molecules:
        continue

    parts = line.split()
    if len(parts) < 2:
        continue

    name = parts[0]
    count = int(parts[1])
    if name in water_names:
        water += count
    elif name in ion_names:
        continue
    else:
        solute += count

print(f"{solute} {water}")
PY
}

link_input() {
  local source="$1"
  local link_name="$2"

  rm -f "$link_name"
  ln -s "$source" "$link_name"
}

clean_output_dir() {
  local out_dir="$1"

  mkdir -p "$out_dir"
  find "$out_dir" -maxdepth 1 -type f \( -name '*.xvg' -o -name '*.txt' -o -name '*.ndx' -o -name '#*#' \) -delete
  rm -f "$out_dir"/simulation.gro "$out_dir"/simulation.tpr "$out_dir"/simulation.xtc "$out_dir"/simulation.trr
}

run_sasa() {
  local sim_dir="$1"
  local out_dir="$2"
  local end_ps
  local sasa_dt_ps

  clean_output_dir "$out_dir"
  end_ps="$(trajectory_end_ps "$sim_dir/md.xtc")"
  sasa_dt_ps="$(choose_effective_dt_ps "$SASA_DT_PS" 0 "$end_ps")"
  (
    cd "$out_dir"
    link_input "$sim_dir/md.gro" simulation.gro
    link_input "$sim_dir/md.tpr" simulation.tpr
    link_input "$sim_dir/md.xtc" simulation.xtc
    GMX_BIN="$GMX_BIN" GMX_MAXBACKUP=-1 SASA_DT_PS="$sasa_dt_ps" "$SCRIPT_DIR/analysis_sasa.sh"
  )
}

run_rdf() {
  local sim_dir="$1"
  local out_dir="$2"
  local start_ps
  local end_ps

  clean_output_dir "$out_dir"
  read -r start_ps end_ps <<<"$(last_window_bounds "$sim_dir/md.xtc")"

  (
    cd "$out_dir"
    link_input "$sim_dir/md.gro" simulation.gro
    link_input "$sim_dir/md.tpr" simulation.tpr
    link_input "$sim_dir/md.xtc" simulation.xtc
    GMX_BIN="$GMX_BIN" GMX_MAXBACKUP=-1 RDF_START_PS="$start_ps" RDF_END_PS="$end_ps" "$SCRIPT_DIR/analysis_rdf.sh"
  )
}

run_gradients() {
  local sim_dir="$1"
  local out_dir="$2"
  local solute_molecules="$3"
  local start_ps
  local end_ps
  local solvent_dt_ps
  local peptide_dt_ps

  clean_output_dir "$out_dir"
  read -r start_ps end_ps <<<"$(last_window_bounds "$sim_dir/md.trr")"
  solvent_dt_ps="$(choose_effective_dt_ps "$SOLVENT_DT_PS" "$start_ps" "$end_ps")"
  peptide_dt_ps="$(choose_effective_dt_ps "$PEPTIDE_DT_PS" "$start_ps" "$end_ps")"

  (
    cd "$out_dir"
    link_input "$sim_dir/md.gro" simulation.gro
    link_input "$sim_dir/md.tpr" simulation.tpr
    link_input "$sim_dir/md.trr" simulation.trr
    GMX_BIN="$GMX_BIN" \
      GMX_MAXBACKUP=-1 \
      FF_TOTAL_MOLECULES="$solute_molecules" \
      FF_TEMP_CHUNK_MOLECULES="$FF_TEMP_CHUNK_MOLECULES" \
      START_PS="$start_ps" \
      END_PS="$end_ps" \
      SOLVENT_DT_PS="$solvent_dt_ps" \
      PEPTIDE_DT_PS="$peptide_dt_ps" \
      "$SCRIPT_DIR/analysis_gradients.sh"
  )
}

write_iteration_summaries() {
  local run_dir="$1"
  local analysis_dir="$2"

  RUN_DIR="$run_dir" ANALYSIS_DIR="$analysis_dir" REPO_ROOT="$REPO_ROOT" python3 <<'PY'
import csv
import json
import os
from pathlib import Path

run_dir = Path(os.environ["RUN_DIR"])
analysis_dir = Path(os.environ["ANALYSIS_DIR"])
overview_dir = analysis_dir / "overview"
overview_dir.mkdir(parents=True, exist_ok=True)
repo_root = Path(os.environ["REPO_ROOT"])


def load_params(params_path: Path):
    params = {}
    for raw_line in params_path.read_text().splitlines():
        if ":" not in raw_line:
            continue
        key, value = raw_line.split(":", 1)
        params[key.strip()] = value.strip()
    return params


def normalize_temp_label(raw_value):
    text = str(raw_value).strip()
    if text.endswith("K"):
        return text
    numeric = float(text)
    if numeric.is_integer():
        return f"{int(numeric)}K"
    return f"{numeric:g}K"


def load_target_map(targets_dir: Path):
    target_map = {}
    for target_path in sorted(targets_dir.rglob("*.yaml")):
        data = json.loads(target_path.read_text())
        system = data["system"]
        for temp_key, temp_data in data.get("Temperature", {}).items():
            ap_block = temp_data.get("AP", {})
            temp_label = normalize_temp_label(temp_key)
            target_map[(system, temp_label)] = {
                "target": float(ap_block.get("target", 3.55)),
                "lower": float(ap_block.get("lower", 3.3)),
                "upper": float(ap_block.get("upper", 3.8)),
                "tail_fraction": float(ap_block.get("tail_fraction", 0.1)),
                "min_tail_frames": int(ap_block.get("min_tail_frames", 5)),
            }
    return target_map


def load_xvg(path: Path):
    xs = []
    ys = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line or line[0] in "#@":
                continue
            values = [float(item) for item in line.split()]
            xs.append(values[0])
            if not ys:
                ys = [[] for _ in values[1:]]
            for idx, value in enumerate(values[1:]):
                ys[idx].append(value)
    return xs, ys


def tail_window_start(n_frames: int, tail_fraction: float, min_tail_frames: int):
    if n_frames <= 0:
        raise ValueError("n_frames must be positive")
    tail_count = max(min_tail_frames, int(round(n_frames * tail_fraction)))
    tail_count = min(tail_count, n_frames)
    return n_frames - tail_count


def peak_within(path: Path, upper_nm: float):
    xs, ysets = load_xvg(path)
    values = ysets[0]
    candidates = [(value, radius) for radius, value in zip(xs, values) if radius <= upper_nm]
    if not candidates:
        raise ValueError(f"No RDF values within {upper_nm} nm in {path}")
    return max(candidates, key=lambda item: item[0])


def topology_counts(topology_path: Path):
    water_names = {"W", "WF", "WN", "WP", "WM", "SW", "TW"}
    ion_names = {
        "NA", "CL", "K", "CA", "MG", "NA+", "CL-", "K+", "CA2+", "MG2+",
        "SOD", "CLA",
    }
    solute = 0
    water = 0
    in_molecules = False

    for raw_line in topology_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith(";"):
            continue
        if line.startswith("["):
            in_molecules = line.replace(" ", "") == "[molecules]"
            continue
        if not in_molecules:
            continue

        parts = line.split()
        if len(parts) < 2:
            continue

        name = parts[0]
        count = int(parts[1])
        if name in water_names:
            water += count
        elif name in ion_names:
            continue
        else:
            solute += count

    return solute, water


params_path = run_dir / "log" / "params.txt"
if not params_path.is_file():
    params_path = run_dir / "params.txt"
params = load_params(params_path)
targets_dir = Path(params["targets_dir"])
if not targets_dir.is_absolute():
    targets_dir = (repo_root / targets_dir).resolve()
target_map = load_target_map(targets_dir)

# Fixed AP baseline. AP is defined against the SASA of the *original dispersed*
# starting state, not the first frame of each (continued) resample window. Each
# resample continues from the previous iteration's final (already-aggregated)
# frame, so a per-window baseline keeps AP ~ 1 forever. Here we find, per
# (system, temperature), the SASA of the first frame of the earliest analyzed
# iteration (iter0 = the dispersed build) and reuse it as the AP numerator for
# every iteration, so AP reports cumulative burial relative to the dispersed
# start. This changes only the analysis/plots; the optimizer loss is untouched.
fixed_initial_sasa = {}
fixed_initial_iter = {}
for iter_dir in (p for p in analysis_dir.glob("iter*") if p.is_dir()):
    idx_text = iter_dir.name.replace("iter", "")
    if not idx_text.isdigit():
        continue
    idx = int(idx_text)
    for system_dir in (p for p in iter_dir.iterdir() if p.is_dir()):
        for temp_dir in (p for p in system_dir.iterdir() if p.is_dir()):
            sasa_path = temp_dir / "sasa" / "sasa.xvg"
            if not sasa_path.is_file():
                continue
            key = (system_dir.name, temp_dir.name)
            if key in fixed_initial_iter and fixed_initial_iter[key] <= idx:
                continue
            _, sasa_sets = load_xvg(sasa_path)
            if not sasa_sets or not sasa_sets[0]:
                continue
            fixed_initial_sasa[key] = sasa_sets[0][0]
            fixed_initial_iter[key] = idx

rows = []

for iter_dir in sorted(path for path in analysis_dir.glob("iter*") if path.is_dir()):
    for system_dir in sorted(path for path in iter_dir.iterdir() if path.is_dir()):
        for temp_dir in sorted(path for path in system_dir.iterdir() if path.is_dir()):
            sasa_path = temp_dir / "sasa" / "sasa.xvg"
            rdf_bb_path = temp_dir / "rdf" / "rdf_BB.xvg"
            rdf_phe_path = temp_dir / "rdf" / "rdf_PHE.xvg"
            if not (sasa_path.is_file() and rdf_bb_path.is_file() and rdf_phe_path.is_file()):
                continue

            target_info = target_map[(system_dir.name, temp_dir.name)]
            _, sasa_sets = load_xvg(sasa_path)
            sasa_values = sasa_sets[0]
            tail_start = tail_window_start(
                len(sasa_values),
                target_info["tail_fraction"],
                target_info["min_tail_frames"],
            )
            sasa_initial = sasa_values[0]
            sasa_last = sasa_values[-1]
            sasa_tail_mean = sum(sasa_values[tail_start:]) / len(sasa_values[tail_start:])
            # AP numerator is the fixed dispersed-reference SASA (first frame of
            # the earliest iteration), falling back to this window's first frame
            # only if no reference could be established.
            sasa_reference_initial = fixed_initial_sasa.get(
                (system_dir.name, temp_dir.name), sasa_initial
            )
            ap_last = sasa_reference_initial / sasa_last
            ap_tail = sasa_reference_initial / sasa_tail_mean
            within_window = target_info["lower"] <= ap_tail <= target_info["upper"]

            bb_peak_value, bb_peak_radius = peak_within(rdf_bb_path, 3.0)
            phe_peak_value, phe_peak_radius = peak_within(rdf_phe_path, 3.0)

            ref_dir = run_dir / "ref_traj" / iter_dir.name / system_dir.name / temp_dir.name
            solute_molecules, water_particles = topology_counts(ref_dir / "topol.top")

            row = {
                "iteration": iter_dir.name,
                "iteration_index": int(iter_dir.name.replace("iter", "")),
                "system": system_dir.name,
                "temperature": temp_dir.name,
                "solute_molecules": solute_molecules,
                "water_particles": water_particles,
                "sasa_initial": sasa_initial,
                "sasa_reference_initial": sasa_reference_initial,
                "sasa_last": sasa_last,
                "sasa_tail_mean": sasa_tail_mean,
                "ap_last_frame": ap_last,
                "ap_tail_mean": ap_tail,
                "target_ap": target_info["target"],
                "target_ap_lower": target_info["lower"],
                "target_ap_upper": target_info["upper"],
                "tail_fraction": target_info["tail_fraction"],
                "min_tail_frames": target_info["min_tail_frames"],
                "within_target_window": str(within_window),
                "rdf_bb_peak_value": bb_peak_value,
                "rdf_bb_peak_radius_nm": bb_peak_radius,
                "rdf_phe_peak_value": phe_peak_value,
                "rdf_phe_peak_radius_nm": phe_peak_radius,
            }
            rows.append(row)

            summary_dir = temp_dir / "iter_overview"
            summary_dir.mkdir(parents=True, exist_ok=True)
            (summary_dir / "iteration_summary.txt").write_text(
                "\n".join(
                    [
                        f"Iteration: {row['iteration']}",
                        f"System: {row['system']}",
                        f"Temperature: {row['temperature']}",
                        f"Solute molecules: {row['solute_molecules']}",
                        f"Water particles: {row['water_particles']}",
                        f"SASA initial (this window): {row['sasa_initial']:.6f}",
                        f"SASA reference (fixed dispersed start): {row['sasa_reference_initial']:.6f}",
                        f"SASA last frame: {row['sasa_last']:.6f}",
                        f"SASA tail mean: {row['sasa_tail_mean']:.6f}",
                        f"AP last frame (vs dispersed reference): {row['ap_last_frame']:.6f}",
                        f"AP tail mean (vs dispersed reference): {row['ap_tail_mean']:.6f}",
                        f"AP target: {row['target_ap']:.6f}",
                        f"AP target lower: {row['target_ap_lower']:.6f}",
                        f"AP target upper: {row['target_ap_upper']:.6f}",
                        f"Within target window: {row['within_target_window']}",
                        f"Backbone RDF peak: {row['rdf_bb_peak_value']:.6f} at {row['rdf_bb_peak_radius_nm']:.3f} nm",
                        f"Side-chain RDF peak: {row['rdf_phe_peak_value']:.6f} at {row['rdf_phe_peak_radius_nm']:.3f} nm",
                    ]
                )
                + "\n"
            )

if not rows:
    raise SystemExit("No complete iteration analyses were found under the analysis directory")

rows.sort(key=lambda item: (item["iteration_index"], item["system"], item["temperature"]))
csv_path = overview_dir / "iteration_summary.csv"
fieldnames = list(rows[0].keys())

with csv_path.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

simulated_iterations = sorted({row['iteration'] for row in rows}, key=lambda item: int(item.replace('iter', '')))
loss_path = run_dir / "log" / "loss.txt"
optimizer_iterations = len(loss_path.read_text().splitlines()) if loss_path.is_file() else 0

(overview_dir / "iteration_count.txt").write_text(f"{len(simulated_iterations)}\n")
(overview_dir / "optimizer_iteration_count.txt").write_text(f"{optimizer_iterations}\n")
(overview_dir / "iteration_inventory.txt").write_text(
  "\n".join(
    [
      f"optimizer_iterations_logged={optimizer_iterations}",
      f"simulated_iterations_found={len(simulated_iterations)}",
      f"simulated_iteration_labels={','.join(simulated_iterations)}",
      "note=ref_traj/iter* directories are created on sampling/resampling steps, not necessarily on every optimizer update",
    ]
  )
  + "\n"
)
print(f"[OK] Wrote iteration summaries to {csv_path}")
PY
}

main() {
  [[ $# -ge 1 ]] || die "Usage: $(basename "$0") <run-dir-or-run-name> [analysis-dir]"

  require_file "$SCRIPT_DIR/analysis_sasa.sh"
  require_file "$SCRIPT_DIR/analysis_rdf.sh"
  require_file "$SCRIPT_DIR/analysis_gradients.sh"

  local run_dir
  local analysis_dir
  local analyzed_count=0

  run_dir="$(resolve_run_dir "$1")"
  analysis_dir="${2:-$run_dir/analysis}"
  mkdir -p "$analysis_dir"

  mapfile -t iter_dirs < <(find "$run_dir/ref_traj" -mindepth 1 -maxdepth 1 -type d -name 'iter*' | sort -V)
  (( ${#iter_dirs[@]} > 0 )) || die "No iteration directories found under $run_dir/ref_traj"

  for iter_dir in "${iter_dirs[@]}"; do
    local iter_name
    iter_name="$(basename "$iter_dir")"

    iteration_selected "$iter_name" || continue

    for system_dir in "$iter_dir"/*; do
      [[ -d "$system_dir" ]] || continue
      local system_name
      system_name="$(basename "$system_dir")"

      for temp_dir in "$system_dir"/*; do
        [[ -d "$temp_dir" ]] || continue
        local temp_name
        local analysis_leaf
        local solute_molecules
        local water_particles

        temp_name="$(basename "$temp_dir")"
        analysis_leaf="$analysis_dir/$iter_name/$system_name/$temp_name"

        if [[ ! -f "$temp_dir/md.gro" || ! -f "$temp_dir/md.tpr" || ! -f "$temp_dir/topol.top" ]]; then
          log_warn "Skipping $iter_name/$system_name/$temp_name because required structure files are missing"
          continue
        fi

        read -r solute_molecules water_particles <<<"$(topology_counts "$temp_dir/topol.top")"
        mkdir -p "$analysis_leaf/iter_overview"
        printf 'solute_molecules=%s\nwater_particles=%s\n' "$solute_molecules" "$water_particles" > "$analysis_leaf/iter_overview/topology_counts.txt"

        if [[ -f "$temp_dir/md.xtc" ]]; then
          log_info "Running SASA analysis for $iter_name/$system_name/$temp_name"
          run_sasa "$temp_dir" "$analysis_leaf/sasa"
          log_info "Running RDF analysis for $iter_name/$system_name/$temp_name"
          run_rdf "$temp_dir" "$analysis_leaf/rdf"
        else
          log_warn "Skipping SASA/RDF for $iter_name/$system_name/$temp_name because md.xtc is missing"
        fi

        if [[ -f "$temp_dir/md.trr" ]]; then
          log_info "Running gradient analysis for $iter_name/$system_name/$temp_name"
          run_gradients "$temp_dir" "$analysis_leaf/gradients" "$solute_molecules"
        else
          log_warn "Skipping gradient analysis for $iter_name/$system_name/$temp_name because md.trr is missing"
        fi

        analyzed_count=$(( analyzed_count + 1 ))
      done
    done
  done

  (( analyzed_count > 0 )) || die "No simulation directories were analyzed"
  write_iteration_summaries "$run_dir" "$analysis_dir"
  log_ok "Analysis outputs were written under $analysis_dir"
}

main "$@"
#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

die() {
  printf '[ERROR] %s\n' "$1" >&2
  exit 1
}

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

[[ $# -ge 1 ]] || die "Usage: $(basename "$0") <run-dir-or-run-name>"

run_dir="$(resolve_run_dir "$1")"

migrate_file() {
  local src="$1"
  local dst="$2"

  if [[ -f "$src" && ! -f "$dst" ]]; then
    mkdir -p "$(dirname "$dst")"
    mv "$src" "$dst"
    printf '[MIGRATE] %s -> %s\n' "$src" "$dst"
  fi
}

# Ensure log/ directory exists
mkdir -p "$run_dir/log"

# params.txt: run root -> log/
migrate_file "$run_dir/params.txt" "$run_dir/log/params.txt"

# run.log: run root -> log/
migrate_file "$run_dir/run.log" "$run_dir/log/run.log"

# start_command.log: run root -> start_command.sh (executable) + copy to log/start_command.txt
if [[ -f "$run_dir/start_command.log" && ! -f "$run_dir/start_command.sh" ]]; then
  mv "$run_dir/start_command.log" "$run_dir/start_command.sh"
  chmod +x "$run_dir/start_command.sh" 2>/dev/null || true
  printf '[MIGRATE] %s -> %s (chmod +x)\n' "$run_dir/start_command.log" "$run_dir/start_command.sh"
fi
if [[ -f "$run_dir/start_command.sh" && ! -f "$run_dir/log/start_command.txt" ]]; then
  cp "$run_dir/start_command.sh" "$run_dir/log/start_command.txt"
  printf '[MIGRATE] copied %s -> %s\n' "$run_dir/start_command.sh" "$run_dir/log/start_command.txt"
fi

# Ensure analysis/overview/ directory exists
mkdir -p "$run_dir/analysis/overview"

# analysis/iteration_summary.csv -> analysis/overview/
migrate_file "$run_dir/analysis/iteration_summary.csv" "$run_dir/analysis/overview/iteration_summary.csv"

# analysis/iteration_count.txt -> analysis/overview/
migrate_file "$run_dir/analysis/iteration_count.txt" "$run_dir/analysis/overview/iteration_count.txt"

# analysis/optimizer_iteration_count.txt -> analysis/overview/
migrate_file "$run_dir/analysis/optimizer_iteration_count.txt" "$run_dir/analysis/overview/optimizer_iteration_count.txt"

# analysis/iteration_inventory.txt -> analysis/overview/
migrate_file "$run_dir/analysis/iteration_inventory.txt" "$run_dir/analysis/overview/iteration_inventory.txt"

# analysis/optimizer_iteration_timing.csv -> log/
migrate_file "$run_dir/analysis/optimizer_iteration_timing.csv" "$run_dir/log/optimizer_iteration_timing.csv"

# analysis/total_timing_summary.txt -> log/
migrate_file "$run_dir/analysis/total_timing_summary.txt" "$run_dir/log/total_timing_summary.txt"

# analysis/nb_params_across_iterations.png -> analysis/overview/nb_params.png
if [[ -f "$run_dir/analysis/nb_params_across_iterations.png" && ! -f "$run_dir/analysis/overview/nb_params.png" ]]; then
  mv "$run_dir/analysis/nb_params_across_iterations.png" "$run_dir/analysis/overview/nb_params.png"
  printf '[MIGRATE] %s -> %s\n' "$run_dir/analysis/nb_params_across_iterations.png" "$run_dir/analysis/overview/nb_params.png"
fi

printf '[DONE] Migration complete for %s\n' "$run_dir"

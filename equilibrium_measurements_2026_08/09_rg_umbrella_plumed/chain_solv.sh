#!/usr/bin/env bash
# Run the solvation (SASA-analogue) windows once the coordination run is done.
set -uo pipefail
cd "$(dirname "$0")"
while pgrep -u "$USER" -f "run_windows.sh" > /dev/null; do sleep 60; done
WINDOWS=windows_solv_m21E/windows.txt CONC=5 NTOMP=3 bash run_windows.sh

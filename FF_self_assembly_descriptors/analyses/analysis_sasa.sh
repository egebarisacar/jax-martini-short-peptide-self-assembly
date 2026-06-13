#!/usr/bin/env bash

set -euo pipefail

GMX_BIN="${GMX_BIN:-gmx}"
SASA_DT_PS="${SASA_DT_PS:-25000}"

[[ -f simulation.gro ]] || { echo "simulation.gro not found" >&2; exit 1; }
[[ -f simulation.tpr ]] || { echo "simulation.tpr not found" >&2; exit 1; }
[[ -f simulation.xtc ]] || { echo "simulation.xtc not found" >&2; exit 1; }

"$GMX_BIN" make_ndx -f simulation.gro -o index.ndx <<'EOF'
del 0 - 30
a BB SC1 SC2 SC3
q
EOF

"$GMX_BIN" sasa -f simulation.xtc -n index.ndx -s simulation.tpr -o sasa.xvg -odg dG.xvg -tv V-d.xvg -dt "$SASA_DT_PS" <<'EOF'
0
EOF
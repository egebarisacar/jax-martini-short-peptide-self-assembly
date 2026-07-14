#!/usr/bin/env bash

set -euo pipefail

GMX_BIN="${GMX_BIN:-gmx}"
RDF_START_PS="${RDF_START_PS:-1000000}"
RDF_END_PS="${RDF_END_PS:-1250000}"
RDF_BIN_NM="${RDF_BIN_NM:-0.05}"

[[ -f simulation.gro ]] || { echo "simulation.gro not found" >&2; exit 1; }
[[ -f simulation.tpr ]] || { echo "simulation.tpr not found" >&2; exit 1; }
[[ -f simulation.xtc ]] || { echo "simulation.xtc not found" >&2; exit 1; }

"$GMX_BIN" make_ndx -f simulation.gro -o index.ndx <<'EOF'
del 0 - 30
a BB
a SC1 SC2 SC3
q
EOF

"$GMX_BIN" sasa -f simulation.xtc -n index.ndx -s simulation.tpr -o sasa.xvg -odg dG.xvg -tv V-d.xvg -dt 25000 <<'EOF'
0
EOF

"$GMX_BIN" rdf -f simulation.xtc -s simulation.tpr -n index.ndx -b "$RDF_START_PS" -e "$RDF_END_PS" -bin "$RDF_BIN_NM" -o rdf_BB.xvg -cn cn-rdf_BB.xvg -seltype mol_com <<'EOF'
0
0
EOF

"$GMX_BIN" rdf -f simulation.xtc -s simulation.tpr -n index.ndx -b "$RDF_START_PS" -e "$RDF_END_PS" -bin "$RDF_BIN_NM" -o rdf_PHE.xvg -cn cn-rdf_PHE.xvg -seltype res_com <<'EOF'
1
1
EOF
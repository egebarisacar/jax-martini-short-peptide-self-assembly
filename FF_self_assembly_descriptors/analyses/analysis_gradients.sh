#!/usr/bin/env bash

set -euo pipefail

GMX_BIN="${GMX_BIN:-gmx}"
FF_TOTAL_MOLECULES="${FF_TOTAL_MOLECULES:-}"
FF_ATOMS_PER_MOLECULE="${FF_ATOMS_PER_MOLECULE:-8}"
FF_TEMP_CHUNK_MOLECULES="${FF_TEMP_CHUNK_MOLECULES:-200}"
START_PS="${START_PS:-1000000}"
END_PS="${END_PS:-1250000}"
SOLVENT_DT_PS="${SOLVENT_DT_PS:-12500}"
PEPTIDE_DT_PS="${PEPTIDE_DT_PS:-2500}"
TEMP_CORRECTION_NUM="${TEMP_CORRECTION_NUM:-24}"
TEMP_CORRECTION_DEN="${TEMP_CORRECTION_DEN:-18}"

[[ -n "$FF_TOTAL_MOLECULES" ]] || { echo "FF_TOTAL_MOLECULES must be set" >&2; exit 1; }
[[ -f simulation.gro ]] || { echo "simulation.gro not found" >&2; exit 1; }
[[ -f simulation.tpr ]] || { echo "simulation.tpr not found" >&2; exit 1; }
[[ -f simulation.trr ]] || { echo "simulation.trr not found" >&2; exit 1; }

# The temperature-profile analysis splits the solute into equal chunks. The
# requested chunk size (FF_TEMP_CHUNK_MOLECULES) was tuned for large boxes
# (e.g. 1200 molecules -> 6 chunks of 200). Smaller systems may not divide
# evenly (e.g. 50 molecules), so fall back to the largest chunk size that is
# <= the request and still divides the molecule count evenly. The molecule
# count itself always qualifies, so a small system simply becomes a single
# whole-solute chunk instead of being skipped.
requested_chunk="$FF_TEMP_CHUNK_MOLECULES"
(( requested_chunk > FF_TOTAL_MOLECULES )) && requested_chunk="$FF_TOTAL_MOLECULES"
(( requested_chunk >= 1 )) || requested_chunk=1
effective_chunk="$FF_TOTAL_MOLECULES"
for (( candidate = requested_chunk; candidate >= 1; candidate-- )); do
  if (( FF_TOTAL_MOLECULES % candidate == 0 )); then
    effective_chunk="$candidate"
    break
  fi
done
if (( effective_chunk != FF_TEMP_CHUNK_MOLECULES )); then
  echo "[gradients] FF_TEMP_CHUNK_MOLECULES=${FF_TEMP_CHUNK_MOLECULES} does not evenly split ${FF_TOTAL_MOLECULES} molecules; using chunk size ${effective_chunk}" >&2
fi

chunk_atoms=$(( effective_chunk * FF_ATOMS_PER_MOLECULE ))
total_atoms=$(( FF_TOTAL_MOLECULES * FF_ATOMS_PER_MOLECULE ))
chunk_count=$(( FF_TOTAL_MOLECULES / effective_chunk ))

(( FF_TOTAL_MOLECULES % effective_chunk == 0 )) || {
  echo "FF_TOTAL_MOLECULES must divide evenly by the effective chunk size" >&2
  exit 1
}

"$GMX_BIN" make_ndx -f simulation.gro -o index_calc.ndx <<'EOF'
a W NA CL WF WN WP WM
name 0 solvent
q
EOF

"$GMX_BIN" traj -s simulation.tpr -f simulation.trr -n index_calc.ndx -b "$START_PS" -e "$END_PS" -dt "$SOLVENT_DT_PS" -ot temp_solvent.xvg <<'EOF'
solvent
EOF

{
  printf 'del 0 - 30\n'
  for ((chunk_index = 0; chunk_index < chunk_count; chunk_index++)); do
    first_atom=$(( chunk_index * chunk_atoms + 1 ))
    last_atom=$(( first_atom + chunk_atoms - 1 ))
    printf 'a %5d - %5d\n' "$first_atom" "$last_atom"
  done
  printf 'q\n'
} | "$GMX_BIN" make_ndx -f simulation.gro -o index.ndx >/dev/null

for ((chunk_index = 0; chunk_index < chunk_count; chunk_index++)); do
  chunk_label="$(printf '%02d' $((chunk_index + 1)))"
  raw_file="temp_slt-${chunk_label}_raw.xvg"
  corrected_file="temp_slt-${chunk_label}.xvg"

  printf '%s\n' "$chunk_index" | "$GMX_BIN" traj -s simulation.tpr -f simulation.trr -n index.ndx -b "$START_PS" -e "$END_PS" -dt "$PEPTIDE_DT_PS" -ot "$raw_file" >/dev/null

  python3 - "$raw_file" "$corrected_file" "$TEMP_CORRECTION_NUM" "$TEMP_CORRECTION_DEN" <<'PY'
import sys
from pathlib import Path

input_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
factor = float(sys.argv[3]) / float(sys.argv[4])

with input_path.open() as source, output_path.open('w') as target:
    for line in source:
        stripped = line.strip()
        if not stripped or stripped[0] in '#@':
            target.write(line)
            continue
        values = [float(item) for item in stripped.split()]
        corrected = [values[0]] + [value * factor for value in values[1:]]
        target.write(' '.join(f'{value:.8f}' for value in corrected) + '\n')
PY

  rm -f "$raw_file"
  "$GMX_BIN" analyze -f "$corrected_file" -av "avg-temp_slt-${chunk_label}.xvg" > "stat-temp_slt-${chunk_label}.txt"
done
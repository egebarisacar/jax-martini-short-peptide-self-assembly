#!/usr/bin/env python3
"""Hydrogen mass repartitioning for a GROMACS topology, factor 3 (H -> 3 x 1.008).

Reads [ atoms ] and [ bonds ] of every [ moleculetype ] whose name is given on
the command line, multiplies each hydrogen mass by FACTOR and subtracts the
increase from the single heavy atom it is bonded to.  Water is never touched:
it is rigid (SETTLE) so its hydrogen mass has no bearing on the largest stable
timestep, and changing it would alter water's own dynamics for nothing.

Verification is the point of this script: total mass per moleculetype must be
unchanged to within 1e-6 amu, and no heavy atom may fall below MIN_HEAVY amu.
"""
import re, sys

FACTOR = 3.0
MIN_HEAVY = 2.0
H_MAX = 1.5   # an atom lighter than this is a hydrogen

path = sys.argv[1]
target = sys.argv[2]
out = sys.argv[3]

lines = open(path).read().split("\n")

# locate the target moleculetype's [ atoms ] and [ bonds ] blocks
sec = None
mol = None
atoms = {}          # index -> [fields list, line number]
order = []
bonds = []
for ln, line in enumerate(lines):
    s = line.split(";")[0].strip()
    m = re.match(r"^\[\s*(\S+)\s*\]$", s)
    if m:
        sec = m.group(1)
        continue
    if not s:
        continue
    if sec == "moleculetype":
        mol = s.split()[0]
        continue
    if mol != target:
        continue
    if sec == "atoms":
        f = s.split()
        idx = int(f[0])
        atoms[idx] = (f, ln)
        order.append(idx)
    elif sec == "bonds":
        f = s.split()
        bonds.append((int(f[0]), int(f[1])))

mass = {i: float(atoms[i][0][7]) for i in order}
total_before = sum(mass.values())

neigh = {i: [] for i in order}
for a, b in bonds:
    neigh[a].append(b)
    neigh[b].append(a)

moved = 0
for i in order:
    if mass[i] > H_MAX:
        continue
    heavy = [j for j in neigh[i] if mass[j] > H_MAX]
    if len(heavy) != 1:
        sys.exit(f"atom {i} has {len(heavy)} heavy neighbours -- refusing to guess")
    dm = mass[i] * (FACTOR - 1.0)
    mass[i] += dm
    mass[heavy[0]] -= dm
    moved += 1

total_after = sum(mass.values())
if abs(total_after - total_before) > 1e-6:
    sys.exit(f"FAIL mass not conserved: {total_before} -> {total_after}")
light = [(i, mass[i]) for i in order if mass[i] < MIN_HEAVY]
if light:
    sys.exit(f"FAIL heavy atom below {MIN_HEAVY} amu: {light}")

for i in order:
    f, ln = atoms[i]
    old = lines[ln]
    body, sep, comment = old.partition(";")
    f2 = body.split()
    f2[7] = f"{mass[i]:.6f}"
    lines[ln] = "  ".join(f2) + (sep + comment if sep else "")

open(out, "w").write("\n".join(lines))
print(f"moleculetype {target}: {moved} hydrogens repartitioned x{FACTOR:.0f}")
print(f"total mass {total_before:.6f} -> {total_after:.6f} amu  (conserved)")
print(f"lightest atom after: {min(mass.values()):.4f} amu   heaviest H: "
      f"{max(m for i, m in mass.items() if m < FACTOR * H_MAX):.4f} amu")

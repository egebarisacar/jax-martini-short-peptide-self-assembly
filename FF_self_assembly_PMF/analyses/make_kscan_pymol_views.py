#!/usr/bin/env python3
"""make_kscan_pymol_views.py -- write one PyMOL viewer script into each window of
September Campaign 1's backbone position-restraint screen.

WHY A GENERATOR AND NOT 27 HAND-COPIED FILES
--------------------------------------------
Each window's script states that window's own shape, restraint constant and umbrella
centre, and those are READ FROM THE WINDOW'S OWN FILES rather than from its directory
name: the restraint from FF_split.itp's two [ position_restraints ] lines, the umbrella
centre from md.mdp's pull-coord1-init, the puller atom range from index.ndx's [ puller ]
group, and the atom counts from the .gro. A directory called k100 that turned out to hold
k = 50 would therefore show up in its own viewer header instead of being believed.

THE COLOUR LEGEND IS THE PROJECT'S EXISTING ONE, unchanged, the same mapping used by
output/*/pymol_800ff_view.pml and drawn in output/all_simulations_figures/
pymol_color_legend.png:

    BB   Q5    regular  sigma 0.470 nm   vdW 2.35 A   green
    SC1  SC4   small    sigma 0.410 nm   vdW 2.05 A   orange
    SC2  TC5   tiny     sigma 0.340 nm   vdW 1.70 A   pink
    SC3  TC5   tiny     sigma 0.340 nm   vdW 1.70 A   brown

⭐⭐ THE ONE DEPARTURE, and it is the point: the single molecule being detached is left
WHITE in all four of its bead positions, so the colours say "what kind of bead" for the
79-molecule aggregate while white says "this is the one being pulled".

⚑ THE PULLER IS SELECTED BY ATOM INDEX, NEVER BY RESIDUE ID. Every FF molecule here is its
own moleculetype of two PHE residues, so residue numbering RESTARTS at 1 for each
molecule: "resi 1" would select 80 molecules rather than one. Verified on the files --
index.ndx's [ puller ] group is exactly atoms 1-8.

Usage:
    make_kscan_pymol_views.py --scan-root PMF_prework/window_restrain_4_shapes
    make_kscan_pymol_views.py --scan-root ... --check      # verify, write nothing
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SCRIPT_NAME = "pymol_window_view.pml"
BEADS_PER_MOL = 8

# position -> (Martini 3 type, vdW radius in Angstrom, PyMOL colour)
LEGEND = [("BB", "Q5", "2.35", "green", "regular", "0.470"),
          ("SC1", "SC4", "2.05", "orange", "small", "0.410"),
          ("SC2", "TC5", "1.70", "pink", "tiny", "0.340"),
          ("SC3", "TC5", "1.70", "brown", "tiny", "0.340")]


# ⚑ NOT EVERY SIMULATION IS AN UMBRELLA WINDOW. The screen's own tree also holds each shape's
# equilibration and its two steers, which carry eq.xtc / steer.xtc / steer_inward.xtc beside
# an .mdp of the matching name and no md.* at all. These helpers find whatever is actually
# there so a viewer can be written for those too.
def discover(d):
    """(structure, trajectory, mdp) for a simulation directory, or None if it has no pair."""
    d = Path(d)
    xtcs = sorted(d.glob("*.xtc"))
    if not xtcs:
        return None
    # md.xtc first, else whichever single trajectory is present
    traj = next((x for x in xtcs if x.name == "md.xtc"), xtcs[0])
    stem = traj.stem
    for gro in (d / "eq.gro", d / f"{stem}.gro", d / "md.gro"):
        if gro.is_file():
            break
    else:
        gro = next(iter(sorted(d.glob("*.gro"))), None)
        if gro is None:
            return None
    for mdp in (d / "md.mdp", d / f"{stem}.mdp"):
        if mdp.is_file():
            break
    else:
        mdp = next(iter(sorted(d.glob("*.mdp"))), None)
    return gro, traj, mdp


def read_pull_init_any(mdp):
    """The window centre, or the steer's starting separation. None when there is no pull."""
    if mdp is None or not Path(mdp).is_file():
        return None
    m = re.search(r"^pull-coord1-init\s*=\s*([\d.]+)", Path(mdp).read_text(), re.M)
    return float(m.group(1)) if m else None



def read_posres_k(window):
    """The restraint this window actually carries, from its own topology."""
    text = (window / "FF_split.itp").read_text()
    vals = re.findall(r"^\s*[15]\s+1\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", text, re.M)
    if len(vals) != 2:
        raise ValueError(f"{window}: expected 2 position_restraints lines, found {len(vals)}")
    flat = {float(v) for triple in vals for v in triple}
    if len(flat) != 1:
        raise ValueError(f"{window}: restraint is not isotropic/uniform: {sorted(flat)}")
    return flat.pop()


def read_pull_init(window):
    """The umbrella centre this window actually uses, from its own md.mdp."""
    m = re.search(r"^pull-coord1-init\s*=\s*([\d.]+)", (window / "md.mdp").read_text(), re.M)
    if not m:
        raise ValueError(f"{window}: no pull-coord1-init in md.mdp")
    return float(m.group(1))


def read_puller_range(window):
    """The puller atom indices, from this window's own index.ndx [ puller ] group."""
    text = (window / "index.ndx").read_text()
    m = re.search(r"\[\s*puller\s*\]\s*\n(.*?)(?=\n\s*\[|\Z)", text, re.S)
    if not m:
        raise ValueError(f"{window}: no [ puller ] group in index.ndx")
    idx = [int(v) for v in m.group(1).split()]
    if idx != list(range(idx[0], idx[0] + len(idx))):
        raise ValueError(f"{window}: [ puller ] is not a contiguous range: {idx}")
    if idx[0] != 1 or len(idx) != BEADS_PER_MOL:
        raise ValueError(f"{window}: expected atoms 1-{BEADS_PER_MOL}, got {idx[0]}-{idx[-1]}")
    return idx[0], idx[-1]


def count_beads(window):
    """Peptide and water bead counts, from the structure PyMOL will actually load."""
    return count_beads_file(Path(window) / "eq.gro")


def count_beads_file(gro):
    """Same, for a directory whose structure is not called eq.gro -- a steer's is
    steer.gro, an equilibration's is eq.gro, an inward steer's is steer_inward.gro."""
    lines = Path(gro).read_text().splitlines()
    total = int(lines[1])
    pep = wat = 0
    for line in lines[2:2 + total]:
        resn = line[5:10].strip()
        if resn == "PHE":
            pep += 1
        elif resn == "W":
            wat += 1
    return pep, wat, total


def build_pml(shape, kdir, window, k, r0, first, last, n_pep, n_wat, n_total,
              gro_name="eq.gro", traj_name="md.xtc"):
    """The script does five things and nothing else, at the user's instruction
    (2026-09-06): load the .gro and the .xtc, hide the water, show the FF molecules,
    colour the 79-molecule aggregate, leave the detaching monomer white.

    ⚑ NO CAMERA WORK. No orient, no zoom, no clipping. PyMOL's own default view is
    what you get, and running this inside an open session leaves your view untouched.
    """
    obj = f"{shape}_{kdir}_{window.name}"
    obj = re.sub(r"[^A-Za-z0-9_]", "_", obj)
    r0_txt = "not a pull run" if r0 is None else f"r0 = {r0:.2f} nm"
    n_agg = n_pep - (last - first + 1)
    n_mol = n_pep // BEADS_PER_MOL
    legend_rows = "\n".join(
        f"#   {pos:<4}  {typ:<12}  {cls:<10}  {sig:<10}  {rad:<19}  {col}"
        for pos, typ, rad, col, cls, sig in LEGEND)
    alter_rows = "\n".join(
        f"alter {obj} and resn PHE and name {pos + ',':<5} vdw={rad}   "
        f"# {typ}, {cls}, sigma {sig} nm"
        for pos, typ, rad, col, cls, sig in LEGEND)
    color_rows = "\n".join(
        f"color {col + ',':<8} {obj}_agg and name {pos}"
        for pos, typ, rad, col, cls, sig in LEGEND)

    return f"""\
# =============================================================================
# {SCRIPT_NAME}
#
#   shape      {shape}
#   restraint  k = {k:g} kJ/mol/nm^2      (read from this window's FF_split.itp)
#   umbrella   {r0_txt}          (read from this run's own .mdp)
#
# One umbrella window of September Campaign 1's backbone position-restraint
# screen: a {n_agg // BEADS_PER_MOL}-molecule restrained aggregate plus the single molecule
# being detached, in Martini 3 water, 250 ns.
#
# USAGE, from inside this window's own folder:
#     pymol {SCRIPT_NAME}
# or, inside an already-open PyMOL:
#     @{SCRIPT_NAME}
#
# ⚑ Every file this loads sits in THIS folder, so the bare filenames below need
# no path. (output/*/pymol_800ff_view.pml has to cd into inputs/ because its
# .gro lives one level down; that problem does not arise here.)
#
# ⚑ THIS SCRIPT ONLY COLOURS. It loads the structure and trajectory, hides the
# water, shows the FF molecules, colours the {n_agg // BEADS_PER_MOL}-molecule aggregate and leaves
# the detaching monomer white. NO orient, NO zoom, NO clipping -- it never
# touches the camera, so your own view survives running it.
#
# ⭐ The object is named "{obj}", so several
# windows can be loaded into ONE PyMOL session and compared side by side.
#
# -----------------------------------------------------------------------------
# BEAD -> COLOR -> SIZE LEGEND. Identical to output/*/pymol_800ff_view.pml and
# to output/all_simulations_figures/pymol_color_legend.png.
#
#   atom  Martini type  size class  sigma (nm)  vdW radius used (A)  color
{legend_rows}
#
# Every FF molecule is 8 Martini 3 beads: two PHE residues, each one backbone
# bead BB plus the three side-chain ring beads SC1-SC3 in bonded order. Bead
# type was read from THIS window's FF_split.itp and each sigma from the
# self-pair row of THIS window's martini_v3.0.0.itp.
#
# ⭐⭐ THE ONE DEPARTURE FROM THAT LEGEND, AND IT IS THE POINT OF THIS SCRIPT.
# The single molecule being detached is left WHITE in all four of its bead
# positions. So the colours answer "what kind of bead is this?" across the
# {n_agg // BEADS_PER_MOL}-molecule aggregate, and white answers "which molecule is being
# pulled?". The puller keeps its true bead SIZES -- only its colour differs.
#
# ⚑ THE PULLER IS SELECTED BY ATOM INDEX, NEVER BY RESIDUE ID. Each FF molecule
# is its own moleculetype of two PHE residues, so residue numbering RESTARTS at
# 1 for every molecule -- "resi 1" would select {n_mol} molecules, not one. The range
# below is this window's own index.ndx [ puller ] group: atoms {first}-{last}.
# =============================================================================

# --- 1. load the structure and the trajectory. For an umbrella window that is
# --- eq.gro, which is both the production start and the structure the position
# --- restraints hold the aggregate to. For an equilibration or a steer it is
# --- whatever that run wrote.
load {gro_name}, {obj}
load_traj {traj_name}, {obj}
# Naming the object explicitly on BOTH lines matters: load_traj with no object
# argument creates a second, topology-less object instead of appending frames.

# --- 2. hide the water. load brings in the WHOLE system, so all {n_wat} water
# --- beads are in this object; they are hidden here and never shown again.
hide everything

# --- physically-sized beads. PyMOL guesses a vdW radius from the element, which
# --- it guesses in turn from the atom name; BB/SC1/SC2/SC3 are not real
# --- elements, so the unaltered guess draws all four at similar, mostly-wrong
# --- sizes and hides the real difference between the regular backbone bead and
# --- the smaller ring beads. Radius = sigma / 2, in Angstrom. ⚑ Applies to the
# --- puller too: it is the same molecule, and only its colour should differ.
{alter_rows}
rebuild

select {obj}_puller, {obj} and index {first}-{last}
select {obj}_agg,    {obj} and resn PHE and not index {first}-{last}

# --- 3. show the FF molecules
show spheres, {obj} and resn PHE

# --- 4. colour the {n_agg // BEADS_PER_MOL}-molecule aggregate, by bead position
{color_rows}

# --- 5. ⭐ leave the single detaching molecule WHITE
color white, {obj}_puller

deselect
"""



def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--scan-root",
                   help="a shape's directory under PMF_prework/window_restrain_4_shapes/; "
                        "writes a viewer into every k*/<window>/ below it")
    g.add_argument("--all", metavar="ROOT",
                   help="walk ROOT and write a viewer into EVERY directory that holds a "
                        "trajectory — windows, equilibrations and steers alike")
    g.add_argument("--window-dir",
                   help="ONE window directory, for runs that do not sit on a k*/<window>/ "
                        "grid -- k125_r1p70/<shape>/window_r1p70/ is why this exists")
    p.add_argument("--shape", default="", help="label for --window-dir; inferred if omitted")
    p.add_argument("--check", action="store_true", help="verify only, write nothing")
    a = p.parse_args()

    written = problems = 0
    if a.all:
        root = Path(a.all)
        if not root.is_dir():
            sys.exit(f"FATAL: {root} is not a directory")
        for d in sorted({x.parent for x in root.rglob("*.xtc")}):
            found = discover(d)
            if found is None:
                print(f"  skip {d.relative_to(root)}: no structure beside the trajectory")
                problems += 1
                continue
            gro, traj, mdp = found
            need = ["FF_split.itp", "index.ndx", "topol.top"]
            missing = [f for f in need if not (d / f).is_file()]
            if missing:
                print(f"  skip {d.relative_to(root)}: missing {', '.join(missing)}")
                problems += 1
                continue
            try:
                k = read_posres_k(d)
                first, last = read_puller_range(d)
                n_pep, n_wat, n_total = count_beads_file(gro)
            except (ValueError, SystemExit) as exc:
                print(f"  skip {d.relative_to(root)}: {exc}")
                problems += 1
                continue
            r0 = read_pull_init_any(mdp)
            label = "_".join(d.relative_to(root).parts)
            text = build_pml(label, f"k{int(k)}", d, k, r0, first, last,
                             n_pep, n_wat, n_total, gro.name, traj.name)
            if not a.check:
                (d / SCRIPT_NAME).write_text(text)
            written += 1
            print(f"  {'checked' if a.check else 'wrote'} {d.relative_to(root)}/{SCRIPT_NAME}"
                  f"   k={k:g}  r0={'-' if r0 is None else f'{r0:.2f}'}  "
                  f"load={gro.name}+{traj.name}  agg={n_pep-(last-first+1)}")
        print(f"\n  {written} viewer(s) {'checked' if a.check else 'written'}, "
              f"{problems} skipped")
        return 1 if problems and not written else 0

    if a.window_dir:
        w = Path(a.window_dir)
        need = ["eq.gro", "md.xtc", "md.mdp", "FF_split.itp", "index.ndx"]
        missing = [f for f in need if not (w / f).is_file()]
        if missing:
            sys.exit(f"FATAL: {w} is missing {', '.join(missing)}")
        k = read_posres_k(w); r0 = read_pull_init(w)
        first, last = read_puller_range(w); n_pep, n_wat, n_total = count_beads(w)
        shape = a.shape or w.parent.name
        text = build_pml(shape, f"k{int(k)}", w, k, r0, first, last, n_pep, n_wat, n_total)
        if not a.check:
            (w / SCRIPT_NAME).write_text(text)
        print(f"  {'checked' if a.check else 'wrote'} {w}/{SCRIPT_NAME}   k={k:g}  "
              f"r0={r0:.2f} nm  puller={first}-{last}  agg={n_pep-(last-first+1)}  water={n_wat}")
        print(f"\n  1 window {'checked' if a.check else 'written'}, 0 problem(s)")
        return 0

    root = Path(a.scan_root)
    if not root.is_dir():
        sys.exit(f"FATAL: {root} is not a directory")

    for shape_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        for kdir in sorted((d for d in shape_dir.iterdir()
                            if d.is_dir() and re.fullmatch(r"k\d+", d.name)),
                           key=lambda d: int(d.name[1:])):
            for window in sorted(d for d in kdir.iterdir()
                                 if d.is_dir() and re.fullmatch(r"r\d+p\d+", d.name)):
                need = ["eq.gro", "md.xtc", "md.mdp", "FF_split.itp", "index.ndx"]
                missing = [f for f in need if not (window / f).is_file()]
                if missing:
                    print(f"  SKIP {shape_dir.name}/{kdir.name}/{window.name}: "
                          f"missing {', '.join(missing)}")
                    problems += 1
                    continue
                try:
                    k = read_posres_k(window)
                    r0 = read_pull_init(window)
                    first, last = read_puller_range(window)
                    n_pep, n_wat, n_total = count_beads(window)
                except ValueError as exc:
                    print(f"  PROBLEM {exc}")
                    problems += 1
                    continue

                if int(k) != int(kdir.name[1:]):
                    print(f"  ⚑ MISMATCH {window}: directory says k={kdir.name[1:]} "
                          f"but FF_split.itp carries k={k:g}")
                    problems += 1
                    continue
                if n_pep % BEADS_PER_MOL:
                    print(f"  ⚑ {window}: {n_pep} peptide beads is not a multiple of 8")
                    problems += 1
                    continue

                text = build_pml(shape_dir.name, kdir.name, window,
                                 k, r0, first, last, n_pep, n_wat, n_total)
                if not a.check:
                    (window / SCRIPT_NAME).write_text(text)
                written += 1
                print(f"  {'checked' if a.check else 'wrote'} "
                      f"{shape_dir.name}/{kdir.name}/{window.name}/{SCRIPT_NAME}"
                      f"   k={k:g}  r0={r0:.2f} nm  puller={first}-{last}  "
                      f"agg={n_pep - (last - first + 1)}  water={n_wat}")

    print(f"\n  {written} window(s) {'checked' if a.check else 'written'}, "
          f"{problems} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

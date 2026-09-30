# =============================================================================
# pymol_ff21E_view.pml  (martini_long_simulations/FF_martini21E)
#
# Visualizes a long diphenylalanine trajectory (MARTINI 2.1-E -- a reference
# force field, not Martini 3) as spheres, colored by bead POSITION. Same
# script family as FF_self_assembly_PMF's default Martini-3-stock script;
# only the per-position vdW sizes differ, because Martini 2.1 defines its
# own bead sizes independently of Martini 3 -- see the legend and the
# derivation note below, this is not a case of reusing Martini 3 numbers.
# Same bead types/sizes as sixff_panel_800mol/run5_martini21E's script
# (same force field, same molecule) -- only the file layout differs below.
#
# THIS SAME FILE is placed, unmodified, in all four of this system's
# sibling run folders:
#   FF_martini21E/step0_1.25/FF1200/   (1200 molecules, ~1.25 us)
#   FF_martini21E/step0_1.25/FF1600/   (1600 molecules, ~1.25 us)
#   FF_martini21E/step0_5/FF1200/      (1200 molecules, ~5 us)
#   FF_martini21E/step0_5/FF1600/      (1600 molecules, ~5 us)
# Their FF_cg.itp and martini_v2.1.itp are byte-identical across all four
# (checked directly, 2026-08-28), so the color/size legend below is exactly
# the same regardless of which one you open -- nothing needs editing when
# switching between them, unlike the sixff_panel_800mol scripts.
#
# Usage: this file already sits in the same folder as its own md.gro/md.xtc
# (no "inputs" subfolder here, unlike FF_self_assembly_PMF's test runs).
# From that folder:
#   pymol pymol_ff21E_view.pml         # opens PyMOL and runs everything here
# or, inside an already-open PyMOL: File > Run Script... (select this file),
# or type at the PyMOL command line:  @pymol_ff21E_view.pml
#
# -----------------------------------------------------------------------------
# BEAD -> COLOR -> SIZE LEGEND (the mapping to remember)
#
# Colors are by POSITION (BB/SC1/SC2/SC3) -- the same convention as every
# other script in this family, so the same color always means the same
# position; only what occupies that position changes between force fields.
#
#   atom  Martini type  size class  sigma (nm)  vdW radius used (A)  color
#   BB    Qd or Qa      regular     0.470       2.35                 green
#   SC1   SC4 (M2.1)     small      0.430       2.15                 orange
#   SC2   SC4 (M2.1)     small      0.430       2.15                 pink
#   SC3   SC4 (M2.1)     small      0.430       2.15                 brown
#
# BB is Qd (charge +1) on this dipeptide's N-terminal PHE and Qa (charge -1)
# on its C-terminal PHE -- Martini 2.1 uses two DIFFERENT type names for the
# two termini, unlike Martini 3's stock script where both share one type
# name (Q5). Both have the same sigma (0.470 nm, confirmed from their own
# self-pair rows), so this makes no visible difference here; BB is colored
# and sized uniformly regardless of terminus, same as every other script.
#
# MARTINI 2.1 IS NOT MARTINI 3 -- do not reuse the stock script's numbers.
# Its ring bead is also named "SC4", but that is a same-looking label on a
# DIFFERENT, independently-defined force field: Martini 2.1's SC4 sigma is
# 0.430 nm, not Martini 3's 0.410 nm. Also, martini_v2.1.itp expresses
# nonbonded parameters as C6/C12 (comb-rule 1 in its own [ defaults ]
# section), not sigma/epsilon like Martini 3 -- sigma was recovered as
# (C12/C6)^(1/6) from the file's own SC4-SC4 row (C6=0.066375,
# C12=0.00041957 kJ/mol, both in the file's own nonbond_params), giving
# 0.4301 nm, which matches that same row's own comment "s=0.43" exactly.
# =============================================================================

# --- files -------------------------------------------------------------
# md.gro and md.xtc are already in the SAME folder as this script (unlike
# FF_self_assembly_PMF's test runs, which split the .gro into an "inputs"
# subfolder) -- no subdirectory-crossing "load" is needed here, so this
# does not need the cd-into-inputs workaround the other scripts in this
# family use. Both lines below are already the known-safe bare-filename
# form on Mac PyMOL (see the other scripts' comments for why that matters).
load md.gro, ff21E
load_traj md.xtc, ff21E
# naming the object explicitly (", ff21E") on BOTH lines matters: load_traj
# given with no object argument creates a second, separate, topology-less
# object instead of appending frames to the structure just loaded above.

hide everything
# "load"/"load_traj" always load the WHOLE system -- every water bead
# (resn W) is already in this object now, just hidden by the line above and
# never re-shown below. To look at water later:  show spheres, resn W

# physically-sized beads, per bead position: PyMOL guesses each atom's vdW
# radius from its element, guessed in turn from the atom name -- BB/SC1/
# SC2/SC3 are not real elements, so the unaltered guess renders all four
# bead types at similar, mostly-wrong sizes. Radius used = sigma / 2, in
# Angstrom (sigma in nm x 10 / 2); see the legend above for where each sigma
# comes from. Must run before "show spheres" below.
alter resn PHE and name BB,  vdw=2.35   # Qd/Qa, regular,    sigma=0.470 nm
alter resn PHE and name SC1, vdw=2.15   # SC4 (M2.1), small, sigma=0.430 nm
alter resn PHE and name SC2, vdw=2.15   # SC4 (M2.1), small, sigma=0.430 nm
alter resn PHE and name SC3, vdw=2.15   # SC4 (M2.1), small, sigma=0.430 nm

show spheres, resn PHE

# color by bead position -- see the legend above
color green,  resn PHE and name BB    # backbone
color orange, resn PHE and name SC1   # side-chain bead 1
color pink,   resn PHE and name SC2   # side-chain bead 2
color brown,  resn PHE and name SC3   # side-chain bead 3

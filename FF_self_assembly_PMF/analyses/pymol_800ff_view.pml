# =============================================================================
# pymol_800ff_view.pml
#
# Visualizes an 800-FF held-out test trajectory (diphenylalanine, Martini 3)
# as spheres, colored by Martini bead type.
#
# Usage: put this script in the run's "test" folder -- the one that directly
# contains md.xtc, with the .gro one level down in its own "inputs"
# subfolder (test/inputs/ff800_start.gro). That is how every 800-FF test run
# is laid out on the server; edit the two load lines below if your local copy
# differs. Then, from that folder:
#   pymol pymol_800ff_view.pml         # opens PyMOL and runs everything here
# or, inside an already-open PyMOL: File > Run Script... (select this file),
# or type at the PyMOL command line:  @pymol_800ff_view.pml
#
# -----------------------------------------------------------------------------
# BEAD -> COLOR -> SIZE LEGEND (the mapping to remember)
#
#   atom  Martini type  size class  sigma (nm)  vdW radius used (A)  color
#   BB    Q5            regular     0.470       2.35                 green
#   SC1   SC4           small       0.410       2.05                 orange
#   SC2   TC5           tiny        0.340       1.70                 pink
#   SC3   TC5           tiny        0.340       1.70                 brown
#
# Every FF residue is 4 Martini 3 beads: BB is the backbone, SC1-SC3 are the
# three beads of the phenylalanine side-chain ring, in bonded order. Atom
# name -> Martini type is read from this project's own FF_cg.itp (identical
# in every 800-FF test run); sigma per type is read from the self-pair
# (type, type) row of that run's own nonbond_params, e.g.
# martini_v3.0.0_optimized.itp -- sigma is never trained in this project, so
# this holds for every run regardless of which parameter set it tests.
# =============================================================================

# --- files: edit these if your local layout differs ------------------------
# (server convention is "ff800_start.gro", not "ffstart800_start.gro")
# PyMOL's "load" does not reliably resolve a relative path with a
# subdirectory component ("inputs/ff800_start.gro" failed on Mac PyMOL,
# 2026-08-28) -- only a bare filename in PyMOL's current directory is known
# to work, so this cd's into inputs/ for that one load and back out again.
cd inputs
load ff800_start.gro, ff800
cd ..
load_traj md.xtc, ff800
# naming the object explicitly (", ff800") on BOTH lines matters: load_traj
# given with no object argument creates a second, separate, topology-less
# object instead of appending frames to the structure just loaded above.

hide everything
# "load"/"load_traj" always load the WHOLE system -- every water bead
# (resn W) is already in this object now, just hidden by the line above and
# never re-shown below. To look at water later:  show spheres, resn W

# physically-sized beads, per bead type: PyMOL guesses each atom's vdW
# radius from its element, guessed in turn from the atom name -- BB/SC1/
# SC2/SC3 are not real elements, so the unaltered guess renders all four
# bead types at similar, mostly-wrong sizes and hides the real size
# difference between the regular BB bead and the smaller ring beads.
# Radius used = sigma / 2, in Angstrom (sigma in nm x 10 / 2); see the
# legend above for where each sigma comes from. Must run before
# "show spheres" below.
alter resn PHE and name BB,  vdw=2.35   # Q5,  regular, sigma=0.470 nm
alter resn PHE and name SC1, vdw=2.05   # SC4, small,   sigma=0.410 nm
alter resn PHE and name SC2, vdw=1.70   # TC5, tiny,    sigma=0.340 nm
alter resn PHE and name SC3, vdw=1.70   # TC5, tiny,    sigma=0.340 nm

show spheres, resn PHE

# color by bead type -- see the legend above
color green,  resn PHE and name BB    # backbone
color orange, resn PHE and name SC1   # side-chain bead 1
color pink,   resn PHE and name SC2   # side-chain bead 2
color brown,  resn PHE and name SC3   # side-chain bead 3

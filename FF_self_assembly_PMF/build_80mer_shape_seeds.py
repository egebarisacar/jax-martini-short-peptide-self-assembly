#!/usr/bin/env python3
"""build_80mer_shape_seeds.py -- the two hand-built 80-molecule architectures of
September Campaign 1 (campaigns/campaign_hand_built_shapes.sh).

WHAT THIS BUILDS, AND WHY ONLY TWO OF THREE
-------------------------------------------
The campaign compares three 80-molecule detachment targets: a solid SPHERE, a
hollow VESICLE, and two parallel BILAYER DISCS with a water channel between
them (40 + 40).

  * SPHERE is NOT built here. It already exists, equilibrated, with its
    Martini 2.1-E umbrella windows already run:
        PMF_prework/binding_free_energy/monomer_detachment_umbrella/solid_sphere/blob_m21E_r/
    Measured on that run's own window frame w2p20.gro: 0.623 nm^3 per molecule
    interior volume and 0.660 nm mean molecule-centre nearest-neighbour
    distance, i.e. a genuinely dense aggregate, and shape-anisotropy -0.947 on
    this project's own scale where a sphere is -1. Rebuilding it would throw
    away 38 finished windows for no gain.
  * VESICLE and BIDISC do not exist anywhere on disk, in any trajectory, at any
    molecule count. They are built here from geometry.

THE PACKING DENSITY IS MEASURED, NOT ASSUMED
--------------------------------------------
Interior volume per molecule, from the number of molecule centres within 1.0 nm
of an interior molecule, on three independent structures:

    Martini 2.1-E 800-molecule reference (run5, elongated and hollow)  0.550 nm^3
    the carved 80-molecule seed (seed_80.gro)                          0.543 nm^3
    the current 80-molecule training target (w2p80.gro)                0.537 nm^3

They agree to 0.013 nm^3, and 0.55 nm^3 is also the 540 A^3 quoted independently
in reports/architecture_review/ from the condensed-phase density. The value
drifts to 0.65 nm^3 at a 1.5 nm probe because the probe then reaches the
surface, so 0.54-0.65 nm^3 is the honest band and 0.55 is the working number.

⚑ build_blob_seed.py used 1.405 nm^3 per molecule instead, because it matched a
BOUNDING-BOX volume rather than an interior density. Its seed nonetheless ended
up dense (0.623 nm^3) after energy minimisation and the 5 ns restrained
equilibration. This script starts at the measured density, so it does not
depend on that relaxation happening again.

LEAFLET ORIENTATION IS MEASURED TOO
-----------------------------------
Backbone out, side chains in, on both faces of every wall. That is not a
modelling choice: all 22 finished held-out tests bury their side chains, the
backbone fraction of exposed area rising from 0.19 to 0.53-0.75, including the
Martini 2.1-E reference and all three published tube-forming bead swaps
(important.md Q106.4). The charges also sit on the backbone beads, Q5 +1 and
Q5 -1, with every ring bead at 0.0 (Q106.2), so a backbone-out wall is the one
with a polar face.

OUTPUT
------
.gro files in exactly build_blob_seed.py's convention, so build_detach.py and
build_detach_restrained.py take them with --carve/--source-dir unchanged.

Usage:
    python build_80mer_shape_seeds.py --report
    python build_80mer_shape_seeds.py --shape vesicle --out <path>.gro
    python build_80mer_shape_seeds.py --shape bidisc  --out <path>.gro
    python build_80mer_shape_seeds.py --measure <path>.gro
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

BEADS_PER_MOL = 8
BEAD_NAMES = ["BB", "SC1", "SC2", "SC3", "BB", "SC1", "SC2", "SC3"]
RESIDS = [1, 1, 1, 1, 2, 2, 2, 2]
BB_LOCAL = [0, 4]                 # 0-based indices of the two backbone beads
SC_LOCAL = [1, 2, 3, 5, 6, 7]     # 0-based indices of the six side-chain beads
# stock Martini 3 sigma/2 per bead POSITION, the same table the PyMOL viewer scripts and
# analyses/plot_80mer_target_shapes.py use. Needed by measure()'s vacuum-band check,
# which has to ask about bead OCCUPANCY and not bead centres.
RADIUS_BY_POSITION = {"BB": 0.235, "SC1": 0.205, "SC2": 0.170, "SC3": 0.170}
ORDER_LOCAL = ["BB", "SC1", "SC2", "SC3", "BB", "SC1", "SC2", "SC3"]

# Measured, see the module docstring. Volume occupied by one FF molecule inside
# a condensed Martini aggregate.
V_PER_MOLECULE_NM3 = 0.55
# Bilayer wall thickness. Guo et al., ACS Nano 2012, report 1.6 nm for the wall
# of their 600-peptide FF vesicle; this project's own axial-layering measurement
# found a 1.9 nm repeat on two runs and no stable repeat on any other, so 1.6 nm
# is taken from the published number rather than from that measurement
# (important.md Q111.6's withdrawal).
# ⚑⚑ CORRECTED 2026-09-03 (second pass), after the user noticed that each disc looked
# like two separate sheets in the figure. It was. Measured on the seed as built at
# WALL_NM = 1.80: bead counts in 0.10 nm slabs along the disc normal gave backbone at
# 1.20, side-chain bead 1 at 1.50, rings at 1.70-1.80, then FOUR EMPTY SLABS, then rings
# at 2.30-2.40, bead 1 at 2.60, backbone at 2.90. A 0.50 nm vacuum band down the middle
# of every wall: two monolayers, not a bilayer.
#
# The cause is arithmetic, and the fix comes from the molecule's own size. Measured on
# seed_80.gro's 80 molecules: the extent along a molecule's own backbone-to-side-chain
# axis is 0.583 +- 0.045 nm bead centre to bead centre, so 0.988 nm end to end once a
# Q5 radius (0.235) and a TC5 radius (0.170) are added. Two leaflets whose side chains
# MEET therefore put their backbone planes about 1.50 nm apart.
#
# ⭐⭐ AND THAT IS EXACTLY WHAT THE REFERENCE SHOWS. run5_martini21E's own radial profile
# has backbone maxima at r = 1.88 and 3.38 nm -- 1.50 nm apart -- with the ring maximum at
# 2.48-2.62 nm, i.e. the midpoint, 2.63. So the reference's wall is a bilayer whose side
# chains meet in the middle, and its backbone planes sit 1.50 nm apart.
#
# WALL_NM = 1.60 reproduces that: leaflet centres at +-0.40 nm from the mid-plane, so
# 0.80 nm apart, and the backbone planes 0.80 + 0.70 = 1.50 nm apart. ⭐ Guo et al.'s
# published 1.6 nm is the same number.
# ⚑ The reference's 1.80 nm is its FULL WIDTH AT HALF MAXIMUM, which includes the bead
# radii and thermal disorder. It is a profile width, not a construction parameter, and
# using it as one is what opened the gap.
WALL_NM = 1.60
# ⭐ REVISED 2026-09-03. The vesicle is designed around its LUMEN, not its wall: at
# 80 molecules a 1.6 nm wall leaves a 0.61 nm lumen holding about six water beads,
# and one FF molecule occupies 0.55 nm^3, i.e. 59 % of it -- so the puller would
# not sit AMONG the lumen waters, it would replace them. 1.10 nm buys 34 water
# beads and a 1.58:1 leaflet ratio against Guo's 1.54:1, at the cost of a 1.18 nm
# wall. See vesicle_geometry's docstring for the whole trade.
LUMEN_NM = 1.10
# The two-disc stack does NOT face that trade: its channel costs no molecules, so
# the gap is free to choose. 2.0 nm leaves 0.60 nm of water above and below a
# molecule sitting at mid-channel and keeps the two discs within twice the 1.1 nm
# van der Waals cutoff of each other, so they still interact. Beyond 2.2 nm they
# do not, and the object stops being two coupled discs.
# ⭐ REVISED 2026-09-03 to the REFERENCE'S OWN internal water compartment. Water is at or
# above half its maximum inside that wall out to r = 1.43 nm, so the compartment is
# 2.86 nm across and holds water at 0.906-1.088 x bulk.
# ⚑ THAT IS WIDER THAN TWICE THE 1.1 nm CUTOFF, so the two sides of the reference's own
# wall do NOT interact across its lumen either. The earlier "keep the gap under 2.2 nm so
# the discs stay coupled" was reasoning from a constraint the reference itself does not
# satisfy: a closed shell is held by its curvature, not by attraction across the hole.
# 2.40 nm is 84 % of the reference's 2.86 nm and keeps the object 6.00 nm tall rather than
# 6.45 nm, which keeps the umbrella's outermost window inside a 14 nm box with room to
# spare. It leaves 0.80 nm of water above and below a molecule at mid-channel, against a
# 0.47 nm water bead, so the channel is genuinely water and not a contact gap.
GAP_NM = 2.40
# Volume of one Martini water bead, derived from Guo's own vesicle: 687 beads in
# a cavity of radius 3.0 nm, i.e. 113.1 nm^3 / 687 = 0.165 nm^3 per bead.
# ⚑⚑ CORRECTED 2026-09-07. This was 0.165 nm^3, taken from Guo's vesicle as
# 113.1 nm^3 / 687 beads. That is a reported CAVITY OCCUPANCY, not the volume of a Martini
# water bead, and it is 36 % too large -- so every cavity count this file printed was low
# by that factor. MEASURED directly in this project's own Martini 3 windows (the bulk
# water density outside a 35 A sphere about the aggregate, over 27 windows):
# 0.1213-0.1221 nm^3 per bead. Independently, a W bead is 4 waters: 4 x 18 cm^3/mol over
# Avogadro's number = 0.1196 nm^3. The two agree to 1.6 %.
# ⚑ NO GEOMETRY CHANGES: radii, walls and gaps come from the measured MOLECULAR volume
# 0.55 nm^3, which is separately validated on three structures. Only the reported water
# counts move: vesicle lumen 56 -> 76, two-disc channel 217 -> 294.
V_WATER_BEAD_NM3 = 0.1215
# Distance from a molecule's own centre to its leaflet mid-plane, i.e. half a
# leaflet. One FF molecule spans about 0.8 nm end to end in Martini 3, so a
# molecule sitting in a leaflet has its centre 0.40 nm inside that face.
HALF_LEAFLET_NM = 0.40


# How the two leaflets of a THIN wall are placed. Two conventions, and they give
# different leaflet counts, so the choice is stated rather than left implicit:
#   "molecule"     centres 0.40 nm inside each face, i.e. half a molecule, exactly as
#                  in a full-thickness bilayer. In a 1.18 nm wall that puts the two
#                  leaflets' centres only 0.38 nm apart, so they interdigitate by
#                  about 0.42 nm -- which is what a thin bilayer physically is.
#   "quarter"      centres at a quarter of the wall from each face, so each leaflet is
#                  centred in its own half. Less interdigitation, but the molecules
#                  then protrude past both faces.
# "molecule" is the default because it reproduces Guo et al.'s measured leaflet ratio
# (1.58:1 against their 1.54:1, where "quarter" gives 2.08:1), and because the
# overlap it creates is resolved by the spin-relaxation sweep and then by energy
# minimisation. Measured on the built seed either way -- see --report.
LEAFLET_CONVENTION = "molecule"


def half_leaflet(wall_nm, convention=None):
    convention = convention or LEAFLET_CONVENTION
    if convention == "quarter":
        return max(0.15, min(HALF_LEAFLET_NM, wall_nm / 4.0))
    return HALF_LEAFLET_NM

DEFAULT_TEMPLATE = ("../PMF_prework/target_structures/carved_droplet/seed_80.gro")


# ------------------------------------------------------------------ file I/O
def read_gro_mols(path, n_beads=None):
    """Peptide beads only. `n_beads` truncates a solvated .gro to its first
    n_beads lines, which are the peptides in every file this project writes."""
    lines = Path(path).read_text().splitlines()
    n = int(lines[1]) if n_beads is None else int(n_beads)
    xyz = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])]
                    for l in lines[2:2 + n]])
    return xyz.reshape(-1, BEADS_PER_MOL, 3)


def write_gro(path, coords, box, title):
    n_mol = coords.shape[0]
    out = [title, f"{n_mol * BEADS_PER_MOL:5d}"]
    idx = 0
    for m in range(n_mol):
        for b in range(BEADS_PER_MOL):
            idx += 1
            out.append(f"{(m*2+RESIDS[b])%100000:5d}{'PHE':<5s}{BEAD_NAMES[b]:>5s}"
                       f"{idx%100000:5d}{coords[m,b,0]:8.3f}{coords[m,b,1]:8.3f}{coords[m,b,2]:8.3f}")
    out.append(f"{box:10.5f}{box:10.5f}{box:10.5f}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(out) + "\n")


# ------------------------------------------------------------------ geometry
def molecule_axis(template):
    """Unit vector from the backbone pair toward the side-chain beads. This is
    the axis the leaflet orientation is defined on."""
    v = template[SC_LOCAL].mean(axis=0) - template[BB_LOCAL].mean(axis=0)
    return v / np.linalg.norm(v)


def rotation_onto(a, b):
    """Rotation matrix taking unit vector a onto unit vector b (Rodrigues)."""
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-12:
        return np.eye(3) if c > 0 else -np.eye(3) + 2 * np.outer(a, a) * 0.0 - np.eye(3) * 0.0 + \
            (np.eye(3) - 2 * np.outer(a, a))
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def spin_about(axis, angle):
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def place(template, axis_u, centre, sc_direction, rng):
    """One molecule at `centre`, side chains pointing along `sc_direction`, with
    a uniformly random spin about that direction so the leaflet is not an
    artificial single-orientation crystal."""
    n = np.asarray(sc_direction, dtype=float)
    n = n / np.linalg.norm(n)
    rot = spin_about(n, rng.uniform(0.0, 2 * math.pi)) @ rotation_onto(axis_u, n)
    return (template @ rot.T) + centre


CORRIDOR_RADIUS_NM = 0.55   # half a molecule plus a bead, so the puller never overlaps


def clear_corridor(centres, directions, puller, mode, radius=CORRIDOR_RADIUS_NM):
    """Open a one-molecule-wide radial corridor along +z, so every window's starting
    structure can be BUILT rather than steered into place.

    ⭐ WHY THIS EXISTS. The windows of a detachment profile are independent equilibrium
    simulations, not frames of one trajectory that drags a molecule through the wall.
    `run_detach_pmf.py` happens to cut them from a steer, and a compressive steer into a
    solid aggregate stalls: phase 12 asked for r = 1.50 nm and reached 1.653 from a
    starting separation of 2.13, i.e. 0.48 nm of compression and no further. With a
    corridor there is nothing to compress -- each window's structure is constructed
    directly, at any radius, with no overlap and no steering at all.

    ⚑ IT IS NOT A CHEAT, IT IS WHAT A RESTRAINED SHELL WITH ONE MOLECULE REMOVED LOOKS
    LIKE. The 79 that stay behind have their backbones restrained at 1000 kJ/mol/nm^2, so
    the vacancy the puller leaves cannot close. The corridor is that vacancy, kept open
    along one radius. Report it with any result.

    No molecule is removed and none changes leaflet: 80 stay 80. A molecule sitting in the
    corridor is moved ALONG its own surface -- rotated on its own sphere for a shell, or
    pushed outward in its own plane for a disc -- so its radius or its height is exact.
    """
    centres = [np.asarray(c, dtype=float) for c in centres]
    directions = [np.asarray(d, dtype=float) for d in directions]
    z = np.array([0.0, 0.0, 1.0])
    moved = 0
    for i, c in enumerate(centres):
        if i == puller:
            continue
        perp = c - z * np.dot(c, z)
        if np.linalg.norm(perp) >= radius:
            continue
        if mode == "shell":
            # rotate on its own sphere, away from the axis, keeping |c| exact
            r = np.linalg.norm(c)
            theta = math.asin(min(1.0, (radius + 0.15) / r)) if r > radius + 0.15 else 0.6
            axis = np.array([1.0, 0.0, 0.0])
            new = spin_about(axis, theta if c[2] >= 0 else -theta) @ (z * r * np.sign(c[2] or 1.0))
            centres[i] = new
            directions[i] = new / np.linalg.norm(new) * np.sign(np.dot(directions[i], c) or 1.0)
        else:
            # push outward in its own plane, keeping z exact
            d = perp if np.linalg.norm(perp) > 1e-9 else np.array([1.0, 0.0, 0.0])
            d = d / np.linalg.norm(d)
            centres[i] = z * c[2] + d * (radius + 0.15)
        moved += 1
    return centres, directions, moved


def relax_spins(placements, template, axis_u, directions, centres, rng,
                n_angles=48, n_sweeps=4, target_nm=0.30):
    """Choose each molecule's spin about its own leaflet normal so that no bead
    lands on a neighbour's bead.

    The molecule CENTRES are fixed by the architecture and the leaflet normals
    are fixed by the backbone-out rule, so the spin is the only free coordinate,
    and it is enough. Greedy sweeps: visit the molecules in random order and give
    each the angle that maximises its smallest distance to any bead of another
    molecule, stopping once every pair clears `target_nm`.

    ⚑ Why 0.30 nm. Measured on three real structures -- the carved 80-molecule
    seed, the current training target's own window frame, and the blob's window
    frame -- NO intermolecular bead pair is closer than 0.30 nm. The hand-built
    blob seed reached 0.143 nm before energy minimisation and still worked, so
    0.30 nm is a comfortable margin rather than a hard requirement, and the
    campaign's prework minimises the structure afterwards regardless.
    """
    from scipy.spatial import cKDTree
    coords = np.array(placements, dtype=float)
    n = len(coords)
    angles = np.linspace(0.0, 2 * math.pi, n_angles, endpoint=False)
    for _ in range(n_sweeps):
        order = rng.permutation(n)
        worst = np.inf
        for i in order:
            others = np.delete(np.arange(n), i)
            tree = cKDTree(coords[others].reshape(-1, 3))
            best_angle, best_gap = None, -np.inf
            for ang in angles:
                nvec = np.asarray(directions[i], dtype=float)
                nvec = nvec / np.linalg.norm(nvec)
                rot = spin_about(nvec, ang) @ rotation_onto(axis_u, nvec)
                cand = (template @ rot.T) + centres[i]
                gap = tree.query(cand, k=1)[0].min()
                if gap > best_gap:
                    best_gap, best_angle, best_cand = gap, ang, cand
                if gap >= target_nm:
                    break
            coords[i] = best_cand
            worst = min(worst, best_gap)
        if worst >= target_nm:
            break

    # ⚑ A THIN, INTERDIGITATED WALL CANNOT ALWAYS BE FIXED BY SPINNING ALONE. With a
    # 1.18 nm wall the two leaflets' centres are 0.38 nm apart and their side chains
    # point at each other, so a few molecules have no spin angle that clears their
    # opposite number. Nudge those along their own leaflet normal, by at most 0.08 nm,
    # which is small next to the 0.40 nm half-leaflet and leaves the architecture and
    # the leaflet counts exactly as designed.
    from scipy.spatial import cKDTree as _KD
    for _ in range(3):
        worst_i, worst_gap = None, np.inf
        for i in range(n):
            others = np.delete(np.arange(n), i)
            gap = _KD(coords[others].reshape(-1, 3)).query(coords[i], k=1)[0].min()
            if gap < worst_gap:
                worst_gap, worst_i = gap, i
        if worst_gap >= 0.22 or worst_i is None:
            break
        i = worst_i
        others = np.delete(np.arange(n), i)
        tree = _KD(coords[others].reshape(-1, 3))
        nvec = np.asarray(directions[i], dtype=float); nvec = nvec / np.linalg.norm(nvec)
        best = (worst_gap, coords[i])
        for shift in (-0.08, -0.04, 0.04, 0.08):
            centre = np.asarray(centres[i], dtype=float) + nvec * shift
            for ang in angles:
                rot = spin_about(nvec, ang) @ rotation_onto(axis_u, nvec)
                cand = (template @ rot.T) + centre
                gap = tree.query(cand, k=1)[0].min()
                if gap > best[0]:
                    best = (gap, cand)
        coords[i] = best[1]
    return coords


def fibonacci_sphere(n, radius):
    """n approximately equally spaced points on a sphere. The golden-angle
    spiral, which has no pole clustering and needs no lattice."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * i
    return radius * np.stack([np.cos(theta) * np.sin(phi),
                              np.sin(theta) * np.sin(phi),
                              np.cos(phi)], axis=1)


def sunflower_disc(n, radius):
    """n approximately equally spaced points inside a disc of that radius, the
    same golden-angle construction in two dimensions."""
    i = np.arange(n) + 0.5
    r = radius * np.sqrt(i / n)
    theta = math.pi * (1.0 + 5.0 ** 0.5) * i
    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)


def vesicle_geometry(n_mol=80, v_mol=V_PER_MOLECULE_NM3, lumen=LUMEN_NM):
    """Outer radius of a closed shell of n_mol molecules around a lumen of the
    given radius: (4 pi / 3) (R_out^3 - R_in^3) = n_mol * v_mol, R_in = lumen.

    ⚑ THE LUMEN IS THE DESIGN INPUT AND THE WALL IS WHAT IS LEFT OVER. That is
    the opposite of the first design, which fixed the wall at Guo et al.'s
    published 1.6 nm and got whatever lumen remained -- 0.61 nm, holding about
    six water beads, which one FF molecule would more than fill. At 80 molecules
    the shell's own volume is the whole budget, so a lumen large enough to
    surround a molecule with water HAS to be paid for out of the wall:

        lumen 0.61 nm -> wall 1.60 nm, 6 water beads, leaflets 61/19 = 3.2:1
        lumen 1.10 nm -> wall 1.18 nm, 34 water beads, leaflets 49/31 = 1.58:1
        lumen 1.40 nm -> wall 0.97 nm, 70 water beads, leaflets 46/34 = 1.35:1

    Guo's 600-peptide vesicle has a 1.6 nm wall, 687 water beads and 364/236 =
    1.54:1. ⭐ Note that the leaflet ratio gets BETTER as the lumen grows, and
    1.10 nm lands on 1.58:1, almost exactly Guo's. The wall is the casualty: at
    1.18 nm the two leaflets interdigitate by about 0.4 nm, since one FF
    molecule is about 0.8 nm end to end.

    ⚑ This is the trade this campaign cannot avoid at 80 molecules. State it
    with any result from the vesicle arm.
    """
    target = 3.0 * n_mol * v_mol / (4.0 * math.pi)
    r_out = (lumen ** 3 + target) ** (1.0 / 3.0)
    return r_out, lumen


def build_vesicle(template, axis_u, rng, n_mol=80, v_mol=V_PER_MOLECULE_NM3,
                  lumen=LUMEN_NM, box=14.0, corridor=False):
    r_out, r_in = vesicle_geometry(n_mol, v_mol, lumen)
    wall = r_out - r_in
    hl = half_leaflet(wall)
    r_out_c = r_out - hl                   # outer-leaflet molecule centres
    r_in_c = r_in + hl                     # inner-leaflet molecule centres
    a_out = 4 * math.pi * r_out_c ** 2
    a_in = 4 * math.pi * r_in_c ** 2
    n_out = int(round(n_mol * a_out / (a_out + a_in)))
    n_in = n_mol - n_out

    coords, centres, directions = [], [], []
    for c in fibonacci_sphere(n_out, r_out_c):
        # outer leaflet: side chains point INWARD, backbone faces the solvent
        coords.append(place(template, axis_u, c, -c, rng))
        centres.append(c); directions.append(-c)
    for c in fibonacci_sphere(n_in, r_in_c):
        # inner leaflet: side chains point OUTWARD into the same hydrophobic
        # core, backbone faces the lumen
        coords.append(place(template, axis_u, c, +c, rng))
        centres.append(c); directions.append(+c)
    moved = 0
    if corridor:
        z = np.array([0.0, 0.0, 1.0])
        outer = list(range(n_out))
        puller = max(outer, key=lambda i: np.dot(np.asarray(centres[i]) / r_out_c, z))
        centres, directions, moved = clear_corridor(centres, directions, puller, "shell")
        order = [puller] + [i for i in range(len(centres)) if i != puller]
        centres = [centres[i] for i in order]; directions = [directions[i] for i in order]
        coords = [place(template, axis_u, centres[i], directions[i], rng)
                  for i in range(len(centres))]
    coords = relax_spins(coords, template, axis_u, directions, centres, rng)
    coords = coords - coords.reshape(-1, 3).mean(axis=0) + box / 2.0
    info = {"r_out_nm": r_out, "r_in_nm": r_in, "wall_nm": wall,
            "corridor_molecules_moved": moved,
            "n_outer": n_out, "n_inner": n_in,
            "leaflet_ratio": n_out / max(n_in, 1),
            "leaflet_area_per_molecule_nm2": a_out / n_out,
            "lumen_volume_nm3": 4.0 / 3.0 * math.pi * r_in ** 3,
            # the pull coordinate is measured to the centre of the other 79
            # molecules, which for a shell is its own centre
            "r_start_outer_leaflet_nm": r_out_c,
            "water_clearance_around_puller_nm": r_in - 0.40}
    info["lumen_water_beads"] = info["lumen_volume_nm3"] / V_WATER_BEAD_NM3
    info["lumen_water_beads_left_with_puller_inside"] = max(
        0.0, info["lumen_volume_nm3"] - v_mol) / V_WATER_BEAD_NM3
    return coords, info


# ---------------------------------------------------------------- solid torus
# ⚑ A SOLID TORUS, NOT A TOROIDAL VESICLE. The dough is filled with peptide; the water is
# in the CENTRAL HOLE only. That is the object the user asked for on 2026-09-07, and it is
# a different thing from Guo's "toroid vesicle", which is a closed bilayer wrapped round a
# tube and has water inside the dough as well. At 80 molecules the vesicle version is
# impossible -- the ring closes on itself for any lumen above 0.24 nm -- while this one is
# comfortable: at Guo's own 1.60 nm dough the hole comes out 2.68 nm in radius.
#
# ⚑ AND IT IS A MICELLE CROSS-SECTION, NOT A BILAYER. Every molecule points its side chains
# inward, toward the rope's own centre-line, so the backbone faces solvent everywhere and
# the rings fill the core. There is no inner aqueous face, which is what distinguishes it
# from the vesicle and the two discs.
TORUS_ROPE_NM = 1.60          # dough thickness; Guo's published bilayer value


def torus_geometry(n_mol=80, v_mol=V_PER_MOLECULE_NM3, rope=TORUS_ROPE_NM):
    """Solid torus of rope radius a: volume 2 pi^2 R a^2 fixes the ring radius R."""
    a = rope / 2.0
    R = n_mol * v_mol / (2.0 * math.pi ** 2 * a ** 2)
    return R, a


def torus_points(n, R, r_c):
    """Area-uniform points on the tube of radius r_c about a centre-line circle of radius
    R, with the inward normal at each. ⚑ The area element is (R + r_c cos theta) dtheta
    dphi, so theta MUST be drawn from that weighting; sampling it uniformly would crowd
    the inner equator, which is the smaller circumference."""
    th = np.linspace(0.0, 2.0 * math.pi, 4001)
    w = R + r_c * np.cos(th)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(th))])
    cdf /= cdf[-1]
    u = (np.arange(n) + 0.5) / n
    theta = np.interp(u, cdf, th)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    # ⚑ THE RING LIES IN THE x-z PLANE, with the doughnut's symmetry axis along y. That is
    # not arbitrary: every cross-section figure in this project slices on y and draws x
    # against z, so a ring built in the x-y plane would be cut TWICE and show as two small
    # blobs of dough instead of a doughnut. Built this way, the same slice cuts the
    # equatorial plane and shows the whole annulus.
    yhat = np.array([0.0, 1.0, 0.0])
    pts, dirs = [], []
    for i, tt in enumerate(theta):
        f = (i * golden) % (2.0 * math.pi)
        c_hat = np.array([math.cos(f), 0.0, math.sin(f)])
        radial = math.cos(tt) * c_hat + math.sin(tt) * yhat
        pts.append(R * c_hat + r_c * radial)
        dirs.append(-radial)                     # side chains point at the centre-line
    return np.array(pts), np.array(dirs)


def build_torus(template, axis_u, rng, n_mol=80, v_mol=V_PER_MOLECULE_NM3,
                rope=TORUS_ROPE_NM, box=14.0):
    R, a = torus_geometry(n_mol, v_mol, rope)
    hl = half_leaflet(rope)
    r_c = max(a - hl, 0.05)                      # molecule CENTRES sit one half-leaflet in
    pts, dirs = torus_points(n_mol, R, r_c)
    coords = [place(template, axis_u, p, d, rng) for p, d in zip(pts, dirs)]
    coords = relax_spins(coords, template, axis_u, list(dirs), list(pts), rng)
    coords = coords - coords.reshape(-1, 3).mean(axis=0) + box / 2.0
    hole = R - a
    hole_vol = math.pi * hole ** 2 * (2.0 * a) if hole > 0 else 0.0
    info = {"ring_radius_R_nm": R, "rope_radius_a_nm": a, "rope_thickness_nm": rope,
            "hole_radius_nm": hole,
            "hole_is_a_through_channel_open_to_bulk": True,
            "hole_volume_nm3": hole_vol,
            "hole_water_beads": hole_vol / V_WATER_BEAD_NM3,
            "object_diameter_nm": 2.0 * (R + a),
            "object_height_nm": 2.0 * a,
            "surface_area_nm2": 4.0 * math.pi ** 2 * R * a,
            "surface_area_per_molecule_nm2": 4.0 * math.pi ** 2 * R * a / n_mol,
            "molecules_per_nm_of_ring": n_mol / (2.0 * math.pi * R),
            "dough_thickness_in_molecule_lengths": rope / 1.196,
            # the pull coordinate is measured to the centre of the other n-1 molecules,
            # which for a ring is the ring's own centre -- so r_start is R + a, the outer
            # equator, not a in-dough distance
            "r_start_outer_equator_nm": R + a}
    return coords, info


def bidisc_geometry(n_mol=80, v_mol=V_PER_MOLECULE_NM3, wall=WALL_NM, gap=GAP_NM):
    per_disc = n_mol // 2
    area = per_disc * v_mol / wall
    radius = math.sqrt(area / math.pi)
    return radius, area, per_disc


def build_bidisc(template, axis_u, rng, n_mol=80, v_mol=V_PER_MOLECULE_NM3,
                 wall=WALL_NM, gap=GAP_NM, box=14.0, corridor=False):
    radius, area, per_disc = bidisc_geometry(n_mol, v_mol, wall, gap)
    per_leaflet = per_disc // 2
    # z = 0 is the middle of the water channel. Each disc spans gap/2 .. gap/2+wall
    # from it, and its two leaflet mid-planes sit HALF_LEAFLET_NM inside each face.
    z_inner = gap / 2.0 + HALF_LEAFLET_NM              # leaflet facing the channel
    z_outer = gap / 2.0 + wall - HALF_LEAFLET_NM       # leaflet facing bulk water
    coords, centres, directions = [], [], []
    for sign in (+1.0, -1.0):
        for z, sc_sign in ((sign * z_inner, +sign), (sign * z_outer, -sign)):
            # side chains always point toward that disc's own mid-plane, so the
            # phenyls meet in the middle of the wall and both faces are backbone
            for xy in sunflower_disc(per_leaflet, radius - HALF_LEAFLET_NM):
                centre = np.array([xy[0], xy[1], z])
                coords.append(place(template, axis_u, centre, [0.0, 0.0, sc_sign], rng))
                centres.append(centre); directions.append([0.0, 0.0, sc_sign])
    moved = 0
    if corridor:
        z = np.array([0.0, 0.0, 1.0])
        top_outer = [i for i, c in enumerate(centres)
                     if np.asarray(c)[2] > gap / 2.0 + wall / 2.0]
        puller = min(top_outer, key=lambda i: np.linalg.norm(np.asarray(centres[i])[:2]))
        centres, directions, moved = clear_corridor(centres, directions, puller, "disc")
        order = [puller] + [i for i in range(len(centres)) if i != puller]
        centres = [centres[i] for i in order]; directions = [directions[i] for i in order]
        coords = [place(template, axis_u, centres[i], directions[i], rng)
                  for i in range(len(centres))]
    coords = relax_spins(coords, template, axis_u, directions, centres, rng)
    coords = coords - coords.reshape(-1, 3).mean(axis=0) + box / 2.0
    channel = math.pi * radius ** 2 * gap
    info = {"disc_radius_nm": radius, "disc_face_area_nm2": area,
            "molecules_per_disc": per_disc, "molecules_per_leaflet": per_leaflet,
            "leaflet_area_per_molecule_nm2": area / per_leaflet,
            "gap_nm": gap, "height_nm": 2 * wall + gap, "diameter_nm": 2 * radius,
            "channel_volume_nm3": channel,
            "channel_water_beads": channel / V_WATER_BEAD_NM3,
            "corridor_molecules_moved": moved,
            "water_clearance_around_puller_nm": gap / 2.0 - 0.40,
            "discs_still_coupled": gap < 2.2,   # twice the 1.1 nm cutoff
            "r_start_rim_nm": math.hypot(gap / 2.0 + wall - HALF_LEAFLET_NM,
                                         radius - HALF_LEAFLET_NM)}
    return coords, info


# ------------------------------------------------------------------ measuring
def measure(coords):
    """Everything the campaign's shape gate reads, computed the way this
    project's own tools compute it."""
    from scipy.spatial import cKDTree
    c = coords.mean(axis=1)
    beads = coords.reshape(-1, 3)
    rel = beads - beads.mean(axis=0)
    e = np.sort(np.linalg.eigvalsh(rel.T @ rel / len(rel)))
    # analyses/pbc_aware_shape.py's own definition: a sphere scores -1, a rod +1
    asph = 1.0 - (e[0] + e[1]) / e[2]
    tree = cKDTree(c)
    d, _ = tree.query(c, k=2)
    counts = np.array([len(tree.query_ball_point(x, 1.0)) - 1 for x in c])
    interior = counts >= np.percentile(counts, 75)
    dens = counts[interior].mean() / ((4.0 / 3.0) * math.pi)
    bt = cKDTree(beads)
    # The true intermolecular minimum, not the global one: bead pairs inside a
    # single molecule are bonds and constraints (0.290-0.350 nm) and are not a
    # clash. Widen the search radius until an intermolecular pair is found, so
    # the reported number is never a bond length in disguise.
    radius, inter = 0.20, np.empty((0, 2), dtype=int)
    while len(inter) == 0 and radius < 1.0:
        pairs = bt.query_pairs(radius, output_type="ndarray")
        if len(pairs):
            inter = pairs[(pairs[:, 0] // BEADS_PER_MOL) != (pairs[:, 1] // BEADS_PER_MOL)]
        radius += 0.05
    n_clash = 0
    if len(inter):
        dist = np.linalg.norm(beads[inter[:, 0]] - beads[inter[:, 1]], axis=1)
        n_clash = int((dist < 0.20).sum())
        min_inter = float(dist.min())
    else:
        min_inter = float("nan")
    # ⚑ IS THERE A VACUUM BAND INSIDE A WALL? The check that would have caught the
    # 1.80 nm wall's 0.50 nm gap. Two things it has to get right, both of which the first
    # version got wrong:
    #   1. ALL THREE principal axes, not the thinnest. A two-slab stack's wall normal is
    #      its LARGEST-variance axis, so looking only at the smallest missed it entirely.
    #   2. BEAD RADII, not bead centres. Ring beads centred 0.30 nm apart with a 0.170 nm
    #      radius each have their surfaces overlapping, so an empty slab between their
    #      centres is not a vacuum. Occupancy is the question, not centres.
    # ⚑ A DESIGNED CAVITY IS ALSO A VACUUM BAND, so the check cannot just report the
    # widest one -- on the two-disc stack that is the 2.4 nm water channel, which is
    # supposed to be there. It reports every interior band and flags the ones NARROWER
    # than 1.0 nm, because a designed cavity here is at least 1.2 nm across while the
    # construction gap this check exists to catch was 0.50 nm.
    evecs = np.linalg.eigh(rel.T @ rel / len(rel))[1]
    radii = np.array([RADIUS_BY_POSITION[ORDER_LOCAL[i % BEADS_PER_MOL]]
                      for i in range(len(beads))])
    bands = []
    for k in range(3):
        proj = rel @ evecs[:, k]
        grid = np.arange(proj.min() - 0.3, proj.max() + 0.3, 0.05)
        occ = np.zeros(len(grid), dtype=bool)
        for pos, rad in zip(proj, radii):
            occ |= np.abs(grid - pos) <= rad
        on = np.flatnonzero(occ)
        if len(on) < 2:
            continue
        run = 0
        for filled in occ[on[0]:on[-1] + 1]:
            if filled:
                if run:
                    bands.append(round(run * 0.05, 2))
                run = 0
            else:
                run += 1
        if run:
            bands.append(round(run * 0.05, 2))
    bands = sorted(set(b for b in bands if b > 0.0), reverse=True)
    suspicious = max([b for b in bands if b < 1.0], default=0.0)
    return {
        "n_molecules": len(c),
        "shape_anisotropy": float(asph),
        "Rg_nm": float(np.sqrt(e.sum())),
        "extent_nm": (beads.max(axis=0) - beads.min(axis=0)).round(3).tolist(),
        "nn_centre_distance_nm": float(d[:, 1].mean()),
        "interior_volume_per_molecule_nm3": float(1.0 / dens),
        "intermolecular_bead_pairs_under_0.20nm": n_clash,
        "min_intermolecular_bead_distance_nm": min_inter,
        "vacuum_bands_inside_the_object_nm": bands,
        "suspicious_band_under_1nm": suspicious,
    }


def exposure(path, n_beads=None, n_sphere=200):
    """Water-exposed area per bead POSITION, nm^2, by Shrake-Rupley with a 0.235 nm
    probe -- one Martini water bead's own radius.

    ⭐⭐ THIS IS WHY THE CAMPAIGN CAN WORK WITHOUT ANY WINDOW ENTERING THE INTERNAL WATER.
    DiffTRe reweights the group energies of the WHOLE box, and the backbone-to-water term
    scales with how much backbone is in contact with water. Measured on the seeds:

        solid sphere      backbone  52.5 nm^2   rings 73.0   backbone share 0.419
        VESICLE           backbone 115.7 nm^2   rings 21.6   backbone share 0.843
        two discs         backbone  73.6 nm^2   rings 39.7   backbone share 0.650
        the current target backbone 71.3 nm^2   rings 47.7   backbone share 0.599

    The vesicle exposes 120 % more backbone to water than the solid sphere and its
    backbone share doubles. That difference enters every frame of every window, whatever
    the pull coordinate does.
    ⚑ AND IT IS AN EXTREME, NOT AN INTERPOLATION. Q106.4 measured the backbone exposed
    fraction at 0.53-0.75 across every real aggregate in this project, including the
    Martini 2.1-E reference and all three published tube-formers. The vesicle's 0.843 sits
    ABOVE that whole range, because a small lumen has a large surface-to-volume ratio.
    Say so with any result from that arm.
    """
    import math as _m
    from scipy.spatial import cKDTree
    coords = read_gro_mols(path, n_beads)
    X = coords.reshape(-1, 3)
    names = [ORDER_LOCAL[i % BEADS_PER_MOL] for i in range(len(X))]
    probe = 0.235
    i = np.arange(n_sphere) + 0.5
    phi = np.arccos(1 - 2 * i / n_sphere)
    th = _m.pi * (1 + 5 ** 0.5) * i
    unit = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    r = np.array([RADIUS_BY_POSITION[n] + probe for n in names])
    tree = cKDTree(X)
    out = {"BB": 0.0, "SC1": 0.0, "SC2": 0.0, "SC3": 0.0}
    for k in range(len(X)):
        pts = X[k] + unit * r[k]
        nb = [j for j in tree.query_ball_point(X[k], r[k] + r.max()) if j != k]
        if nb:
            d = np.linalg.norm(pts[:, None, :] - X[nb][None, :, :], axis=2)
            free = (d >= r[nb][None, :]).all(1)
        else:
            free = np.ones(len(pts), bool)
        out[names[k]] += free.mean() * 4 * _m.pi * r[k] ** 2
    bb = out["BB"]; rings = out["SC1"] + out["SC2"] + out["SC3"]
    out["backbone_share"] = bb / (bb + rings)
    out["rings_total"] = rings
    return out


def report():
    r_out, r_in = vesicle_geometry()
    wall = r_out - r_in
    hl = half_leaflet(wall)
    a_out = 4 * math.pi * (r_out - hl) ** 2
    a_in = 4 * math.pi * (r_in + hl) ** 2
    n_out = int(round(80 * a_out / (a_out + a_in)))
    lumen = 4.0 / 3.0 * math.pi * r_in ** 3
    radius, area, per_disc = bidisc_geometry()
    channel = math.pi * radius ** 2 * GAP_NM

    print("September Campaign 1 -- geometry of the three 80-molecule targets")
    print(f"  molecular volume used      : {V_PER_MOLECULE_NM3:.2f} nm^3 "
          f"(measured 0.537-0.550 on three structures at a 1.0 nm probe; "
          f"band 0.54-0.65 over probes 1.0-1.5 nm)")
    print(f"  water bead volume          : {V_WATER_BEAD_NM3:.3f} nm^3 "
          f"(Guo's own cavity: 687 beads in 113.1 nm^3)")
    print()
    print("  SPHERE  (not built here; solid_sphere/blob_m21E_r, already equilibrated)")
    print(f"    equivalent radius        : {(3*80*V_PER_MOLECULE_NM3/(4*math.pi))**(1/3):.2f} nm")
    print( "    measured on its own window frame w2p20.gro: 0.623 nm^3/molecule,")
    print( "      0.660 nm mean centre-to-centre nearest neighbour, anisotropy -0.947")
    print( "    Martini 2.1-E windows already run: 38, r = 1.70-5.00 nm, 50 ns each")
    print( "    windows for this campaign: 31 at 0.10 nm, r = 1.70-4.70 nm -- every one")
    print( "      already simulated on the Martini 2.1-E side; only the Martini 3 frozen")
    print( "      bank below 2.20 nm is missing, which is ONE inward steered pull")
    print()
    print("  VESICLE (hollow shell, backbone out on both faces)")
    print(f"    lumen radius (the DESIGN INPUT) : {r_in:.2f} nm")
    print(f"    wall thickness (what is left)   : {wall:.2f} nm   "
          f"(Guo's published wall: 1.60 nm)")
    print(f"    outer radius                    : {r_out:.2f} nm")
    print(f"    leaflet split                   : {n_out} outer / {80 - n_out} inner "
          f"= {n_out/(80-n_out):.2f}:1   (Guo: 364/236 = 1.54:1)")
    print(f"    lumen volume                    : {lumen:.2f} nm^3 -> "
          f"about {lumen/V_WATER_BEAD_NM3:.0f} water beads "
          f"({max(0.0,lumen-V_PER_MOLECULE_NM3)/V_WATER_BEAD_NM3:.0f} left if the puller goes in)")
    print(f"    water around a puller at the centre of the lumen: {r_in-0.40:.2f} nm")
    print(f"    a molecule of the outer leaflet sits at r = {r_out-hl:.2f} nm")
    print( "    windows: 31 at 0.10 nm, r = 1.70-4.70 nm, the SAME grid as the sphere")
    print( "    ⚑ NO WINDOW PUTS THE PULLER IN THE LUMEN, and none can. A closed shell has")
    print( "      no path from bulk water to its lumen except through its own wall, so a")
    print( "      window set spanning both would be a translocation profile through a")
    print( "      backbone-restrained bilayer, not a detachment profile. The lumen still")
    print( "      enters the loss through the reweighting energies of the whole box.")
    print()
    print("  BIDISC  (two parallel bilayer discs, 40 + 40, water channel between)")
    print(f"    wall thickness                  : {WALL_NM:.2f} nm (Guo's published value, kept:")
    print( "                                      the channel costs no molecules, so nothing")
    print( "                                      forces this wall to be thinned)")
    print(f"    disc radius                     : {radius:.2f} nm  (diameter {2*radius:.2f} nm)")
    print(f"    molecules per disc              : {per_disc}  (20 per leaflet, 4 leaflets)")
    print(f"    water channel                   : {GAP_NM:.1f} nm thick, {channel:.1f} nm^3, "
          f"about {channel/V_WATER_BEAD_NM3:.0f} water beads")
    print(f"    water around a puller at mid-channel: {GAP_NM/2-0.40:.2f} nm above and below,")
    print(f"      plus the whole {radius:.2f} nm radius of channel water around it")
    print(f"    discs still coupled             : {'yes' if GAP_NM < 2.2 else 'NO'} "
          f"(they stop interacting beyond twice the 1.1 nm cutoff, 2.2 nm)")
    print(f"    object                          : {2*radius:.2f} nm wide, {2*WALL_NM+GAP_NM:.2f} nm tall")
    print(f"    a molecule at a disc rim sits at r = "
          f"{math.hypot(GAP_NM/2+WALL_NM-HALF_LEAFLET_NM, radius-HALF_LEAFLET_NM):.2f} nm")
    print( "    windows: 45 at 0.10 nm, r = 0.40-4.80 nm")
    print( "    ⭐ THE INNERMOST WINDOWS DO PUT THE PULLER AMONG THE CHANNEL WATERS, and no")
    print( "      wall is crossed to get there: the channel is open at the rim, so a")
    print( "      molecule reaches mid-channel by sliding in sideways. This is the one arm")
    print( "      whose COORDINATE carries the internal water, not only its structure.")
    print()
    print("  ⚑ Window spacing is 0.10 nm on all three, not 0.05 nm. At the production")
    print("    umbrella force constant of 600 kJ/mol/nm^2 a window is sigma = 0.065 nm wide,")
    print("    so 0.10 nm neighbours sit 1.54 sigma apart, which is the overlap the current")
    print("    80-molecule target already uses. 0.05 nm would be 0.77 sigma, twice the cost")
    print("    for redundant sampling, and 31 windows of it span only 1.50 nm -- too short")
    print("    to reach a flat plateau on any of these three objects.")
    print()
    print("  ⚑ Correction to important.md Q114.3, which said an 80-molecule shell has a")
    print("    0.08 nm lumen and holds nothing. That used Guo's AREAL density, 2.26")
    print("    peptides/nm^2, held fixed. An areal density measured on a 9.2 nm vesicle")
    print("    over-counts at 4.4 nm because the inner leaflet is much smaller than the")
    print("    outer one. Holding the measured molecular VOLUME fixed instead gives the")
    print("    lumen above. The conclusion is softened, not reversed.")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--shape", choices=["vesicle", "bidisc", "torus"])
    p.add_argument("--template", default=None,
                   help="a .gro to take ONE molecule's internal geometry from "
                        "(default: the carved 80-molecule seed, so bond lengths "
                        "match every existing target)")
    p.add_argument("--n-mol", type=int, default=80)
    p.add_argument("--v-mol", type=float, default=V_PER_MOLECULE_NM3)
    p.add_argument("--wall", type=float, default=WALL_NM)
    p.add_argument("--rope", type=float, default=TORUS_ROPE_NM,
                   help="solid-torus dough thickness, nm")
    p.add_argument("--gap", type=float, default=GAP_NM,
                   help="bidisc only: thickness of the water channel, nm")
    p.add_argument("--corridor", action="store_true",
                   help="open a radial corridor so window structures can be BUILT at any "
                        "separation instead of steered into place. ⚑ NOT USED BY THE "
                        "CAMPAIGN: a corridor wide enough to clear a molecule costs about "
                        "8 %% of the shell, and it changes the very backbone-to-water "
                        "exposure the arm exists to teach. Kept because it is the only way "
                        "to build inner windows, and a later measurement may want them.")
    p.add_argument("--lumen", type=float, default=LUMEN_NM,
                   help="vesicle only: lumen radius, nm. The wall is what is left")
    p.add_argument("--box-nm", type=float, default=14.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p.add_argument("--report", action="store_true", help="print the geometry and exit")
    p.add_argument("--exposure", help="water-exposed area per bead position for that .gro")
    p.add_argument("--measure", help="measure an existing .gro and exit")
    p.add_argument("--measure-n-beads", type=int, default=None,
                   help="with --measure: read only this many beads, to skip the "
                        "water in a solvated .gro (80 molecules = 640)")
    a = p.parse_args()

    if a.report:
        report()
        return
    if a.exposure:
        e = exposure(a.exposure, a.measure_n_beads)
        for k in ("BB", "SC1", "SC2", "SC3", "rings_total", "backbone_share"):
            print(f"  {k:16s} {e[k]:8.3f}")
        print("  reference band for the backbone exposed FRACTION, over every real")
        print("  aggregate this project has measured: 0.53-0.75 (Q106.4)")
        return
    if a.measure:
        m = measure(read_gro_mols(a.measure, a.measure_n_beads))
        for k, v in m.items():
            print(f"  {k:42s} {v}")
        return
    if not a.shape or not a.out:
        p.error("--shape and --out are both required unless --report or --measure is given")

    template_path = a.template or (Path(__file__).resolve().parent / DEFAULT_TEMPLATE)
    template = read_gro_mols(template_path)[0]
    template = template - template.mean(axis=0)
    axis_u = molecule_axis(template)
    rng = np.random.default_rng(a.seed)

    if a.shape == "torus":
        coords, info = build_torus(template, axis_u, rng, a.n_mol, a.v_mol,
                                   a.rope, a.box_nm)
        title = (f"FF solid-torus seed N={a.n_mol}, ring R={info['ring_radius_R_nm']:.2f} nm, "
                 f"rope={info['rope_thickness_nm']:.2f} nm, hole R={info['hole_radius_nm']:.2f} nm, "
                 f"backbone out, seed={a.seed}")
    elif a.shape == "vesicle":
        coords, info = build_vesicle(template, axis_u, rng, a.n_mol, a.v_mol, a.lumen,
                                     a.box_nm, a.corridor)
        title = (f"FF vesicle seed N={a.n_mol}, hollow shell R_out={info['r_out_nm']:.2f} "
                 f"R_in={info['r_in_nm']:.2f} wall={info['wall_nm']:.2f} nm, backbone out, seed={a.seed}")
    else:
        coords, info = build_bidisc(template, axis_u, rng, a.n_mol, a.v_mol,
                                    a.wall, a.gap, a.box_nm, a.corridor)
        title = (f"FF two-bilayer-disc seed N={a.n_mol}, R={info['disc_radius_nm']:.2f} nm, "
                 f"gap={a.gap:.2f} nm, backbone out, seed={a.seed}")

    write_gro(a.out, coords, a.box_nm, title)
    print(f"[{a.shape}] wrote {a.out}")
    for k, v in info.items():
        print(f"    {k:38s} {v:.3f}" if isinstance(v, float) else f"    {k:38s} {v}")
    print("  as built:")
    for k, v in measure(coords).items():
        print(f"    {k:42s} {v}")


if __name__ == "__main__":
    main()

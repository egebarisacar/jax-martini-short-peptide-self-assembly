#!/usr/bin/env python3
"""plot_80mer_target_shapes.py -- the three 80-molecule detachment targets of
September Campaign 1, drawn from their own coordinates.

WHAT IT DRAWS. One central cross-section per shape, in the same projection and at
the same scale, so the three are directly comparable. Every bead is drawn at its
own van der Waals radius, sigma/2 from stock Martini 3, and coloured by bead
POSITION using the same key as every PyMOL viewer script in this project
(output/all_simulations_figures/pymol_color_legend.png): backbone green,
side-chain bead 1 orange, bead 2 pink, bead 3 brown.

⚑ THIS IS NOT A CARTOON. Each panel reads the actual .gro the campaign uses. The
sphere panel therefore shows an EQUILIBRATED Martini 2.1-E structure while the
other two show structures as BUILT, before energy minimisation, because that is
what exists for each today. Each panel says which it is.

Usage:
    python analyses/plot_80mer_target_shapes.py            # writes the PNG
    python analyses/plot_80mer_target_shapes.py --slab 0.8
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrow, FancyArrowPatch, Rectangle

FORK = Path(__file__).resolve().parent.parent
REPO = FORK.parent
BEADS_PER_MOL = 8

# PyMOL's own named-color RGB triplets, the same values make_pymol_color_legend.py uses.
COLOR = {"BB": (0.00, 1.00, 0.00), "SC1": (1.00, 0.50, 0.00),
         "SC2": (1.00, 0.65, 0.85), "SC3": (0.65, 0.32, 0.17)}
# vdW radius drawn = that bead's own sigma/2 in stock Martini 3, in nm.
RADIUS_NM = {"BB": 0.235, "SC1": 0.205, "SC2": 0.170, "SC3": 0.170}
# The same numbers in Angstrom, as pymol_color_legend.png prints them. Kept as their own
# table rather than a conversion in a format string, because the conversion was written as
# x20 once and produced labels reading 4.70 A against the legend's 2.35 A.
RADIUS_A = {name: round(r * 10.0, 2) for name, r in RADIUS_NM.items()}
assert RADIUS_A == {"BB": 2.35, "SC1": 2.05, "SC2": 1.70, "SC3": 1.70}, RADIUS_A
BEAD_TYPE = {"BB": "Q5", "SC1": "SC4", "SC2": "TC5", "SC3": "TC5"}
ORDER = ["BB", "SC1", "SC2", "SC3", "BB", "SC1", "SC2", "SC3"]

C_WATER = "#cfe3f5"
C_WIN_IN = "#1f6fb4"      # a window whose puller sits in the internal water
C_WIN_WALL = "#d9822b"    # a window whose puller sits in the peptide wall
C_WIN_BULK = "#9aa5ad"    # a window whose puller sits in bulk water

# The umbrella window grid, per shape, copied from campaign_hand_built_shapes.sh's
# shape_windows(). Fields: r_min, r_max, spacing, all nm.
# Two window designs, drawn as two versions of this figure.
#
#   v4  every shape's innermost window one molecule-length inside its own outer
#       surface. The two-disc panel is drawn on the SAME 1.70-4.60 nm grid as the
#       other two, at the user's instruction of 2026-09-03, so the three panels are
#       read against one ruler.
#   v5  the innermost window placed ON the inner wall of the internal water: the
#       pulled molecule occupies the innermost leaflet site, so its inner end is in
#       contact with the lumen or the channel. Those radii are MEASURED on the built
#       seeds (build_80mer_shape_seeds.py), not chosen: the inner leaflet's own
#       molecule centres sit at 1.502 nm in the vesicle and 1.597 nm in the two-disc
#       stack. The two-disc outer end stays at 5.20 nm because that shape's farthest
#       peptide bead is at 3.28 nm and the plateau has to clear it by the same
#       2.1 nm the sphere gets.
WINDOW_SETS = {
    "v4": {"sphere": (1.70, 4.60, 0.10),
           "vesicle": (1.70, 4.60, 0.10),
           "bidisc": (1.70, 4.60, 0.10)},
    "v5": {"sphere": (1.70, 4.60, 0.10),
           "vesicle": (1.50, 4.60, 0.10),
           "bidisc": (1.60, 5.20, 0.10)},
    # v6  the SHAPES are rebuilt so that the innermost leaflet site falls at 1.70 nm in
    #     all three, and the grid is then the SAME 1.70-4.60 nm the sphere already uses.
    #     Still 80 molecules, still 30 windows: the vesicle's lumen goes 1.10 -> 1.30 nm
    #     and the two discs' channel 2.40 -> 2.60 nm. Both solve exactly, see Q126.
    # v6  ONE GRID ON ALL FOUR PANELS, 1.70-4.60 nm at 0.10 nm, 30 windows each, at the
    #     user's instruction of 2026-09-07. The shapes are what change between the panels,
    #     not the windows -- which is the whole point of design D.
    #     ⚑ An earlier revision of this file drew each shape's own MEASURED steer floor here
    #     instead (sphere 0.20, vesicle 0.30, two discs 0.20 nm). Those numbers are real and
    #     are kept in PMF_prework/window_restrain_4_shapes/deepest_r_probe/ and in
    #     update.md, but they are not what this figure draws.
    "v6": {"sphere": (1.70, 4.60, 0.10),
           "vesicle": (1.70, 4.60, 0.10),
           "bidisc": (1.70, 4.60, 0.10),
           "torus": (1.70, 4.60, 0.10)},
}
# The seeds each version is drawn from. v6 needs its own, because its two shapes are
# rebuilt; the sphere is the same equilibrated Martini 2.1-E structure throughout.
# ⚑ Renamed 2026-09-13: the 80-molecule seeds moved out of the detachment-PMF folder
# into PMF_prework/target_structures/, which is what they are.
SEED_DIR = {"v4": "hand_built_shapes_first_design", "v5": "hand_built_shapes_first_design",
            "v6": "hand_built_shapes"}
WINDOWS = dict(WINDOW_SETS["v4"])

# The inner wall each v5 innermost window is placed on, measured on the seeds:
# (the lumen- or channel-facing backbone shell, the water edge of those beads).
INNER_WALL_SETS = {
    "v5": {"vesicle": (1.152, 0.917), "bidisc": (1.247, 1.012)},
    "v6": {"vesicle": (1.353, 1.118), "bidisc": (1.347, 1.112)},
}
INNER_WALL = dict(INNER_WALL_SETS["v5"])
# Boundaries. `outer` is that shape's own MEASURED farthest peptide bead from the
# aggregate centre, not a design number: 2.50, 2.24 and 3.38 nm.
GEOMETRY_SETS = {
    "v4": {"sphere": dict(outer=2.56), "vesicle": dict(inner=1.10, outer=2.24),
           "bidisc": dict(outer=3.20, channel_reach=1.60)},
    "v5": {"sphere": dict(outer=2.56), "vesicle": dict(inner=1.10, outer=2.24),
           "bidisc": dict(outer=3.20, channel_reach=1.60)},
    "v6": {"sphere": dict(outer=2.56), "vesicle": dict(inner=1.30, outer=2.30),
           "bidisc": dict(outer=3.29, channel_reach=1.60),
           "torus": dict(inner=2.68, outer=4.28)},
}
GEOMETRY = dict(GEOMETRY_SETS["v4"])
# Water-exposed area per bead position, measured on these seeds by Shrake-Rupley with a
# 0.235 nm probe (build_80mer_shape_seeds.py --exposure). This is the number that lets
# the architecture reach the loss without any window entering the internal water.
EXPOSURE_SETS = {"v4": {"sphere": 0.419, "vesicle": 0.848, "bidisc": 0.649},
                 "v5": {"sphere": 0.419, "vesicle": 0.848, "bidisc": 0.649},
                 "v6": {"sphere": 0.419, "vesicle": 0.800, "bidisc": 0.649, "torus": 0.814}}
EXPOSURE = dict(EXPOSURE_SETS["v4"])
EXPOSURE_TARGET = 0.599            # the current 80-molecule training target
EXPOSURE_BAND = (0.53, 0.75)       # every real aggregate this project has measured, Q106.4

# The pull vector each shape's windows run along, and the ones that were rejected.
# Directions are in the drawn x-z cross-section. Burial numbers are peptide beads within
# 0.6 nm of a probe, averaged over twelve rays, measured on these very seeds.
# Shapes whose innermost circle is a MEASURED steer floor rather than a design window.
# Empty for v6: all four panels draw the same designed 1.70-4.60 nm grid.
FLOOR_NOTE = {}
CHOSEN = {
    "sphere":  dict(vec=(-0.72, 0.69), label="windows", at=(-3.35, 3.30)),
    "vesicle": dict(vec=(-0.72, 0.69), label="windows", at=(-3.35, 3.30)),
    "bidisc":  dict(vec=(0.51, 0.86), label="windows\n0.30 \u2192 5.20 nm", at=(3.55, 1.55)),
    "torus":   dict(vec=(-0.72, 0.69), label="windows\n1.70 \u2192 5.50 nm", at=(-3.15, 3.55)),
}
REJECTED = {
    "vesicle": [dict(vec=(0.62, -0.79), start=0.0, end=2.6,
                     label="windows into the lumen:\nonly ONE fits (r <= 0.14 nm),\n"
                           "and it needs a pore",
                     at=(3.55, -3.30))],
    "bidisc":  [],
}
# Panel text, per version. v6 rebuilds the vesicle and the two discs so that the
# innermost leaflet site lands at 1.70 nm; every number here is measured on the seed
# that version actually draws.
_V45 = ("49 outer + 31 inner = 80 molecules, lumen 1.10 nm, wall 1.18 nm\n"
        "the puller starts at r = 1.98 nm, peptide reaches 2.24 nm")
VESICLE_SUB = {"v4": _V45, "v5": _V45,
               "v6": "45 outer + 35 inner = 80 molecules, lumen 1.30 nm, wall 1.03 nm\n"
                     "the puller starts at r = 1.93 nm, peptide reaches 2.30 nm"}
VESICLE_LUMEN_NOTE = {
    "v4": "lumen, \u2248 34 water beads.\nNo window reaches it.",
    "v5": "lumen, \u2248 34 water beads.\nNo window reaches it.",
    "v6": "lumen, \u2248 76 water beads.\nA steer reaches r = 0.23 nm\ninside it, "
          "with the wall intact."}
VESICLE_INNER_NOTE = {"v4": "31 molecules,\ninner leaflet", "v5": "31 molecules,\ninner leaflet",
                      "v6": "35 molecules,\ninner leaflet,\ncentres at 1.70 nm"}
VESICLE_OUTER_NOTE = {"v4": "49 molecules,\nouter leaflet", "v5": "49 molecules,\nouter leaflet",
                      "v6": "45 molecules,\nouter leaflet"}
_B45 = ("20 + 20 per disc, two discs = 80 molecules, wall 1.60 nm, channel 2.40 nm\n"
        "the puller starts at a rim, r = 2.95 nm, peptide reaches 3.20 nm")
BIDISC_SUB = {"v4": _B45, "v5": _B45,
              "v6": "20 + 20 per disc, two discs = 80 molecules, wall 1.60 nm, channel 2.60 nm\n"
                    "the puller starts at a rim, r = 3.02 nm, peptide reaches 3.29 nm"}
BIDISC_GAP = {"v4": 2.40, "v5": 2.40, "v6": 2.60}
BIDISC_CHANNEL_NOTE = {
    "v4": "channel, 2.40 nm,\n\u2248 200 water beads",
    "v5": "channel, 2.40 nm,\n\u2248 200 water beads",
    "v6": "channel, 2.60 nm,\n\u2248 294 water beads"}
_CAVITY_110_240 = (
    "VESICLE.  Its lumen is a sphere of radius 1.10 nm, so the clearance is the same in "
    "every direction, c(r) = 1.10 - r - a.  The molecule FITS at all only for "
    "r <= 0.606 nm, has half a water layer round it at\nr <= 0.371 nm, and a full layer "
    "only at r <= 0.136 nm.  That is ONE window, essentially at the lumen centre -- and "
    "the windows from 0.6 to 1.7 nm needed to reach it lie inside the wall.\n"
    "TWO DISCS.  Its channel is a slab 2.40 nm thick and 4.18 nm across, so the molecule "
    "is confined only in z and is free laterally out to 2.09 - a = 1.60 nm.  At the "
    "mid-plane it has 0.706 nm of water above AND\nbelow, more than a water bead's "
    "diameter.  So windows from r = 0.30 to 1.60 nm WOULD sit in channel water, 14 of "
    "them, with no wall crossed and no pore needed.  That design is not the one drawn "
    "here; see AS DRAWN.\n")
# absolute water-exposed BACKBONE area of that version's vesicle, nm2, Shrake-Rupley
BB_AREA = {"v4": "115.7", "v5": "115.7", "v6": "113.6"}
# v6 is delivered as the PANELS ALONE: the window ruler, the exposure bar, the bead key
# and the whole footer are dropped, at the user's instruction of 2026-09-04. --with-detail
# puts them back. Nothing inside a panel changes either way.
PANELS_ONLY = {"v4": False, "v5": False, "v6": True}

# =====================================================================================
#  ⭐ v7 IS v6 WITHOUT THE TITLE BLOCK, AND IT IS DERIVED, NOT COPIED.
#  Asked for on 2026-09-07: the same figure with the overall title and the paragraph under
#  it removed, everything else identical. Duplicating eighteen version-keyed tables by hand
#  would let the two drift the first time one of them is edited, so v7 simply takes v6's
#  entry in every one of them. The ONLY thing that differs is TITLE_BLOCK.
# =====================================================================================
for _tbl in (WINDOW_SETS, SEED_DIR, INNER_WALL_SETS, GEOMETRY_SETS, EXPOSURE_SETS,
             VESICLE_SUB, VESICLE_LUMEN_NOTE, VESICLE_INNER_NOTE, VESICLE_OUTER_NOTE,
             BIDISC_SUB, BIDISC_GAP, BIDISC_CHANNEL_NOTE, BB_AREA, PANELS_ONLY, CHOSEN):
    if "v6" in _tbl:
        _tbl["v7"] = _tbl["v6"]
TITLE_BLOCK = {"v4": True, "v5": True, "v6": True, "v7": False}
FOOT_PT = 8.3        # footer point size
SAVE_DPI = 170       # ⚑ the page height is snapped to a whole pixel at this dpi
C_REJECT = "#b03a2e"
SHOW_INNER_WALL = False
C_TEXT = "#1a1a1a"
C_SUB = "#444444"
C_FOOT = "#555555"


def read_mols(path, n_beads=640):
    lines = Path(path).read_text().splitlines()
    xyz = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])]
                    for l in lines[2:2 + n_beads]])
    return xyz.reshape(-1, BEADS_PER_MOL, 3)


def puller_index(mols):
    """The molecule the umbrella pulls: the one furthest from the centre, which is
    exactly how build_detach.py picks it."""
    centres = mols.mean(axis=1)
    return int(np.argmax(np.linalg.norm(centres - centres.mean(axis=0), axis=1)))


def draw_panel(ax, mols, slab_nm, title, subtitle, water=None, annotations=(),
               scale_bar_nm=1.0, shape=None):
    """One x-z cross-section. y is the out-of-plane axis; beads are drawn back to
    front so the near side of the slab sits on top."""
    mols = mols - mols.reshape(-1, 3).mean(axis=0)
    pull = puller_index(mols)

    # water first, so peptide draws over it
    if water is not None:
        ax.add_patch(water)

    beads = []
    for m_i, mol in enumerate(mols):
        for b_i, pos in enumerate(mol):
            if abs(pos[1]) > slab_nm / 2.0:
                continue
            beads.append((pos[1], pos[0], pos[2], ORDER[b_i], m_i == pull))
    beads.sort(key=lambda t: t[0])
    for _, x, z, name, is_pull in beads:
        ax.add_patch(Circle((x, z), RADIUS_NM[name], facecolor=COLOR[name],
                            edgecolor="#333333" if is_pull else "none",
                            linewidth=1.4 if is_pull else 0.0, zorder=3 if is_pull else 2))

    lim = 5.55
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim - 0.70, lim + 1.00)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=13.5, fontweight="bold", color=C_TEXT, pad=4)
    ax.text(0, lim + 0.95, subtitle, ha="center", va="top", fontsize=10, color=C_SUB,
            linespacing=1.4)

    for text, xy, xytext in annotations:
        same = abs(xy[0] - xytext[0]) < 1e-9 and abs(xy[1] - xytext[1]) < 1e-9
        ax.annotate(text, xy=xy, xytext=xytext, fontsize=8.8, color=C_TEXT,
                    ha="center", va="center",
                    arrowprops=None if same else
                    dict(arrowstyle="-", lw=0.9, color="#555555",
                         shrinkA=2, shrinkB=2),
                    bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#bbbbbb",
                              lw=0.7, alpha=0.94), zorder=6)

    # ⭐ THE FIRST AND LAST WINDOW, AS CIRCLES. The pull coordinate is the distance from
    # the aggregate centre to the pulled molecule's own centre, so the locus of a window is
    # a SPHERE -- a circle in this cross-section. Drawing the first and the last shows at a
    # glance what each window set actually spans: whether it starts inside the object or
    # outside it, and how far past the last peptide bead the plateau sits.
    if shape:
        lo_w, hi_w, _ = WINDOWS[shape]
        for rr, tag in ((lo_w, f"window 1\nr = {lo_w:.2f} nm"),
                        (hi_w, f"window {len(window_centres(shape))}\nr = {hi_w:.2f} nm")):
            ax.add_patch(Circle((0, 0), rr, facecolor="none", edgecolor="#111111",
                                lw=1.0, zorder=6))
        if SHOW_INNER_WALL and shape in INNER_WALL:
            bb, edge = INNER_WALL[shape]
            ax.add_patch(Circle((0, 0), bb, facecolor="none", edgecolor="#b03a2e",
                                lw=1.0, ls=(0, (3, 2)), zorder=6))
            ax.annotate("inner wall,\nits water edge\n"
                        f"at r = {edge:.2f} nm", xy=(bb * 0.707, -bb * 0.707),
                        xytext=(lim - 1.35, -lim + 0.95), ha="center", va="center",
                        fontsize=8.2, color=C_REJECT, zorder=10,
                        arrowprops=dict(arrowstyle="-", lw=0.8, color=C_REJECT,
                                        shrinkA=2, shrinkB=2),
                        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_REJECT,
                                  lw=0.8))
        floor_note = FLOOR_NOTE.get(shape)
        inner_txt = (f"{floor_note}\nr = {lo_w:.2f} nm" if floor_note
                     else f"window 1\nr = {lo_w:.2f} nm")
        ax.annotate(inner_txt, xy=(-lo_w * 0.707, -lo_w * 0.707),
                    xytext=(-lim + 1.10, -lim + 1.55), ha="center", va="center",
                    fontsize=8.4, color="#111111", zorder=10,
                    arrowprops=dict(arrowstyle="-", lw=0.8, color="#111111",
                                    shrinkA=2, shrinkB=2),
                    bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#111111", lw=0.8))
        ax.annotate(f"window {len(window_centres(shape))}\nr = {hi_w:.2f} nm",
                    xy=(-hi_w * 0.707, -hi_w * 0.707),
                    xytext=(-lim + 1.10, -lim + 0.30), ha="center", va="center",
                    fontsize=8.4, color="#111111", zorder=10,
                    arrowprops=dict(arrowstyle="-", lw=0.8, color="#111111",
                                    shrinkA=2, shrinkB=2),
                    bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#111111", lw=0.8))

    # the pull vector this shape's windows run along, and the ones that were rejected
    if shape:
        for rej in REJECTED.get(shape, []):
            v = np.asarray(rej["vec"], dtype=float); v /= np.linalg.norm(v)
            ax.annotate("", xy=tuple(v * rej["end"]), xytext=tuple(v * rej["start"]),
                        arrowprops=dict(arrowstyle="-|>", mutation_scale=13, lw=1.6,
                                        color=C_REJECT, linestyle=(0, (4, 2))), zorder=5)
            ax.text(*rej["at"], "\u2717 " + rej["label"], ha="center",
                    va="center", fontsize=8.2, color=C_REJECT, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=C_REJECT,
                              lw=0.7, alpha=0.95))
        ch = CHOSEN[shape]; lo, hi, _ = WINDOWS[shape]
        v = np.asarray(ch["vec"], dtype=float); v /= np.linalg.norm(v)
        ax.annotate("", xy=tuple(v * hi), xytext=tuple(v * lo),
                    arrowprops=dict(arrowstyle="-|>", mutation_scale=17, lw=2.6,
                                    color="#111111"), zorder=9)
        for rr in (lo, hi):
            perp = np.array([-v[1], v[0]])
            ax.plot([rr*v[0]-perp[0]*0.16, rr*v[0]+perp[0]*0.16],
                    [rr*v[1]-perp[1]*0.16, rr*v[1]+perp[1]*0.16],
                    color="#111111", lw=2.2, zorder=9)
        ax.text(*ch["at"], f"windows\n{lo:.2f} \u2192 {hi:.2f} nm",
                ha="center", va="center",
                fontsize=9.0, color="#111111", fontweight="bold", zorder=10,
                bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#111111", lw=1.0))

    # the pulled molecule, and the direction the umbrella takes it
    c = mols[pull].mean(axis=0)
    if abs(c[1]) <= slab_nm / 2.0 + 0.4:
        d = np.array([c[0], c[2]]); n = d / (np.linalg.norm(d) + 1e-9)
        ax.add_patch(FancyArrowPatch(tuple(d + n * 0.35), tuple(d + n * 1.05),
                                     arrowstyle="-|>", mutation_scale=13,
                                     lw=1.7, color="#222222", zorder=5))
        ax.annotate("the pulled molecule\n(1 of 80)", xy=tuple(d + n * 0.30),
                    xytext=(lim - 1.15, -lim - 0.25),
                    ha="center", va="center", fontsize=8.6, color="#222222", zorder=6,
                    arrowprops=dict(arrowstyle="-", lw=0.9, color="#555555",
                                    shrinkA=2, shrinkB=2),
                    bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#888888", lw=0.7))

    ax.plot([lim - 0.35 - scale_bar_nm, lim - 0.35], [-lim - 0.42] * 2,
            color=C_TEXT, lw=2.4, solid_capstyle="butt")
    ax.text(lim - 0.35 - scale_bar_nm / 2, -lim - 0.32, f"{scale_bar_nm:.0f} nm",
            ha="center", va="bottom", fontsize=9, color=C_TEXT)


def window_centres(shape):
    lo, hi, step = WINDOWS[shape]
    return [round(lo + i * step, 4) for i in range(int(round((hi - lo) / step)) + 1)]


def window_region(shape, r):
    """What the puller is sitting in at that window centre.

    ⭐ The two cavities behave completely differently, and this is where it shows. The
    vesicle's lumen is a SPHERE of radius 1.10 nm, so with the monomer's own radial
    half-length of 0.494 nm it only fits at all for r <= 0.606 nm -- one window, at the
    centre. The two-disc channel is a SLAB 2.40 nm thick and 4.18 nm across, so the
    monomer is confined only in z and is free laterally out to 1.60 nm: every window from
    0.30 to 1.60 nm sits in channel water, with 0.706 nm of it above and below.
    """
    g = GEOMETRY[shape]
    if shape == "vesicle":
        return ("internal water" if r < g["inner"]
                else "wall" if r <= g["outer"] else "bulk water")
    if shape == "bidisc":
        return ("internal water" if r <= g["channel_reach"]
                else "wall" if r <= g["outer"] else "bulk water")
    return "wall" if r <= g["outer"] else "bulk water"


REGION_COLOR = {"internal water": C_WIN_IN, "wall": C_WIN_WALL, "bulk water": C_WIN_BULK}


def draw_window_ruler(ax, shape, r_max_draw=5.6):
    """The umbrella window grid on its own axis, under the panel it belongs to.

    One tick per window, at the distance from the aggregate centre where that
    window holds the pulled molecule's own centre. The bands behind the ticks are
    that shape's own boundaries, so which windows sit in the internal water, which
    sit in the wall and which are in the bulk can be read directly.

    ⚑ It is drawn as its own axis rather than as a ray across the structure,
    because the outermost window is at 4.70-4.80 nm while the objects are only
    about 2.3 nm across: a ray to scale leaves the ruler mostly outside the panel.
    """
    g = GEOMETRY[shape]
    centres = window_centres(shape)
    bands = []
    if shape == "vesicle":
        bands = [(0.0, g["inner"], C_WATER, "lumen"),
                 (g["inner"], g["outer"], "#f6e3cd", "wall"),
                 (g["outer"], r_max_draw, "#f2f4f5", "bulk water")]
    elif shape == "bidisc":
        bands = [(0.0, g["channel_reach"], C_WATER, "water channel"),
                 (g["channel_reach"], g["outer"], "#f6e3cd", "the discs"),
                 (g["outer"], r_max_draw, "#f2f4f5", "bulk water")]
    else:
        bands = [(0.0, g["outer"], "#f6e3cd", "peptide"),
                 (g["outer"], r_max_draw, "#f2f4f5", "bulk water")]
    for lo, hi, colour, label in bands:
        ax.add_patch(Rectangle((lo, 0.0), hi - lo, 1.0, facecolor=colour,
                               edgecolor="none", zorder=1))
        if hi - lo > 0.55:
            ax.text((lo + hi) / 2, 0.80, label, ha="center", va="center",
                    fontsize=8.4, color="#444444", zorder=4)

    counts = {}
    for r in centres:
        region = window_region(shape, r)
        counts[region] = counts.get(region, 0) + 1
        ax.plot([r, r], [0.13, 0.58], color=REGION_COLOR[region], lw=1.9,
                solid_capstyle="butt", zorder=3)

    ax.set_xlim(0.0, r_max_draw); ax.set_ylim(0.0, 1.0)
    ax.set_yticks([])
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.tick_params(axis="x", labelsize=8.6, length=3, pad=2)
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#888888")
    ax.set_xlabel("distance from the aggregate centre to the pulled molecule, r (nm)",
                  fontsize=9, color=C_TEXT, labelpad=1)
    lo, hi, step = WINDOWS[shape]
    parts = [f"{n} {k}" for k, n in
             sorted(counts.items(), key=lambda kv: ("internal water", "wall",
                                                    "bulk water").index(kv[0]))]
    ax.set_title(f"{len(centres)} windows, {lo:.2f}-{hi:.2f} nm, {step:.2f} nm apart"
                 f"   \u2014   " + ",  ".join(parts),
                 fontsize=9.4, color=C_TEXT, pad=3)
    return counts


def draw_exposure_bar(ax, shape):
    """The water-exposed backbone share, against the band every real aggregate in this
    project falls in. It is drawn beside each panel because it, and not the pull
    coordinate, is how that shape's architecture reaches the training loss."""
    lo, hi = EXPOSURE_BAND
    ax.add_patch(Rectangle((lo, 0.30), hi - lo, 0.40, facecolor="#e8eef3",
                           edgecolor="#9bb3c6", lw=0.8, zorder=1))
    ax.text(lo - 0.012, 0.50, "every real\naggregate", ha="right", va="center",
            fontsize=7.4, color="#4a6072", linespacing=1.2, zorder=3)
    ax.plot([EXPOSURE_TARGET] * 2, [0.30, 0.70], color="#666666", lw=1.6, zorder=4)
    ax.text(EXPOSURE_TARGET, 0.14, "today's target", ha="center", va="top",
            fontsize=7.4, color="#555555", zorder=4)
    v = EXPOSURE[shape]
    ax.plot([v] * 2, [0.22, 0.94], color="#111111", lw=3.0, zorder=5)
    ax.text(v, 1.00, f"{v:.3f}", ha="center", va="bottom", fontsize=10.0,
            fontweight="bold", color="#111111", zorder=5)
    ax.set_xlim(0.33, 0.95); ax.set_ylim(-0.05, 1.30)
    ax.set_yticks([]); ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax.tick_params(axis="x", labelsize=8.2, length=3, pad=2)
    for side in ("top", "left", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#888888")
    ax.set_xlabel("water-exposed BACKBONE share of the peptide surface", fontsize=8.8,
                  color=C_TEXT, labelpad=1)


def draw_molecule_key(ax):
    """One diphenylalanine molecule at the same scale as the panels. No text on the
    beads: the names, types and radii are in the legend beside it, and eight labels at
    this scale collide with each other and with the beads."""
    ax.set_xlim(-0.55, 1.55); ax.set_ylim(-0.62, 0.62)
    ax.set_aspect("equal"); ax.axis("off")
    for label, y in (("residue 1", +0.30), ("residue 2", -0.30)):
        sign = 1.0 if y > 0 else -1.0
        bb = (0.10, y)
        sc1 = (0.52, y * 0.70)
        sc2 = (0.88, y * 0.70 + 0.19 * sign)
        sc3 = (0.88, y * 0.70 - 0.17 * sign)
        for a_, b_ in ((bb, sc1), (sc1, sc2), (sc1, sc3), (sc2, sc3)):
            ax.plot([a_[0], b_[0]], [a_[1], b_[1]], color="#999999", lw=1.1, zorder=1)
        for pos, name in ((sc2, "SC2"), (sc3, "SC3"), (sc1, "SC1"), (bb, "BB")):
            ax.add_patch(Circle(pos, RADIUS_NM[name], facecolor=COLOR[name],
                                edgecolor="#333333", lw=0.7, zorder=3))
        ax.text(-0.16, y, label, ha="right", va="center", fontsize=8.6, color=C_SUB)
    ax.plot([0.10, 0.10], [+0.30, -0.30], color="#999999", lw=1.5, zorder=1)


P_DEFAULT = str(REPO / "PMF_prework" / "target_structures"
                     / "hand_built_shapes_first_design")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--slab", type=float, default=0.9,
                   help="thickness of the cross-section, nm")
    p.add_argument("--prework", default=P_DEFAULT,
                   help="directory holding <shape>/seed_<shape>80.gro")
    p.add_argument("--without-torus", action="store_true",
                   help="draw only the original three shapes, even where a torus seed exists")
    p.add_argument("--with-detail", action="store_true",
                   help="keep the window ruler, exposure bars, bead key and footer even for "
                        "a version that is normally drawn as panels only")
    p.add_argument("--windows-version", choices=sorted(WINDOW_SETS), default="v4",
                   help="which window design to draw; see WINDOW_SETS")
    p.add_argument("--out", default=None,
                   help="default: september1_80mer_target_shapes_<windows-version>.png")
    a = p.parse_args()

    global WINDOWS, SHOW_INNER_WALL, GEOMETRY, EXPOSURE, INNER_WALL, REJECTED
    WINDOWS = dict(WINDOW_SETS[a.windows_version])
    GEOMETRY = dict(GEOMETRY_SETS[a.windows_version])
    EXPOSURE = dict(EXPOSURE_SETS[a.windows_version])
    INNER_WALL = dict(INNER_WALL_SETS.get(a.windows_version, {}))
    SHOW_INNER_WALL = a.windows_version in ("v5", "v6", "v7")
    if a.windows_version in ("v6", "v7"):
        # ⚑⚑ THE "EACH STILL NEEDS A PORE" ARROW IS REMOVED, because it is contradicted by
        # measurement. On 2026-09-07 each shape was steered from its own r_start toward the
        # centre: the vesicle's puller reached r = 0.229 nm, INSIDE the lumen, having crossed
        # the wall, and at that frame the restrained 79 show a backbone RMSD of 1.10 A with
        # NO molecule displaced beyond 3 A. No corridor was dug and none was needed.
        # ⚑ It remains untested whether a window HELD in the lumen is stable over 50-250 ns.
        REJECTED = dict(REJECTED)
        REJECTED["vesicle"] = []
    if a.out is None:
        a.out = str(FORK / "output" / "all_simulations_figures"
                    / f"september1_80mer_target_shapes_{a.windows_version}.png")

    # ⚑ Sizing the canvas by hand truncated v6 silently: matplotlib draws text that runs
    # off the figure without any error. The height is therefore DERIVED from the footer's
    # own line count, and checked against the renderer after the draw.
    CAVITY_PARA = {
        "v4": _CAVITY_110_240, "v5": _CAVITY_110_240,
        "v6": (
            "VESICLE.  Its lumen is now a sphere of radius 1.30 nm, so the clearance is the "
            "same in every direction, c(r) = 1.30 - r - a.  The molecule FITS at all for "
            "r <= 0.806 nm, has half a water layer\nround it at r <= 0.571 nm, and a full "
            "layer only at r <= 0.336 nm.  Those windows are still not taken: window 1 is at "
            "1.70 nm, on the inner wall, and anything below it is in the wall or the lumen.\n"
            "TWO DISCS.  Its channel is now a slab 2.60 nm thick and 4.18 nm across, so the "
            "molecule is confined only in z and is still free laterally out to 2.09 - a = "
            "1.60 nm.  At the mid-plane it has 0.806 nm of\nwater above AND below.  ⚑ Note "
            "what that lateral reach does to window 1: at r = 1.70 nm a mid-plane molecule "
            "would poke 0.10 nm past the rim, so it is at the channel MOUTH, not in open "
            "channel water.\nThat weakens the degeneracy v5 warned about but does not remove "
            "it, and check_puller_route.py is still the thing that settles where the puller "
            "actually went.\n"),
    }
    CAVITY_PARA["v7"] = CAVITY_PARA["v6"]
    as_drawn = {
        "v4": (
            "AS DRAWN (v4).  All three panels share ONE grid, 1.70-4.60 nm, 30 windows each, "
            "at the user's instruction of 2026-09-03.  No window enters either cavity: every "
            "shape's innermost window is\ninside its own wall.  Two consequences, both "
            "against this grid.  The two-disc arm's last window is only 1.32 nm past its "
            "farthest peptide bead at 3.28 nm, against 2.10 nm for the sphere, so its\n"
            "plateau is the shortest of the three and its reference level the least well "
            "determined.  And 16 of its 30 windows sit in peptide, every one of which needs "
            "the pore this figure's own text costs at 8 % of the shell."),
        "v5": (
            "AS DRAWN (v5).  The innermost window is placed ON the inner wall: the pulled "
            "molecule occupies the innermost leaflet site, so its inner end reaches 1.006 nm "
            "in the vesicle and 1.106 nm in the two\ndiscs, against water edges at 0.917 and "
            "1.012 nm -- a 0.09 nm contact in both.  Those two radii are MEASURED on the "
            "seeds, not chosen: they are the inner leaflet's own molecule centres.\n"
            "The two-disc value is DEGENERATE, and that is the one thing to check.  r is a "
            "plain centre-to-centre distance, so r = 1.60 nm is equally satisfied with the "
            "molecule at the mid-plane, 1.60 nm out\nlaterally -- which is 0.002 nm past the "
            "channel's free lateral reach of 1.598 nm, so at its MOUTH rather than in open "
            "water, but reachable all the same.  The "
            "window does not choose between the two; checks/check_puller_route.py does, and "
            "it has to be run on the steer BEFORE the production windows."),
        "v6": (
            "AS DRAWN (v6).  The SHAPES are rebuilt so that the innermost leaflet site falls "
            "at 1.70 nm in all three, and the window grid is then the one 1.70-4.60 nm ruler "
            "the sphere already used: 30\nwindows, 80 molecules, nothing else changed.  The "
            "vesicle's lumen goes 1.10 -> 1.30 nm and the two discs' channel 2.40 -> 2.60 nm. "
            "Both solve EXACTLY at 80 molecules, because the lumen and the\ngap are free "
            "parameters and 1.70 nm is (lumen + 0.40) and (gap/2 + 0.40).  Window 1's inner "
            "end reaches 1.206 nm in both, against water edges at 1.118 and 1.112 nm -- a "
            "0.09 nm contact.\n"
            "WHAT IT COSTS, and it is only the vesicle that pays.  Its wall thins 1.18 -> "
            "1.03 nm, so the two leaflet centre shells close from 0.38 to 0.23 nm apart and "
            "the leaflet ratio falls 1.58 -> 1.29\n(Guo's 600-peptide vesicle is 1.54).  Its "
            "water-exposed backbone share falls 0.848 -> 0.800, still above the 0.53-0.75 "
            "band of every real aggregate.  MEASURED against the current build it is "
            "otherwise\nBETTER: minimum bead separation 0.184 -> 0.211 nm, lumen water 34 -> "
            "56 beads, no vacuum band.  The two discs are unchanged in every packing measure, "
            "as they must be -- widening the channel only\nseparates two discs that were "
            "already apart -- and their exposure stays 0.649.\n"
            "THE ONE WARNING.  A 4000-ray test from the lumen centre asks whether a water "
            "bead (0.235 nm) could pass the wall.  Today's build seals it, 0 rays open, "
            "widest gap 0.177 nm.  This one is at the\nthreshold: 2 rays of 4000 open, widest "
            "gap 0.243 nm.  One step further, a 1.35 nm lumen, and it is 0.263 nm.  So 1.70 nm "
            "is the LAST innermost-window radius this architecture reaches at 80\nmolecules, "
            "and whether the wall holds is a question for the shape gate, not for a ray cast "
            "through an un-minimised seed."),
    }
    as_drawn["v7"] = as_drawn["v6"]
    footer = (
        "HOW CLOSE CAN THE INNERMOST WINDOW BE, so the pulled molecule sits AMONG the water "
        "beads?  The two cavities give completely different answers, because one is a "
        "sphere and the other is a slab.  The molecule's own\nradial half-length is "
        "a = 0.494 nm, measured over 80 molecules; a Martini water bead is 0.47 nm across.\n"
        + CAVITY_PARA[a.windows_version] +
        "WHY THE VESICLE'S SINGLE INNER WINDOW IS NOT TAKEN.  A window is an independent "
        "equilibrium simulation, not a frame of a drag-through, so a molecule that belongs "
        "inside is simply built there -- the sphere arm's own\ninnermost finished window "
        "already sits 0.80 nm inside the aggregate.  What blocks it is SEEDING: "
        "run_detach_pmf.py cuts window frames from a steer, and a compressive steer stalls "
        "(phase 12 asked for r = 1.50 nm\nand reached 1.653 from a start of 2.13).  Building "
        "them instead costs a PORE: clearing one molecule's path needs other centres out to "
        "0.94 nm from the axis, a 33 degree cone, about 8 % of the shell.\n"
        "AND FOR THE VESICLE IT IS NOT NEEDED.  MEASURED on these seeds, water-exposed area "
        "per bead position (Shrake-Rupley, 0.235 nm probe): the vesicle exposes "
        + BB_AREA[a.windows_version] + " nm2 of "
        "backbone against a solid ball's 52.5, and its\nbackbone share nearly doubles, 0.419 "
        "to " + f"{EXPOSURE['vesicle']:.3f}" + ".  DiffTRe reweights the group energies of the whole box, so that enters the "
        "loss in its largest term in every frame, whatever the coordinate does.  A pore "
        "would change this\nvery number.  The vesicle's " + f"{EXPOSURE['vesicle']:.3f}"
        + " sits ABOVE the 0.53-0.75 band "
        "of every real aggregate this project has measured, so that arm is an extreme and "
        "not an interpolation.\n"
        "GEOMETRY, from the reference itself.  run5_martini21E's radial profile has its two "
        "backbone maxima 1.50 nm apart (r = 1.88 and 3.38 nm) with the rings between them, "
        "and an internal water compartment 2.86 nm\nacross at 0.906-1.088 x bulk.  A wall of "
        "1.60 nm reproduces that 1.50 nm separation exactly, and it is what both walls here "
        "are built at.  The reference's 1.80 nm is its profile's full width at half "
        "maximum,\nnot a construction parameter; using it as one opened a 0.50 nm vacuum "
        "band down the middle of every disc.  A CLOSED SHELL WITH THAT WALL AND THAT "
        "COMPARTMENT NEEDS 234 MOLECULES; we have 80, so the vesicle\nbuys its 1.10 nm lumen "
        "out of its wall, 1.18 nm.  Molecular volume 0.55 nm3, measured 0.537-0.550 on three "
        "independent structures.\n"
        "PROVENANCE.  Sphere: solid_sphere/blob_m21E_r, an EQUILIBRATED Martini "
        "2.1-E structure.  Vesicle and two-disc: built by build_80mer_shape_seeds.py, shown "
        "AS BUILT before energy minimisation.  Water bead\ncounts are PREDICTED from the "
        "cavity volume at 0.165 nm3 per bead; the campaign's shape gate measures them after "
        "solvation.  One frame through the centre, not an average.")
    footer = as_drawn[a.windows_version] + "\n" + footer

    # ⭐ THE SOLID TORUS is drawn whenever its seed exists for this version, so v4 and v5,
    # whose seed directories have none, are untouched. --without-torus forces the old three.
    torus_gro = (Path(a.prework) if a.prework != P_DEFAULT
                 else Path(a.prework).parent / SEED_DIR[a.windows_version]) / "torus" / "seed_torus80.gro"
    draw_torus = torus_gro.exists() and not a.without_torus and "torus" in WINDOWS
    n_panels = 4 if draw_torus else 3
    FIG_W = 18.4 * (n_panels + (n_panels - 1) * 0.10) / 3.20

    n_foot = footer.count("\n") + 1
    # ⚑ THE LAYOUT IS IN INCHES, not in figure fractions, so that a longer footer grows
    # the footer band ALONE and every version's panels stay the same size on the page.
    # Sizing by fraction made v6 half again as tall as v4 and blew the panels up with it.
    # 1.50, not matplotlib's nominal 1.2: the effective line advance was MEASURED from two
    # versions that overflowed by 18 and 110 px. The guard after the draw is what proves it.
    panels_only = PANELS_ONLY.get(a.windows_version, False) and not a.with_detail
    if panels_only:
        # One row, and the page is sized to the panels themselves so no empty band is
        # left where the removed rows were. A panel's axes is 11.10 x 12.80 data units
        # with an equal aspect, so its box aspect is fixed at 1.153; three of them plus
        # two wspace gaps fill the 0.030-0.982 span, which sets the width and hence the
        # height. The margins above and below the panel block are then made equal.
        # ⚑ n_panels, not a hardcoded 3: adding the torus widens the PAGE and leaves every
        # panel the same size, rather than shrinking four panels into a three-panel page.
        span_units = n_panels + (n_panels - 1) * 0.10
        w_in = FIG_W * (0.982 - 0.030) / span_units           # one panel, inches
        row_in = w_in * (2 * 5.55 + 1.70) / (2 * 5.55)        # its ylim / xlim span
        # ⚑ 1.90 in is the title block; without it only the per-panel titles need
        # headroom, so the page loses that whole band instead of keeping it blank.
        TOP_IN = 1.90 if TITLE_BLOCK.get(a.windows_version, True) else 0.62
        BOT_IN = 0.50
        FIG_H = TOP_IN + row_in + BOT_IN
        y_gs_lo, y_gs_hi = BOT_IN / FIG_H, 1.0 - TOP_IN / FIG_H
        y_t1, y_t2 = 1.0 - 0.553 / FIG_H, 1.0 - 1.185 / FIG_H
        FOOT_TOP = y_wall = None
    else:
        FOOT_IN = max(3.839, n_foot * FOOT_PT * 1.50 / 72.0 + 0.45)   # footer top, from bottom
        WALL_IN = FOOT_IN + 0.775                                     # the wall note above it
        GSB_IN = FOOT_IN + 1.675                                      # the panel block's floor
        FIG_H = GSB_IN + 8.310 + 1.975                                # + panels + title block
        y_gs_lo, y_gs_hi = GSB_IN / FIG_H, 1.0 - 1.975 / FIG_H
        y_t1, y_t2 = 1.0 - 0.553 / FIG_H, 1.0 - 1.185 / FIG_H
        FOOT_TOP, y_wall = FOOT_IN / FIG_H, WALL_IN / FIG_H

    prework = Path(a.prework)
    if a.prework == P_DEFAULT:                     # follow the version unless overridden
        prework = prework.parent / SEED_DIR[a.windows_version]
    sphere_gro = (REPO / "PMF_prework" / "binding_free_energy/monomer_detachment_umbrella" / "solid_sphere"
                  / "blob_m21E_r" / "eq" / "eq.gro")
    vesicle_gro = prework / "vesicle" / "seed_vesicle80.gro"
    bidisc_gro = prework / "bidisc" / "seed_bidisc80.gro"
    missing = [p_ for p_ in (sphere_gro, vesicle_gro, bidisc_gro) if not p_.exists()]
    if missing:
        raise SystemExit("missing input structures:\n  " + "\n  ".join(str(x) for x in missing)
                         + "\nRun `campaign_hand_built_shapes.sh prework <shape>` first, or point "
                           "--prework at wherever the seeds were built.")

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    fig.patch.set_facecolor("white")
    gs = (fig.add_gridspec(1, n_panels, left=0.024, right=0.976, top=y_gs_hi, bottom=y_gs_lo,
                           wspace=0.10)
          if panels_only else
          fig.add_gridspec(4, n_panels, height_ratios=[1.0, 0.145, 0.145, 0.26],
                           left=0.030, right=0.982, top=y_gs_hi, bottom=y_gs_lo,
                           wspace=0.10, hspace=0.36))

    _count = "four" if draw_torus else "three"
    if TITLE_BLOCK.get(a.windows_version, True):
      fig.text(0.5, y_t1, f"The {_count} 80-molecule detachment targets of September Campaign 1",
               ha="center", va="top", fontsize=19, fontweight="bold", color=C_TEXT)
      fig.text(0.5, y_t2,
             "Central cross-section, " + f"{a.slab:.1f}" + f" nm thick, all {_count} at the same scale, "
             "every bead at its own van der Waals radius and coloured by bead position.\n"
             "The two thin black circles on each panel are its FIRST and LAST umbrella window: "
             "the pull coordinate is a distance from the aggregate centre, so a window's locus "
             "is a sphere."
             + ("" if panels_only else
                "\nUnder each panel is that shape's whole window grid, one tick per "
                "window, coloured by what the pulled molecule sits in there."),
             ha="center", va="top", fontsize=11, color=C_SUB, linespacing=1.5)

    # ---------------- sphere ----------------
    ax = fig.add_subplot(gs[0, 0])
    draw_panel(ax, read_mols(sphere_gro), a.slab,
               "SPHERE  \u2014  solid",
               "80 molecules, radius 2.19 nm, no internal water\n"
               "the puller starts at r = 2.13 nm, peptide reaches 2.56 nm",
               shape="sphere",
               annotations=[("peptide all the way\nthrough: no cavity", (0.0, 0.0), (1.55, -2.75))])

    # ---------------- vesicle ----------------
    ax = fig.add_subplot(gs[0, 1])
    draw_panel(ax, read_mols(vesicle_gro), a.slab,
               "VESICLE  \u2014  hollow shell",
               VESICLE_SUB[a.windows_version],
               shape="vesicle",
               water=Circle((0, 0), GEOMETRY["vesicle"]["inner"], facecolor=C_WATER,
                            edgecolor="#7fa8cc", lw=1.0, zorder=1),
               annotations=[(VESICLE_LUMEN_NOTE[a.windows_version], (-0.60, -0.60), (-2.45, -2.55)),
                            (VESICLE_INNER_NOTE[a.windows_version], (0.90, 0.90), (2.75, 1.05)),
                            (VESICLE_OUTER_NOTE[a.windows_version], (1.60, 1.15), (3.05, 2.25))])

    # ---------------- bidisc ----------------
    ax = fig.add_subplot(gs[0, 2])
    draw_panel(ax, read_mols(bidisc_gro), a.slab,
               "TWO BILAYER DISCS  \u2014  water channel",
               BIDISC_SUB[a.windows_version],
               shape="bidisc",
               water=Rectangle((-2.09, -BIDISC_GAP[a.windows_version] / 2), 4.18, BIDISC_GAP[a.windows_version],
                               facecolor=C_WATER, edgecolor="#7fa8cc", lw=1.0, zorder=1),
               annotations=[(BIDISC_CHANNEL_NOTE[a.windows_version], (1.30, 0.0), (3.15, -0.55)),
                            ("40 molecules per disc,\n20 in each leaflet", (-1.05, 2.30), (-2.55, 3.35))])

    # ---------------- solid torus ----------------
    # ⚑ A SOLID torus: the dough is filled with peptide and the water is in the CENTRAL
    # HOLE only. That is a different object from Guo's "toroid vesicle", which is a closed
    # bilayer wrapped round a tube; at 80 molecules that one is impossible, because the
    # ring closes on itself for any tube lumen above 0.24 nm. This one is comfortable.
    # ⚑ In an x-z cross-section a ring is cut TWICE, so the panel shows two rope sections
    # with the hole between them -- which is exactly what slicing a doughnut looks like.
    if draw_torus:
        ax = fig.add_subplot(gs[0, 3])
        draw_panel(ax, read_mols(torus_gro), a.slab,
                   "SOLID TORUS  \u2014  water in the hole",
                   "80 molecules, ring R = 3.48 nm, dough 1.60 nm solid peptide\n"
                   "hole radius 2.68 nm; the puller starts at r = 4.28 nm",
                   shape="torus",
                   # ⚑ A CIRCLE, not a rectangle. The ring lies in the plane this panel
                   # draws, so the slice cuts the doughnut's equator and the hole appears
                   # as a disc of radius R - a = 2.683 nm, not as a slab.
                   water=Circle((0, 0), 2.683, facecolor=C_WATER,
                                edgecolor="#7fa8cc", lw=1.0, zorder=1),
                   annotations=[("hole, \u2248 298 water beads,\nopen to bulk above and below",
                                 (0.0, 0.0), (0.0, 0.0)),
                                ("dough is SOLID peptide:\n1.34 molecule-lengths thick,\n"
                                 "a micelle section, not a bilayer",
                                 (0.0, 3.48), (2.45, 4.35))])

    if panels_only:
        fig.savefig(Path(a.out), dpi=SAVE_DPI, facecolor="white")
        print(f"wrote {a.out}")
        return

    for col, shape in enumerate(("sphere", "vesicle", "bidisc")):
        draw_window_ruler(fig.add_subplot(gs[1, col]), shape)
        draw_exposure_bar(fig.add_subplot(gs[2, col]), shape)

    axk = fig.add_subplot(gs[3, 0])
    draw_molecule_key(axk)
    axk.set_title("one diphenylalanine molecule, at the same scale as the panels",
                  fontsize=10.5, color=C_TEXT, pad=2)

    axl = fig.add_subplot(gs[3, 1:])
    axl.axis("off")
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=13,
                      markerfacecolor=COLOR[n], markeredgecolor="#333333",
                      label=f"{n}   {BEAD_TYPE[n]},  radius {RADIUS_A[n]:.2f} Å")
               for n in ["BB", "SC1", "SC2", "SC3"]]
    handles.append(Line2D([], [], marker="s", linestyle="none", markersize=13,
                          markerfacecolor=C_WATER, markeredgecolor="#7fa8cc",
                          label="water region (not drawn bead by bead)"))
    handles.append(Line2D([], [], marker="o", linestyle="none", markersize=13,
                          markerfacecolor="white", markeredgecolor="#222222",
                          markeredgewidth=1.6, label="the pulled molecule"))
    for colour, label in ((C_WIN_WALL, "umbrella window, puller touching the aggregate"),
                          (C_WIN_BULK, "umbrella window, puller in bulk water")):
        handles.append(Line2D([], [], marker="|", linestyle="none", markersize=15,
                              markeredgewidth=2.4, color=colour, label=label))
    handles.append(Line2D([], [], color="#111111", lw=2.6, marker=">", markersize=8,
                          label="the pull vector the windows run along"))
    handles.append(Line2D([], [], color=C_REJECT, lw=1.8, linestyle=(0, (4, 2)),
                          marker=">", markersize=7, label="a vector considered and rejected"))
    axl.legend(handles=handles, loc="upper left", ncol=2, frameon=False,
               fontsize=10.2, handletextpad=0.8, labelspacing=0.6, columnspacing=1.6,
               title="bead position, and what each one is in stock Martini 3",
               title_fontsize=10.5, alignment="left")
    fig.text(0.415, y_wall,
             "Every wall is built backbone OUT and side chains IN on both faces.\n"
             "That is measured, not chosen: all 22 finished held-out tests bury\n"
             "their side chains, and the charges sit on the backbone beads,\n"
             "Q5 +1 and Q5 -1, with every ring bead at 0.0.",
             ha="left", va="top", fontsize=9.4, color=C_TEXT, linespacing=1.5)

    # The two cavity paragraphs are arithmetic about THAT version's own lumen and channel,
    # so they change when v6 rebuilds the shapes. a = 0.494 nm throughout.
    t_foot = fig.text(0.025, FOOT_TOP, footer, ha="left", va="top", fontsize=FOOT_PT,
                      color=C_FOOT,
             linespacing=1.55)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    bb = t_foot.get_window_extent(fig.canvas.get_renderer())
    if bb.y0 < 0:
        raise SystemExit(f"the footer runs {abs(bb.y0):.0f} px off the bottom of the canvas; "
                         f"matplotlib would have clipped it silently. Raise FIG_H.")
    fig.savefig(out, dpi=170, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

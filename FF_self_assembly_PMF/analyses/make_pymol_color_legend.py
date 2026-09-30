#!/usr/bin/env python3
"""Bead color/size key for the PyMOL viewer scripts (pymol_800ff_view.pml /
pymol_ff21E_view.pml), across all six force fields in sixff_panel_800mol plus
martini_simulations/FF_martini21E. Every script in that family colors by
bead POSITION (BB=green, SC1=orange, SC2=pink, SC3=brown); this figure is the
one place all six force fields' actual bead type and vdW size per position are
shown side by side, so nobody has to open all six scripts to compare them.

Colors are PyMOL's own named RGB values (wiki.pymol.org "Color Values", Simple
named colours table), not re-chosen -- the whole point of the figure is to
document the colors already committed to in the real .pml files.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path

# PyMOL's own named-color RGB triplets (0-1), confirmed against
# wiki.pymol.org/index.php/Color_Values, 2026-09-01.
PYMOL_RGB = {
    "green":  (0.00, 1.00, 0.00),
    "orange": (1.00, 0.50, 0.00),
    "pink":   (1.00, 0.65, 0.85),
    "brown":  (0.65, 0.32, 0.17),
}
POSITIONS = ["BB", "SC1", "SC2", "SC3"]
POSITION_COLOR = {"BB": "green", "SC1": "orange", "SC2": "pink", "SC3": "brown"}

# (row label, script file, [ (type, vdW radius in A) for BB, SC1, SC2, SC3 ])
ROWS = [
    ("Martini 3 stock\n(run1_stock_SC4TC5-Q5)",
     "pymol_800ff_view.pml",
     [("Q5", "2.35"), ("SC4", "2.05"), ("TC5", "1.70"), ("TC5", "1.70")]),
    ("Martini 3, SC4/SC4/SC4-Q4\n(run2_SC4SC4-Q4)",
     "pymol_800ff_view.pml",
     [("Q4", "2.35"), ("SC4", "2.05"), ("SC4", "2.05"), ("SC4", "2.05")]),
    ("Martini 3, SC3/SC3/SC3-Q3\n(run3_SC3SC3-Q3)",
     "pymol_800ff_view.pml",
     [("Q3", "2.35"), ("SC3", "2.05"), ("SC3", "2.05"), ("SC3", "2.05")]),
    ("Martini 3, SC4/SC5/SC5-Q4\n(run4_SC4SC5-Q4)",
     "pymol_800ff_view.pml",
     [("Q4", "2.35"), ("SC4", "2.05"), ("SC5", "2.05"), ("SC5", "2.05")]),
    ("Martini 2.1-E\n(run5_martini21E; = FF_martini21E)",
     "pymol_800ff_view.pml / pymol_ff21E_view.pml",
     [("Qd/Qa", "2.35"), ("SC4*", "2.15"), ("SC4*", "2.15"), ("SC4*", "2.15")]),
    ("Martini 2.1-C\n(run6_martini21C)",
     "pymol_800ff_view.pml",
     [("Qd/Qa", "2.35"), ("SC4*", "2.15"), ("SC4*", "2.15"), ("SC4*", "2.15")]),
]

C_BG = "#FFFFFF"
C_TITLE = "#1a1a1a"
C_SUB = "#444444"
C_TEXT = "#1a1a1a"
C_MODEL = "#1a1a1a"
C_SCRIPT = "#7a7a7a"
C_GRID = "#dddddd"
C_HEADER_TXT = "#1a1a1a"
C_FOOT = "#555555"

MODEL_COL_W = 0.30
DATA_COL_W = (0.985 - 0.02 - MODEL_COL_W) / 4
COL_X0 = [0.02 + MODEL_COL_W + i * DATA_COL_W for i in range(4)]

TOP = 0.865
BOTTOM = 0.155
N_SLOTS = 1 + len(ROWS)  # header row + 6 data rows
SLOT_H = (TOP - BOTTOM) / N_SLOTS


def slot_y(i):
    """Top y of slot i (0 = header row, 1..6 = data rows)."""
    return TOP - i * SLOT_H


def draw_swatch(ax, x, y, color_name, size=0.016):
    ax.add_patch(Rectangle((x, y - size / 2), size, size,
                            facecolor=PYMOL_RGB[color_name],
                            edgecolor="#999999", linewidth=0.6, zorder=3))


def main():
    fig = plt.figure(figsize=(12.0, 7.4), dpi=150)
    fig.patch.set_facecolor(C_BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # -- Title -----------------------------------------------------------
    ax.text(0.5, 0.965, "PyMOL viewer scripts — bead color & size key",
            ha="center", va="center", fontsize=16, fontweight="bold", color=C_TITLE)
    ax.text(0.5, 0.925,
            "Diphenylalanine (FF), 800/1200/1600-molecule held-out tests. Every script colors by bead POSITION\n"
            "(same color = same position in every force field); vdW radius shown is each system's OWN sigma / 2.",
            ha="center", va="center", fontsize=9.3, color=C_SUB)

    # -- Header row: position name + its fixed color ----------------------
    hy = slot_y(0) - SLOT_H / 2
    ax.text(0.02, hy, "Force field  (script file)", ha="left", va="center",
            fontsize=9.6, fontweight="bold", color=C_HEADER_TXT)
    for j, pos in enumerate(POSITIONS):
        cx = COL_X0[j] + DATA_COL_W / 2
        draw_swatch(ax, cx - 0.05, hy, POSITION_COLOR[pos], size=0.020)
        ax.text(cx + 0.005, hy, pos, ha="left", va="center",
                fontsize=10.5, fontweight="bold", color=C_HEADER_TXT)
    ax.plot([0.02, 0.985], [slot_y(0) - SLOT_H, slot_y(0) - SLOT_H],
            color="#888888", linewidth=1.1, zorder=2)

    # -- Data rows ---------------------------------------------------------
    for i, (label, script, cells) in enumerate(ROWS, start=1):
        ry = slot_y(i) - SLOT_H / 2
        ax.text(0.02, ry + 0.010, label, ha="left", va="center",
                fontsize=9.3, fontweight="bold", color=C_MODEL, linespacing=1.35)
        ax.text(0.02, ry - 0.038, script, ha="left", va="center",
                fontsize=6.7, color=C_SCRIPT, family="monospace")
        for j, (typ, rad) in enumerate(cells):
            pos = POSITIONS[j]
            cx = COL_X0[j] + 0.012
            draw_swatch(ax, cx, ry, POSITION_COLOR[pos])
            ax.text(cx + 0.026, ry + 0.008, typ, ha="left", va="center",
                    fontsize=9.6, fontweight="bold", color=C_TEXT, family="monospace")
            ax.text(cx + 0.026, ry - 0.022, f"{rad} Å", ha="left", va="center",
                    fontsize=7.6, color=C_SUB, family="monospace")
        if i < len(ROWS):
            yb = slot_y(i) - SLOT_H
            ax.plot([0.02, 0.985], [yb, yb], color=C_GRID, linewidth=0.8, zorder=1)

    # -- Footnotes -----------------------------------------------------------
    foot_lines = [
        "*  Martini 2.1's “SC4” is a different, independently-defined bead than Martini 3's “SC4” (same label, different force field):",
        "   sigma = 0.430 nm here (recovered from martini_v2.1.itp's own C6/C12 row, comb-rule 1) vs 0.410 nm in every Martini-3 row above.",
        "Martini 3's “SC” class (SC1–SC6) fixes sigma = 0.410 nm across all its polarity sublevels — SC3/SC4/SC5 differ in chemistry (epsilon), not size.",
        "BB is Qd (N-terminal, charge +1) on one residue and Qa (C-terminal, charge -1) on the other in Martini 2.1, vs one shared “Q5”/“Q4”/“Q3” type in Martini 3 — same sigma either way.",
        "Colors are PyMOL's own named RGB values (wiki.pymol.org, Color Values page), not chosen for this figure.",
    ]
    fy = BOTTOM - 0.020
    for k, line in enumerate(foot_lines):
        ax.text(0.02, fy - k * 0.023, line, ha="left", va="center",
                fontsize=7.3, color=C_FOOT)

    out_dir = Path(__file__).resolve().parent.parent / "output" / "all_simulations_figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "pymol_color_legend.png"
    fig.savefig(out_path, facecolor=C_BG, bbox_inches=None)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

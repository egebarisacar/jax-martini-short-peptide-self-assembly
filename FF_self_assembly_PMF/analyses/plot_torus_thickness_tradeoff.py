#!/usr/bin/env python3
"""Why a THICKER solid torus looks less sparse than a thinner one, not more.

Asked on 2026-09-11: if the 1.6 nm dough looked too sparse, surely the fix is a
NARROWER torus? It is the other way round, and the reason is one line of geometry.

A solid torus of ring radius R and tube (dough) radius r has

    volume   V = 2 pi^2 R r^2        surface   A = 4 pi^2 R r

The 80 molecules fix V, because they are packed at a measured density. Eliminating
R between the two gives

    A = 2 V / r

so the skin is INVERSELY proportional to the dough radius. Thinning the dough makes
the rope longer (R grows as 1/r^2) and its skin bigger, so the same 80 molecules have
MORE surface to cover and the object looks sparser, not denser.

Checked against the two tori actually built: V = 44.0 nm^3 gives 110.0 nm^2 at
r = 0.8 nm and 88.0 nm^2 at r = 1.0 nm, which are the areas those seeds measured.

The limit is the hole. Hole radius is R - r, and it closes at r = (V / 2 pi^2)^(1/3),
beyond which the shape is not a torus at all.
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "FF_self_assembly_PMF/output/all_simulations_figures/torus_thickness_tradeoff.png"

V_NM3 = 44.0        # 80 molecules at the seed builder's measured density
N_MOL = 80
WATER_BEAD_NM = 0.47   # Martini 3 regular-water bead diameter

# The two tori that were actually built, and the other three shapes, from update.md part 21.
BUILT = [(1.60, 1.375, "1.6 nm\n(removed)"), (2.00, 1.100, "2.0 nm\n(built)")]
REFERENCE = [("solid sphere", 0.753, "#8c564b"),
             ("hollow vesicle", 1.120, "#2b7bb9"),
             ("two discs", 1.213, "#d95f02")]


def area_per_molecule(r_nm):
    """A / N for a solid torus of tube radius r at fixed volume. A = 2V/r."""
    return 2.0 * V_NM3 / (r_nm * N_MOL)


def hole_radius(r_nm):
    """R - r, with R set by the fixed volume."""
    return V_NM3 / (2.0 * np.pi**2 * r_nm**2) - r_nm


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    args = ap.parse_args()

    r_close = (V_NM3 / (2.0 * np.pi**2)) ** (1.0 / 3.0)

    # Verify the closed form against the two seeds before drawing anything with it.
    for dough, recorded, _ in BUILT:
        got = area_per_molecule(dough / 2.0)
        if abs(got - recorded) > 0.005:
            raise SystemExit(f"A = 2V/r gives {got:.3f} nm^2 at dough {dough} nm, "
                             f"but that seed measured {recorded:.3f} nm^2")

    dough = np.linspace(0.90, 2.0 * r_close, 400)
    r = dough / 2.0

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.3))

    ax = axes[0]
    for name, val, colour in REFERENCE:
        ax.axhline(val, color=colour, lw=1.1, ls=":", zorder=1)
        ax.text(0.95, val, f" {name}  {val:.3f}", color=colour, fontsize=8.5,
                va="bottom", ha="left")
    ax.plot(dough, area_per_molecule(r), color="#14713a", lw=2.4, zorder=3,
            label="solid torus, 80 molecules at fixed volume")
    for d, val, label in BUILT:
        ax.plot([d], [val], marker="o", ms=10, mfc="#d94801", mec="white", mew=1.5, zorder=5)
        ax.annotate(label, xy=(d, val), xytext=(d, val + 0.30), fontsize=9,
                    ha="center", color="#7a2b00",
                    arrowprops=dict(arrowstyle="->", color="#7a2b00", lw=1.0))
    ax.annotate("THINNER dough → more skin → looks sparser",
                xy=(1.05, area_per_molecule(1.05 / 2.0)), xytext=(1.45, 2.35),
                fontsize=10, color="#a00000", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#a00000", lw=1.4))
    ax.set_xlabel("dough thickness, tube diameter  (nm)")
    ax.set_ylabel("surface area per molecule  (nm$^2$)")
    ax.set_title("Surface per molecule goes as $1/r$, so thicker is denser", fontsize=12)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_ylim(0.5, 2.7)

    ax = axes[1]
    ax.axhline(0.0, color="0.35", lw=1.0)
    ax.axhspan(0.0, WATER_BEAD_NM / 2.0, color="#f2c4c4", alpha=0.6, zorder=0,
               label=f"hole too small for one water bead (< {WATER_BEAD_NM/2:.2f} nm)")
    ax.plot(dough, hole_radius(r), color="#2b7bb9", lw=2.4, zorder=3,
            label="hole radius  $R - r$")
    ax.axvline(2.0 * r_close, color="#a00000", lw=1.4, ls="--", zorder=4)
    ax.text(2.0 * r_close - 0.05, 1.05, f"hole closes at {2.0*r_close:.2f} nm dough\n"
                                        "— not a torus beyond this",
            color="#a00000", fontsize=9, ha="right", va="top", fontweight="bold")
    for d, _, label in BUILT:
        ax.plot([d], [hole_radius(d / 2.0)], marker="o", ms=10, mfc="#d94801",
                mec="white", mew=1.5, zorder=5)
        ax.annotate(f"{hole_radius(d/2.0):.2f} nm", xy=(d, hole_radius(d / 2.0)),
                    xytext=(d, hole_radius(d / 2.0) + 0.22), fontsize=9, ha="center",
                    color="#7a2b00")
    ax.set_xlabel("dough thickness, tube diameter  (nm)")
    ax.set_ylabel("hole radius  (nm)")
    ax.set_title("The ceiling: thicker dough eats the hole", fontsize=12)
    ax.legend(loc="lower left", fontsize=9)
    ax.set_ylim(-0.15, 3.05)

    for ax in axes:
        ax.set_xlim(0.90, 2.0 * r_close + 0.10)
        ax.grid(alpha=0.22, lw=0.6)

    fig.suptitle("A narrower torus would look MORE sparse, not less: at fixed volume "
                 "the skin grows as 1/r", fontsize=13.0)
    fig.text(0.5, 0.015,
             f"Solid torus, ring radius R and tube radius r, holding {N_MOL} FF molecules at the "
             f"seed builder's measured density, V = {V_NM3:.1f} nm$^3$. Volume 2$\\pi^2 R r^2$ and "
             f"surface 4$\\pi^2 R r$ give A = 2V/r once R is eliminated, checked against both seeds "
             f"(110.0 nm$^2$ at 1.6 nm dough, 88.0 nm$^2$ at 2.0 nm). Reference areas per molecule "
             f"are the other three shapes, update.md 2026-09-11 part 21. "
             f"⚑ This is SURFACE coverage, which is what a rendering shows; the measured 3-D "
             f"bead-to-bead gap barely moves between the two tori, 0.277 nm against 0.290 nm.",
             ha="center", va="bottom", fontsize=7.9, wrap=True)

    fig.tight_layout(rect=(0, 0.075, 1, 0.935))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=175)
    print(f"A = 2V/r verified against both built seeds")
    print(f"hole closes at dough = {2.0*r_close:.3f} nm")
    for d, val, _ in BUILT:
        print(f"  dough {d:.2f} nm -> area/molecule {area_per_molecule(d/2):.3f} nm^2 "
              f"(recorded {val:.3f}), hole radius {hole_radius(d/2):.3f} nm")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Where the 80-molecule training target's fit range sits on its own source curve.

Answers one question asked on 2026-09-11: the free-energy curves plotted during
training never dip at 2.765 nm, so is 2.765 nm really the minimum?

It is, and both readings are right. The training target is a 22-point slice of a
longer weighted-histogram-analysis-method (WHAM) curve. The slice starts at
2.80 nm and the curve's minimum is at 2.765 nm, so the minimum falls 0.035 nm
outside the slice, off the left edge of every training figure. Inside its own
range the target has no well at all -- its deepest point is its first point.

Left panel  : the full WHAM curve with the target's fit range shaded.
Right panel : the target exactly as training sees it, same y scale.

Inputs, both read and never written:
  PMF_prework/binding_free_energy/monomer_detachment_umbrella/pmf_results/pmf_m21E_r.npz   (full curve)
  FF_self_assembly_PMF/targets/ff_80mer_303K/reference/pmf_m21E_r.npz  (target)
"""
import argparse
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
FULL = REPO / "PMF_prework/binding_free_energy/monomer_detachment_umbrella/pmf_results/pmf_m21E_r.npz"
TARGET = REPO / "FF_self_assembly_PMF/targets/ff_80mer_303K/reference/pmf_m21E_r.npz"
OUT = REPO / "FF_self_assembly_PMF/output/all_simulations_figures/target_80mer_fit_range_vs_full_pmf.png"

PLATEAU = (4.0, 5.0)


def load_full():
    """The WHAM curve, restricted to the bins refine_pmf.py marked trusted.

    w_jac is the Jacobian-corrected branch, the one the target was cut from.
    It is shifted so the 4.0-5.0 nm plateau sits at zero, which is the same
    reference the target uses.
    """
    d = np.load(FULL)
    keep = d["trusted"].astype(bool)
    r, w = d["r"][keep], d["w_jac"][keep]
    plateau = (r >= PLATEAU[0]) & (r <= PLATEAU[1])
    if not plateau.any():
        raise SystemExit(f"no bins in the {PLATEAU[0]}-{PLATEAU[1]} nm plateau")
    return r, w - w[plateau].mean()


def load_target():
    d = np.load(TARGET)
    return d["r_fit"], d["w_target"], float(d["depth"]), float(d["position"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    args = ap.parse_args()

    for p in (FULL, TARGET):
        if not p.is_file():
            raise SystemExit(f"missing input: {p}")

    r_full, w_full = load_full()
    r_tgt, w_tgt, depth, position = load_target()

    i_min = int(np.argmin(w_full))
    r_min, w_min = r_full[i_min], w_full[i_min]
    j_min = int(np.argmin(w_tgt))

    # The claim this figure exists to check: the target's own deepest point is its
    # first point, so training never sees the bottom of the well.
    if j_min != 0:
        raise SystemExit(f"target's deepest point is index {j_min}, not its left edge -- "
                         "this figure's caption no longer describes the data")
    gap = r_tgt[0] - r_min
    left_out = int((r_full < r_tgt[0]).sum())

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), sharey=True)

    ax = axes[0]
    ax.axhline(0.0, color="0.55", lw=0.8, ls=":", zorder=1)
    ax.axvspan(r_tgt[0], r_tgt[-1], color="#cfe0f3", alpha=0.55, zorder=0,
               label=f"training fit range  {r_tgt[0]:.2f}-{r_tgt[-1]:.2f} nm")
    ax.plot(r_full, w_full, color="#1f6fb4", lw=2.0, zorder=3,
            label=f"full WHAM curve, Martini 2.1-E  ({r_full[0]:.2f}-{r_full[-1]:.2f} nm)")
    ax.plot([r_min], [w_min], marker="o", ms=9, mfc="#d94801", mec="white", mew=1.4,
            zorder=5, label=f"true minimum  {-w_min:.2f} kJ/mol at {r_min:.3f} nm")
    ax.axvline(r_tgt[0], color="#d94801", lw=1.2, ls="--", zorder=4)
    ax.annotate(f"training starts here, {gap*1000:.0f} pm to the RIGHT of the minimum\n"
                f"{left_out} trusted bins lie outside the fit range",
                xy=(r_tgt[0], w_min), xytext=(3.22, w_min + 8.0),
                fontsize=9.5, color="#7a2b00",
                arrowprops=dict(arrowstyle="->", color="#7a2b00", lw=1.1))
    ax.set_title("The curve the target was cut from", fontsize=12)
    ax.set_xlabel("monomer-to-aggregate centre distance  (nm)")
    ax.set_ylabel("free energy along the coordinate  $w(r)$  (kJ/mol)")
    ax.legend(loc="lower right", fontsize=8.8, framealpha=0.93)

    ax = axes[1]
    ax.axhline(0.0, color="0.55", lw=0.8, ls=":", zorder=1)
    ax.axvspan(r_tgt[0], r_tgt[-1], color="#cfe0f3", alpha=0.55, zorder=0)
    ax.plot(r_tgt, w_tgt, color="#14713a", lw=2.4, marker="o", ms=3.4, zorder=3,
            label="training target, 22 points")
    ax.plot([r_tgt[0]], [w_tgt[0]], marker="*", ms=17, mfc="#14713a", mec="white",
            mew=1.2, zorder=5,
            label=f"deepest point is the EDGE  {depth:.2f} kJ/mol at {position:.2f} nm")
    ax.set_title("The target as every training figure plots it", fontsize=12)
    ax.set_xlabel("monomer-to-aggregate centre distance  (nm)")
    ax.legend(loc="lower right", fontsize=8.8, framealpha=0.93)

    for ax in axes:
        ax.set_xlim(2.45, 5.05)
        ax.grid(alpha=0.22, lw=0.6)

    fig.suptitle("The 80-molecule training target starts 35 pm above its own minimum, "
                 "so no training figure can show the well bottom", fontsize=13.0)
    fig.text(0.5, 0.012,
             f"Left: Martini 2.1-E monomer-detachment curve, 24 umbrella windows, "
             f"r = 2.70-5.00 nm, 50 ns each, Jacobian-corrected branch w_jac of "
             f"pmf_results/pmf_m21E_r.npz, trusted bins only, zeroed on its "
             f"{PLATEAU[0]:.1f}-{PLATEAU[1]:.1f} nm plateau. "
             f"Right: targets/ff_80mer_303K/reference/pmf_m21E_r.npz as loaded by training. "
             f"The target's recorded depth {depth:.2f} kJ/mol is the value at its fit edge, "
             f"not the well bottom; the curve's own minimum is {-w_min:.2f} kJ/mol at "
             f"{r_min:.3f} nm. Recorded as important.md Q119.5; no run on disk was changed.",
             ha="center", va="bottom", fontsize=7.9, wrap=True)

    fig.tight_layout(rect=(0, 0.075, 1, 0.935))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=175)
    print(f"true minimum        : {-w_min:.3f} kJ/mol at {r_min:.4f} nm")
    print(f"target fit edge     : {depth:.3f} kJ/mol at {position:.2f} nm")
    print(f"gap                 : {gap:.4f} nm, {left_out} trusted bins excluded")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

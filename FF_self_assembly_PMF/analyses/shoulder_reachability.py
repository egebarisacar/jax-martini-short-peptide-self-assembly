#!/usr/bin/env python3
"""Is the all-atom shoulder-to-well ratio reachable anywhere in this model's epsilon space?

THE QUESTION. Anderson et al. (J. Phys. Chem. B 2018, 122, 12331) report a dimer PMF with
a shoulder at 9.75 A worth 5.02 kJ/mol and a well at 6.25 A worth 29.29 kJ/mol -- a ratio
of 0.171. Their assignment is shoulder = ONE terminus-terminus contact, well = TWO, so a
small ratio means the second contact is worth much more than the first: cooperativity.
The Martini 2.1-E target has a ratio of 0.648, i.e. the second contact is worth only 1.54x
the first, close to simply additive. Before making the ratio a training target it is worth
knowing whether ANY point in the trainable epsilon space produces a small one.

HOW, WITHOUT NEW SIMULATION. Every optimizer iteration logs its own w(r) to
log/pmf_curve.txt. Across this fork that is a couple of thousand curves, each one the
model's answer at a different point in the grouped-epsilon space. Reading them costs
nothing and samples the space far more widely than any scan this project could afford.

⚠ WHAT THIS IS NOT. Optimization trajectories are a BIASED sample: they follow gradients
of the current loss, so they concentrate where that loss is low and never visit regions it
avoids. A ratio absent here is evidence that it is hard to reach, not proof that it is
impossible. Say so whenever this is quoted.

Usage:  shoulder_reachability.py [--out-root output] [--fig-name shoulder_reachability.png]
"""
import argparse, re, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
})

ANDERSON_RATIO = 5.02 / 29.29          # 0.171
FORK = Path(__file__).resolve().parent.parent


def load_target():
    d = np.load(FORK / "targets/ff_dimer_303K/reference/pmf_m21E_Pstar.npz")
    return d["r_fit"] * 10.0, d["w_target"]       # Angstrom, kJ/mol


def curves_from(path):
    """Every logged FFdimer curve in one run, oldest first."""
    out = []
    for line in open(path):
        if not line.strip().startswith("- FFdimer"):
            continue
        m = re.search(r"\[(.*?)\]", line, re.S)
        if not m:
            continue
        v = [float(x) for x in m.group(1).split(",") if x.strip()]
        if v:
            out.append(np.array(v))
    return out


def well_and_shoulder(r, w):
    """(well depth, well r, shoulder depth, shoulder r) below the far-field plateau.

    The shoulder is the slope MINIMUM between the well and the outer edge -- the place
    where the curve flattens on its way up. If the rise never slackens there is no
    shoulder and the shoulder entries come back as None.
    """
    if len(w) != len(r):
        return None
    plateau = w[-3:].mean()
    i = int(np.argmin(w))
    depth = plateau - w[i]
    if depth <= 0.05:
        return None                                  # no well worth speaking of
    slope = np.gradient(w, r)
    # A shoulder is a LOCAL minimum of the slope after the well -- a place where the
    # climb slackens and then steepens again.
    #
    # It must NOT be the global slope minimum over the outward half: as any PMF
    # approaches its plateau the slope decays to zero, so a global minimum always lands
    # in the tail. That mistake rejected the target's own shoulder at 8.5 A (slope
    # 0.780) in favour of a meaningless tail point at 12.5 A (slope 0.650).
    #
    # It must also sit meaningfully below the plateau: a wiggle in the last kJ/mol of a
    # decaying tail is noise, not a coordination feature. The floor is a tenth of the
    # well depth.
    floor = 0.10 * depth
    for j in range(i + 2, len(r) - 2):
        if plateau - w[j] < floor:
            break                                    # into the tail; stop looking
        if slope[j] < slope[j - 1] and slope[j] < slope[j + 1] and slope[j] >= 0:
            return depth, r[i], plateau - w[j], r[j]
    return depth, r[i], None, None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default=str(FORK / "output"))
    ap.add_argument("--fig-name", default="shoulder_reachability.png")
    cli = ap.parse_args(argv)

    r, wt = load_target()
    tgt = well_and_shoulder(r, wt)
    tgt_ratio = tgt[2] / tgt[0]
    print(f"  target (Martini 2.1-E): well {tgt[0]:.2f} kJ/mol at {tgt[1]:.1f} A, "
          f"shoulder {tgt[2]:.2f} at {tgt[3]:.1f} A, ratio {tgt_ratio:.3f}")
    print(f"  Anderson 2018         : ratio {ANDERSON_RATIO:.3f}\n")

    all_pts, per_run = [], {}
    for p in sorted(Path(cli.out_root).glob("**/log/pmf_curve.txt")):
        run = p.parent.parent
        pts = []
        for w in curves_from(p):
            res = well_and_shoulder(r, w)
            if res is None or res[2] is None:
                continue
            pts.append((res[0], res[2] / res[0]))
        if pts:
            per_run[run] = pts
            all_pts.extend(pts)
    if not all_pts:
        print("  no usable curves found"); return 1

    depths = np.array([p[0] for p in all_pts])
    ratios = np.array([p[1] for p in all_pts])
    print(f"  {len(all_pts)} curves with a resolvable shoulder, across {len(per_run)} runs")
    print(f"  ratio range achieved : {ratios.min():.3f} to {ratios.max():.3f}")
    print(f"  curves at or below Anderson's {ANDERSON_RATIO:.3f}: "
          f"{int((ratios <= ANDERSON_RATIO).sum())} of {len(ratios)}")
    print(f"  closest approach     : {ratios.min():.3f}  "
          f"({ratios.min()/ANDERSON_RATIO:.1f}x Anderson's value)")

    def draw(dest, highlight=None, title=""):
        fig, ax = plt.subplots(figsize=(6.6, 4.2))
        ax.scatter(depths, ratios, s=9, color="0.70", edgecolor="none",
                   label=f"all logged curves (n={len(ratios)})", zorder=2)
        if highlight is not None and len(highlight):
            hd = np.array([p[0] for p in highlight]); hr = np.array([p[1] for p in highlight])
            ax.plot(hd, hr, "-", color="#C1443C", lw=1.0, alpha=0.7, zorder=3)
            ax.scatter(hd, hr, s=22, color="#C1443C", edgecolor="white", linewidth=0.5,
                       zorder=4, label="this run's own trajectory")
        # Labels on the LEFT, where the point cloud is sparse: on the right they sit on
        # top of the target star and the dense well-depth cluster. Values are the ones
        # actually computed, never typed in by hand.
        ax.axhline(tgt_ratio, color="#1B6CA8", ls="--", lw=1.2)
        ax.text(depths.min(), tgt_ratio+0.018, f"Martini 2.1-E target, {tgt_ratio:.3f}",
                fontsize=7.5, color="#1B6CA8", ha="left")
        ax.axhline(ANDERSON_RATIO, color="#2A9D5C", ls="--", lw=1.2)
        ax.text(depths.min(), ANDERSON_RATIO+0.018,
                f"all-atom (Anderson 2018), {ANDERSON_RATIO:.3f}",
                fontsize=7.5, color="#2A9D5C", ha="left")
        ax.scatter([tgt[0]], [tgt_ratio], marker="*", s=190, color="#1B6CA8",
                   edgecolor="white", linewidth=0.7, zorder=5)
        ax.set_xlabel("dimer well depth (kJ/mol)")
        ax.set_ylabel("shoulder depth / well depth")
        ax.set_ylim(0, max(1.0, ratios.max()*1.05))
        ax.set_title(title or "Reachable shoulder-to-well ratios", fontsize=9.5)
        ax.legend(frameon=False, loc="upper right", fontsize=7.5)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest); plt.close(fig)

    for run, pts in per_run.items():
        draw(run / "analysis" / "shoulder_reachability" / cli.fig_name,
             highlight=pts, title=f"Shoulder-to-well ratio — {run.name}")
    combined = Path(cli.out_root) / "all_simulations_figures" / cli.fig_name
    draw(combined, highlight=None, title="Shoulder-to-well ratio, every logged curve")
    print(f"\n  wrote analysis/shoulder_reachability/{cli.fig_name} in {len(per_run)} runs")
    print(f"  plus {combined}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

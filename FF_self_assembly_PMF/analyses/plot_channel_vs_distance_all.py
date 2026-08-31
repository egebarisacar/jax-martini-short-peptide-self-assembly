"""Cross-run summary of the contact-channel measurement, over every simulation measured.

ONE figure, in output/all_simulations_figures/. Each simulation keeps only its own
channel_vs_distance.{png,csv,json}; a cross-run comparison does not belong inside a
single run's folder, where it goes stale as soon as another run finishes.

WHAT IT SHOWS. For each system, the backbone/backbone and outer-ring/outer-ring channel
shares in the two regions the dimer curve is read at, each divided by that channel's own
random baseline (6.25 % and 25.00 % for this 8-bead mapping). A value above 1 means the
channel carries more contacts than blind assignment would give.

THE POINT. Anderson et al. assign the all-atom shoulder to a terminus-terminus contact,
which predicts the backbone channel should strengthen with distance. If instead the ring
channel dominates everywhere, then re-weighting part of the free-energy curve cannot
redirect the optimizer onto the backbone -- only a direct bound on the group can.
"""
import json, glob, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams.update({"font.size":9,"axes.titlesize":9.5,"axes.labelsize":9,"legend.fontsize":8,
 "xtick.labelsize":8,"ytick.labelsize":7.2,"axes.spines.top":False,"axes.spines.right":False,
 "figure.dpi":200,"savefig.bbox":"tight","axes.grid":True,"grid.alpha":0.25,"grid.linewidth":0.5})

FORK = Path(__file__).resolve().parent.parent
EXT = Path("/ds/students/go34rit_ege_baris_acar/Thesis/EvalMARTINI3_ShortPeptides/simulations")


def collect():
    rows, seen = [], set()
    for pat in (str(FORK / "output/**/channel_vs_distance.json"),
                str(EXT / "**/channel_vs_distance.json")):
        for f in glob.glob(pat, recursive=True):
            d = json.loads(Path(f).read_text())
            lab = d.get("label", Path(f).parent.name)
            if lab in seen:
                continue
            seen.add(lab)
            base, well, sh = d["random_baseline_pct"], d["well_4.5_7.0_A_pct"], d["shoulder_7.5_10.5_A_pct"]
            rows.append(dict(label=lab,
                             bb_well=well["BB_BB"] / base["BB_BB"],
                             bb_sh=sh["BB_BB"] / base["BB_BB"],
                             rr_well=well["SC23_SC23"] / base["SC23_SC23"],
                             rr_sh=sh["SC23_SC23"] / base["SC23_SC23"],
                             external=str(EXT) in f))
    return sorted(rows, key=lambda r: -r["rr_well"])


def main():
    rows = collect()
    if not rows:
        print("  no channel_vs_distance.json found"); return 1
    lab = [r["label"] for r in rows]
    y = np.arange(len(rows))
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 0.30 * len(rows) + 2.0), sharey=True)

    for ax, (kw, ks, title, col) in zip(axes, [
            ("rr_well", "rr_sh", "outer ring / outer ring", "#E08A1E"),
            ("bb_well", "bb_sh", "backbone / backbone", "#1B3A5C")]):
        w = np.array([r[kw] for r in rows]); s = np.array([r[ks] for r in rows])
        ax.barh(y - 0.19, w, height=0.36, color=col, label="well, 4.5–7.0 Å")
        ax.barh(y + 0.19, s, height=0.36, color=col, alpha=0.45, label="shoulder, 7.5–10.5 Å")
        ax.axvline(1.0, color="0.25", ls="--", lw=1.3)
        ax.set_xlabel("channel share ÷ its own random baseline")
        ax.set_title(f"{title}\ndashed line = random; >1 over-represented", fontsize=9.5)
        ax.legend(frameon=False, loc="lower right", fontsize=7.6)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{l}{'  [ext]' if r['external'] else ''}" for l, r in zip(lab, rows)],
                            fontsize=7.0)
    axes[0].invert_yaxis()

    rrw = np.array([r["rr_well"] for r in rows]); bbw = np.array([r["bb_well"] for r in rows])
    bbs = np.array([r["bb_sh"] for r in rows])
    fig.suptitle("Which contact channel dominates, and whether distance changes it\n"
                 f"{len(rows)} simulations: outer-ring is over-represented at the well in "
                 f"{(rrw>1).sum()}/{len(rows)}; backbone is under-represented at the well in "
                 f"{(bbw<1).sum()}/{len(rows)} and at the shoulder in {(bbs<1).sum()}/{len(rows)}",
                 fontsize=10, y=1.005)
    out = FORK / "output/all_simulations_figures"; out.mkdir(parents=True, exist_ok=True)
    dest = out / "channel_vs_distance_all.png"
    fig.tight_layout(); fig.savefig(dest); plt.close(fig)

    import csv as _csv
    with open(out / "channel_vs_distance_all.csv", "w", newline="") as fh:
        w_ = _csv.writer(fh)
        w_.writerow(["label", "external", "BB_BB_well_over_random", "BB_BB_shoulder_over_random",
                     "SC23_SC23_well_over_random", "SC23_SC23_shoulder_over_random"])
        for r in rows:
            w_.writerow([r["label"], r["external"], f"{r['bb_well']:.4f}", f"{r['bb_sh']:.4f}",
                         f"{r['rr_well']:.4f}", f"{r['rr_sh']:.4f}"])

    print(f"  {len(rows)} simulations")
    print(f"    outer ring over-represented at the well : {(rrw>1).sum()}/{len(rows)}"
          f"   range {rrw.min():.2f}-{rrw.max():.2f}")
    print(f"    backbone under-represented at the well  : {(bbw<1).sum()}/{len(rows)}"
          f"   range {bbw.min():.2f}-{bbw.max():.2f}")
    print(f"    backbone under-represented at shoulder  : {(bbs<1).sum()}/{len(rows)}"
          f"   range {bbs.min():.2f}-{bbs.max():.2f}")
    print(f"  wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

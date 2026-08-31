#!/usr/bin/env python3
"""Per-run figure: the two contact-share definitions side by side, and where the
per-pair cut-offs come from.

Left panel  -- contact share under the global 6.5 A cut-off (the definition every band
               and correlation in this project is built on) against the per-pair g(r)
               cut-offs. Both are kept; this shows how far apart they are.
Right panel -- each pair's own radial distribution function with its first minimum
               marked, which is where its cut-off comes from.

The curves are peak-normalised ("each curve divided by its own maximum"), so the g values
are not comparable between pairs. Only the positions are.
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size":9,"axes.titlesize":9.5,"axes.labelsize":9,"legend.fontsize":7.5,
 "xtick.labelsize":8,"ytick.labelsize":8,"axes.spines.top":False,"axes.spines.right":False,
 "figure.dpi":200,"savefig.bbox":"tight","axes.grid":True,"grid.alpha":0.25,"grid.linewidth":0.5})

PAIRS = ["SC1_SC1","SC1_SC23","SC23_SC23","SC1_BB","SC23_BB","BB_BB"]
NICE = {"SC1_SC1":"inner/inner","SC1_SC23":"inner/outer","SC23_SC23":"outer/outer",
        "SC1_BB":"inner/backbone","SC23_BB":"outer/backbone","BB_BB":"backbone/backbone"}
COL = ["#1B6CA8","#2A9D5C","#E08A1E","#7B5AA6","#C1443C","#1B3A5C"]


def shares(path, key):
    out = {}
    for row in csv.DictReader(open(path)):
        if row["pair"] in PAIRS:
            out[row["pair"]] = float(row[key])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="the directory holding analysis/")
    ap.add_argument("--cutoffs", default=None)
    ap.add_argument("--label", default="")
    cli = ap.parse_args(argv)

    run = Path(cli.run_dir); cs = run / "analysis" / "contact_share"
    old_p, new_p = cs / "contact_share_last_frame.csv", cs / "contact_share_gr_cutoffs.csv"
    for p in (old_p, new_p):
        if not p.exists():
            print(f"  skip {run.name}: {p.name} missing"); return 0
    old, new = shares(old_p, "share_percent"), shares(new_p, "share_percent")
    spec = json.loads(Path(cli.cutoffs or
        Path(__file__).resolve().parent / "pair_cutoffs_m21E.json").read_text())
    cut = spec["cutoffs_A"]

    fig, ax = plt.subplots(1, 2, figsize=(11.0, 3.8))
    x = np.arange(len(PAIRS)); wdt = 0.38
    ax[0].bar(x - wdt/2, [old[p] for p in PAIRS], wdt, color="0.62", label="global 6.5 Å")
    ax[0].bar(x + wdt/2, [new[p] for p in PAIRS], wdt, color="#1B6CA8",
              label="per-pair, from g(r)")
    for i, p in enumerate(PAIRS):
        ax[0].text(i + wdt/2, new[p] + 0.6, f"{cut[p]:.2f} Å", ha="center",
                   fontsize=6.6, color="#1B6CA8")
    ax[0].set_xticks(x); ax[0].set_xticklabels([NICE[p] for p in PAIRS], rotation=20, ha="right")
    ax[0].set_ylabel("share of intermolecular contacts (%)")
    ax[0].set_title("The two definitions are not interchangeable", fontsize=9.5)
    ax[0].legend(frameon=False)

    rdf = run / "analysis" / "rdf" / "rdf_by_pair.csv"
    if rdf.exists():
        rows = list(csv.DictReader(open(rdf)))
        r = np.array([float(v["r_angstrom"]) for v in rows])
        for p, c in zip(PAIRS, COL):
            g = np.array([float(v[f"g_{p}_normalised"]) for v in rows])
            ax[1].plot(r, g, lw=1.3, color=c, label=NICE[p])
            ax[1].axvline(cut[p], color=c, ls=":", lw=1.0, alpha=0.75)
        ax[1].axvline(6.5, color="0.35", ls="--", lw=1.2)
        ax[1].text(6.6, 1.02, "global 6.5 Å", fontsize=7, color="0.35")
        ax[1].set_xlim(3, 13); ax[1].set_xlabel("r (Å)")
        ax[1].set_ylabel("g(r), each curve / its own maximum")
        ax[1].set_title("Dotted lines: each pair's first minimum = its cut-off", fontsize=9.5)
        ax[1].legend(frameon=False, ncol=2, loc="lower right")
    else:
        ax[1].text(0.5, 0.5, "no rdf_by_pair.csv for this run", ha="center", transform=ax[1].transAxes)

    fig.suptitle(cli.label or run.name, fontsize=10)
    dest = cs / "contact_share_cutoff_comparison.png"
    fig.savefig(dest); plt.close(fig)
    print(f"  {cli.label or run.name}: BB-BB {old['BB_BB']:.2f}% -> {new['BB_BB']:.2f}%   {dest.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

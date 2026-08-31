#!/usr/bin/env python3
"""Which contact channel dominates at which dimer separation.

WHY THIS EXISTS. The loss weights 21 points along the dimer potential of mean force
equally, but the errors concentrate at short range, so in practice the well region
(4.5-7.0 A) absorbs 68-94 % of the residual. If different bead pairs dominate at
different separations, then that concentration is not neutral: it decides WHICH
interaction group the optimizer pushes on. This measures it directly, from the umbrella
windows every training already stores.

Anderson et al. assign the shoulder of the all-atom curve to ONE terminus-terminus
contact and the well to TWO, so the prediction is that the backbone channel should carry
a larger share of the contacts at shoulder separations than at the well.

Usage: contacts_vs_separation.py <run_dir> [iteration] [--out-dir DIR]
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from contact_share_common import PAIR_TOKENS, PAIR_POOLS, PAIR_WORDS, CUTOFF_NM  # noqa: E402

plt.rcParams.update({"font.size":9,"axes.titlesize":9.5,"axes.labelsize":9,"legend.fontsize":8,
 "xtick.labelsize":8,"ytick.labelsize":8,"axes.spines.top":False,"axes.spines.right":False,
 "figure.dpi":200,"savefig.bbox":"tight","axes.grid":True,"grid.alpha":0.25,"grid.linewidth":0.5})

SEL = "name BB or name SC1 or name SC2 or name SC3"
CUT = 10.0 * CUTOFF_NM
COL = {"SC1_SC1":"#1B6CA8","SC1_SC23":"#2A9D5C","SC23_SC23":"#E08A1E",
       "SC1_BB":"#7B5AA6","SC23_BB":"#C1443C","BB_BB":"#1B3A5C"}


def window_shares(gro, xtc, last_n=200):
    u = mda.Universe(str(gro), str(xtc))
    pep = u.select_atoms(SEL)
    names = np.asarray(pep.names)
    pools = {"BB": np.where(names == "BB")[0], "SC1": np.where(names == "SC1")[0],
             "SC23": np.where((names == "SC2") | (names == "SC3"))[0]}
    mol = np.asarray(pep.resindices) // 2
    tot = {t: 0 for t in PAIR_TOKENS}
    n = len(u.trajectory)
    for i in range(max(0, n - last_n), n):
        ts = u.trajectory[i]
        pos = pep.positions.astype(float)
        for t in PAIR_TOKENS:
            ln, rn, self_pair = PAIR_POOLS[t]
            L, R = pools[ln], pools[rn]
            if len(L) == 0 or len(R) == 0:
                continue
            rel = capped_distance(pos[L], pos[R], max_cutoff=CUT,
                                  box=ts.dimensions, return_distances=False)
            if len(rel) == 0:
                continue
            li, ri = L[rel[:, 0]], R[rel[:, 1]]
            keep = mol[li] != mol[ri]
            if self_pair:
                keep &= li < ri
            tot[t] += int(keep.sum())
    return tot


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("iteration", nargs="?", default=None)
    ap.add_argument("--out-dir", default=None)
    cli = ap.parse_args(argv)

    run = Path(cli.run_dir)
    if cli.iteration is None:
        cands = sorted((int(p.name[4:]) for p in (run / "ref_traj").glob("iter*")), reverse=True)
        it = next((c for c in cands
                   if list((run / f"ref_traj/iter{c}/FFdimer/303K").glob("w*/md.xtc"))), None)
    else:
        it = int(cli.iteration)
    root = run / f"ref_traj/iter{it}/FFdimer/303K"
    if not root.is_dir():
        raise SystemExit(f"no dimer windows at {root}")

    rows = []
    for wdir in sorted(root.glob("w*/")):
        gro, xtc = wdir / "md_input.gro", wdir / "md.xtc"
        if not (gro.exists() and xtc.exists()):
            continue
        r_nm = float(wdir.name[1:].replace("p", "."))
        tot = window_shares(gro, xtc)
        s = sum(tot.values())
        if s == 0:
            continue
        rows.append({"r_A": r_nm * 10, **{t: 100.0 * tot[t] / s for t in PAIR_TOKENS},
                     "total_contacts": s})
        print(f"  r = {r_nm*10:5.1f} A   BB-BB {rows[-1]['BB_BB']:5.2f} %   "
              f"outer/outer {rows[-1]['SC23_SC23']:5.2f} %   ({s} contacts)", flush=True)
    if not rows:
        raise SystemExit("no usable windows")

    out = Path(cli.out_dir) if cli.out_dir else run / "analysis" / "contacts_vs_separation"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "contacts_vs_separation.csv").open("w") as fh:
        wtr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wtr.writeheader(); wtr.writerows(rows)

    r = np.array([x["r_A"] for x in rows])
    # What each share would be if contacts formed at random, from the bead counts alone:
    # the molecule is 2 BB + 2 SC1 + 4 SC23, so a random intermolecular pair is
    # (n_i * n_j) / 64, doubled for the unlike pairs. Without this line the plot cannot be
    # read -- a 35 % share means nothing until you know the baseline is 25 %.
    NB = {"BB": 2, "SC1": 2, "SC23": 4}
    rand = {}
    for t in PAIR_TOKENS:
        ln, rn, self_pair = PAIR_POOLS[t]
        rand[t] = 100.0 * (1 if self_pair else 2) * NB[ln] * NB[rn] / 64.0

    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for t in PAIR_TOKENS:
        ax.plot(r, [x[t] for x in rows], "o-", ms=3.5, lw=1.5, color=COL[t],
                label=f"{PAIR_WORDS.get(t, t)}  (random {rand[t]:.1f} %)")
        ax.axhline(rand[t], color=COL[t], ls=":", lw=0.9, alpha=0.55)
    ax.axvspan(4.5, 7.0, color="#C1443C", alpha=0.10, lw=0)
    ax.axvspan(7.5, 10.5, color="#2A9D5C", alpha=0.10, lw=0)
    ax.set_ylim(0, 62)
    ax.text(5.75, 1.5, "WELL\n68-94 % of the loss", fontsize=7.4,
            ha="center", va="bottom", color="#8a2f2a")
    ax.text(9.0, 1.5, "SHOULDER\n5-15 % of the loss", fontsize=7.4,
            ha="center", va="bottom", color="#1d6b40")
    ax.set_xlim(3, 14); ax.set_xlabel("dimer centre-of-mass separation (Å)")
    ax.set_ylabel("share of intermolecular contacts (%)")
    ax.set_title("Which channel the optimizer is pushing on, as a function of separation\n"
                 "dotted lines: the share expected from bead counts alone", fontsize=9.5)
    ax.legend(frameon=False, ncol=2, fontsize=7.0, loc="upper left",
              bbox_to_anchor=(0.0, 1.0))
    fig.savefig(out / "contacts_vs_separation.png"); plt.close(fig)
    print(f"\n  wrote {out/'contacts_vs_separation.csv'} and .png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

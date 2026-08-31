#!/usr/bin/env python3
"""Which contact channel dominates at which inter-molecular distance.

WHY THIS EXISTS. Anderson et al. assign the shoulder of the all-atom dimer curve to ONE
terminus-terminus contact and the well to TWO, so the backbone channel should grow in
importance as two molecules are pulled apart. Measuring it here answers whether
re-weighting part of the free-energy curve could redirect the optimizer onto the backbone.
It cannot: the ring channel dominates at every distance (important.md Q110.3).

WHAT IT MEASURES. For every INTER-MOLECULAR bead pair within `--rmax`, the pair is
classified into the project's six site pairs and binned by its actual distance. Each bin
reports the share of that bin's contacts carried by each pair type.

⭐ THE RANDOM BASELINE is computed here from the bead counts themselves, not typed in:
for pools of size n_a and n_b on an 8-bead molecule, the share expected if contacts were
assigned blindly is n_a*n_b / 64 (halved for a same-pool pair, which is deduplicated).
For this topology that is backbone/backbone 6.25 % and outer-ring/outer-ring 25.00 %.
A share ABOVE its baseline means that channel is over-represented at that distance.

⚑ THIS IS NOT THE DIMER POTENTIAL OF MEAN FORCE. It reads an assembled trajectory, so
every distance bin mixes contacts from many neighbouring molecules. `contacts_vs_separation.py`
is the two-body version, and only a training's umbrella windows can supply that. This one
runs on ANY simulation -- trainings, held-out 800-molecule tests, and the external runs --
which is what makes the comparison across all of them possible.

Usage: channel_vs_distance.py --topology md.gro --trajectory md.xtc --label NAME [--out-dir D]
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance, self_capped_distance
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from contact_share_common import PAIR_TOKENS, PAIR_POOLS, PAIR_WORDS  # noqa: E402

plt.rcParams.update({"font.size":9,"axes.titlesize":9.5,"axes.labelsize":9,"legend.fontsize":8,
 "xtick.labelsize":8,"ytick.labelsize":8,"axes.spines.top":False,"axes.spines.right":False,
 "figure.dpi":200,"savefig.bbox":"tight","axes.grid":True,"grid.alpha":0.25,"grid.linewidth":0.5})

SEL = "name BB or name SC1 or name SC2 or name SC3"
COL = {"SC1_SC1":"#1B6CA8","SC1_SC23":"#2A9D5C","SC23_SC23":"#E08A1E",
       "SC1_BB":"#7B5AA6","SC23_BB":"#C1443C","BB_BB":"#1B3A5C"}
BEADS_PER_MOL = 8


def random_baseline(pools):
    """Share of pairs of each type if contacts were assigned blindly by bead count.

    Derived from the pool sizes, so it follows the topology instead of being a constant
    (a hardcoded constant fails silently the first time the mapping changes).
    """
    per_mol = {k: len(v) for k, v in pools.items()}
    n_mol = sum(per_mol.values()) / BEADS_PER_MOL
    sizes = {k: v / n_mol for k, v in per_mol.items()}     # beads of this pool per molecule
    # ordered-pair counting, halved for a same-pool pair (which is deduplicated by the
    # distance search), then normalised over the six pairs so the baselines sum to 1.
    raw = {}
    for tok, (a, b, same) in PAIR_POOLS.items():
        raw[tok] = sizes[a] * sizes[b] / 2 if same else sizes[a] * sizes[b]
    s = sum(raw.values())
    return {k: v / s for k, v in raw.items()}


def measure(gro, xtc, rmax, nbins, last_n):
    u = mda.Universe(str(gro), str(xtc))
    pep = u.select_atoms(SEL)
    names = np.asarray(pep.names)
    resid = np.asarray(pep.resindices)
    # molecule id: this topology is a dipeptide, two residues per molecule
    molid = resid // 2
    pools = {"BB": np.where(names == "BB")[0], "SC1": np.where(names == "SC1")[0],
             "SC23": np.where((names == "SC2") | (names == "SC3"))[0]}
    kind = np.empty(len(names), dtype="<U4")
    for k, idx in pools.items():
        kind[idx] = k

    edges = np.linspace(0.0, rmax, nbins + 1)
    counts = {t: np.zeros(nbins) for t in PAIR_TOKENS}
    frames = list(u.trajectory)[-last_n:] if last_n else list(u.trajectory)
    for _ in frames:
        pos = pep.positions.astype(np.float32)
        pairs, dist = self_capped_distance(pos, max_cutoff=rmax, box=u.dimensions)
        if len(pairs) == 0:
            continue
        i, j = pairs[:, 0], pairs[:, 1]
        inter = molid[i] != molid[j]          # INTER-molecular only
        i, j, dist = i[inter], j[inter], dist[inter]
        ki, kj = kind[i], kind[j]
        b = np.clip(np.digitize(dist, edges) - 1, 0, nbins - 1)
        for tok, (a, bb, _same) in PAIR_POOLS.items():
            m = ((ki == a) & (kj == bb)) | ((ki == bb) & (kj == a))
            if m.any():
                counts[tok] += np.bincount(b[m], minlength=nbins)
    return edges, counts, random_baseline(pools), len(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topology", required=True)
    ap.add_argument("--trajectory", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--rmax", type=float, default=12.0, help="angstrom")
    ap.add_argument("--nbins", type=int, default=24)
    ap.add_argument("--last-n", type=int, default=10, help="frames from the end; 0 = all")
    a = ap.parse_args()

    out = Path(a.out_dir or (Path(a.trajectory).parent / "analysis" / "channel_vs_distance"))
    out.mkdir(parents=True, exist_ok=True)
    edges, counts, base, nfr = measure(a.topology, a.trajectory, a.rmax, a.nbins, a.last_n)
    mid = 0.5 * (edges[:-1] + edges[1:])
    tot = sum(counts.values())
    ok = tot > 0
    share = {t: np.where(ok, counts[t] / np.where(ok, tot, 1), np.nan) * 100 for t in PAIR_TOKENS}

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    for t in PAIR_TOKENS:
        axes[0].plot(mid[ok], share[t][ok], lw=1.6, color=COL[t], label=PAIR_WORDS[t])
        axes[0].axhline(base[t] * 100, color=COL[t], ls=":", lw=0.9, alpha=0.65)
    axes[0].set_xlabel("inter-molecular bead–bead distance (Å)")
    axes[0].set_ylabel("share of contacts in that bin (%)")
    axes[0].set_title("Channel share vs distance\ndotted = random baseline for that channel", fontsize=9.5)
    axes[0].legend(frameon=False, fontsize=7.2, ncol=1)

    for t in PAIR_TOKENS:
        axes[1].plot(mid[ok], share[t][ok] / (base[t] * 100), lw=1.6, color=COL[t])
    axes[1].axhline(1.0, color="0.35", ls="--", lw=1.2)
    axes[1].set_xlabel("inter-molecular bead–bead distance (Å)")
    axes[1].set_ylabel("share ÷ random baseline")
    axes[1].set_title("Enrichment over random\n>1 over-represented, <1 under-represented", fontsize=9.5)

    fig.suptitle(f"{a.label}   ({nfr} frames)", fontsize=10, y=1.06)
    fig.tight_layout()
    fig.savefig(out / "channel_vs_distance.png"); plt.close(fig)

    with open(out / "channel_vs_distance.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["r_A"] + [f"{t}_share_pct" for t in PAIR_TOKENS]
                   + [f"{t}_over_random" for t in PAIR_TOKENS])
        for k in range(len(mid)):
            if not ok[k]:
                continue
            w.writerow([f"{mid[k]:.3f}"] + [f"{share[t][k]:.4f}" for t in PAIR_TOKENS]
                       + [f"{share[t][k]/(base[t]*100):.4f}" for t in PAIR_TOKENS])

    # the two regions the report quotes, mapped onto this trajectory's own bins
    def region(lo, hi):
        m = (mid >= lo) & (mid <= hi) & ok
        tt = sum(counts[t][m].sum() for t in PAIR_TOKENS)
        return {t: (counts[t][m].sum() / tt * 100 if tt else float("nan")) for t in PAIR_TOKENS}
    well, sh = region(4.5, 7.0), region(7.5, 10.5)
    json.dump({"label": a.label, "n_frames": nfr, "rmax_A": a.rmax,
               "random_baseline_pct": {t: base[t] * 100 for t in PAIR_TOKENS},
               "well_4.5_7.0_A_pct": well, "shoulder_7.5_10.5_A_pct": sh,
               "caveat": "assembled trajectory: every bin mixes many neighbours; NOT the two-body dimer PMF"},
              open(out / "channel_vs_distance.json", "w"), indent=2)

    print(f"  {a.label}: {nfr} frames")
    print(f"    {'channel':<26} {'random':>8} {'well':>8} {'shoulder':>9}")
    for t in ("BB_BB", "SC23_SC23"):
        print(f"    {PAIR_WORDS[t]:<26} {base[t]*100:7.2f}% {well[t]:7.2f}% {sh[t]:8.2f}%")
    print(f"  wrote {out}/channel_vs_distance.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())

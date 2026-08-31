#!/usr/bin/env python3
"""Contact share recomputed with a PER-PAIR cut-off taken from each pair's own g(r).

WHY. The project's contact share uses one 6.5 A cut-off for all six bead pairs, whose
Lennard-Jones sigma runs from 0.387 to 0.47 nm, so that single distance sits at a
different multiple of sigma for each. Anderson et al. (J. Phys. Chem. B 2018, 122,
12331) instead take every functional-group pair's cut-off from that pair's own radial
distribution function. This is the coarse-grained equivalent.

⚠ THIS DOES NOT REPLACE THE EXISTING NUMBER, DELIBERATELY. It writes its own file,
`contact_share_gr_cutoffs.csv`, and never touches `contact_share_last_frame.csv`. The
6.9-7.3 % reference band, the -0.794 correlation with core water and every comparison
built on them are all defined at 6.5 A; silently redefining a contact would invalidate
all of it at once. Treat this as a second column, not a correction.

⚠ The cut-offs come from the REFERENCE (Martini 2.1-E) and are then applied unchanged
to every run -- see analyses/pair_cutoffs_m21E.json. Deriving them per run would give
each run its own definition of a contact and make the shares incomparable.

Usage:
  contact_share_gr_cutoffs.py --topology md.gro --trajectory md.xtc --out-dir DIR
                              [--label L] [--cutoffs JSON] [--last-n 10]
"""
import argparse, csv, json, sys
from pathlib import Path

import numpy as onp
import MDAnalysis as mda
from MDAnalysis.lib.distances import capped_distance

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from contact_share_common import PAIR_TOKENS, PAIR_POOLS, PAIR_WORDS  # noqa: E402

PEPTIDE_SELECTION = "name BB or name SC1 or name SC2 or name SC3"
DEFAULT_CUTOFFS = _HERE / "pair_cutoffs_m21E.json"


def classify(peptide_atoms):
    """Pools by atom NAME only, and molecule identity as resindices // 2.

    Never classify by atoms.types: a bare .gro topology makes MDAnalysis invent types
    from the first letters of atom names, which would silently merge pools. This
    mirrors contact_share_analysis.py's own rule and asserts it rather than trusting it.
    """
    names = onp.asarray(peptide_atoms.names)
    resindices = onp.asarray(peptide_atoms.resindices)
    pools = {"BB": onp.where(names == "BB")[0],
             "SC1": onp.where(names == "SC1")[0],
             "SC23": onp.where((names == "SC2") | (names == "SC3"))[0]}
    total = sum(len(v) for v in pools.values())
    if total != len(names):
        raise ValueError(f"{len(names) - total} peptide beads matched no pool -- "
                         f"unexpected names {sorted(set(names))}")
    molecule_id = resindices // 2
    if len(onp.unique(molecule_id)) * 8 != len(names):
        raise ValueError("molecule_id = resindices//2 does not give 8 beads per molecule; "
                         "this topology is not the two-residue FF this rule was verified for")
    return pools, molecule_id


def count_frame(positions, box, pools, molecule_id, cutoffs_A):
    """Same counting as contact_share_analysis.count_frame_pairs, one cut-off per pair."""
    counts = {}
    for token in PAIR_TOKENS:
        left_name, right_name, self_pair = PAIR_POOLS[token]
        left, right = pools[left_name], pools[right_name]
        if len(left) == 0 or len(right) == 0:
            counts[token] = 0
            continue
        rel = capped_distance(positions[left], positions[right],
                              max_cutoff=float(cutoffs_A[token]), box=box,
                              return_distances=False)
        if len(rel) == 0:
            counts[token] = 0
            continue
        li, ri = left[rel[:, 0]], right[rel[:, 1]]
        keep = molecule_id[li] != molecule_id[ri]
        if self_pair:
            keep &= li < ri
        counts[token] = int(keep.sum())
    return counts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topology", required=True)
    ap.add_argument("--trajectory", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--cutoffs", default=str(DEFAULT_CUTOFFS))
    ap.add_argument("--last-n", type=int, default=10,
                    help="average over the last N frames (default 10, matching the "
                         "held-out-test convention used elsewhere in this fork)")
    cli = ap.parse_args(argv)

    spec = json.loads(Path(cli.cutoffs).read_text())
    cutoffs = spec["cutoffs_A"]
    missing = [t for t in PAIR_TOKENS if t not in cutoffs]
    if missing:
        raise SystemExit(f"cut-off file is missing pairs: {missing}")

    u = mda.Universe(cli.topology, cli.trajectory)
    pep = u.select_atoms(PEPTIDE_SELECTION)
    pools, molecule_id = classify(pep)

    n = len(u.trajectory)
    frames = range(max(0, n - cli.last_n), n)
    totals = {t: 0 for t in PAIR_TOKENS}
    for i in frames:
        ts = u.trajectory[i]
        c = count_frame(pep.positions.astype(float), ts.dimensions, pools, molecule_id, cutoffs)
        for t in PAIR_TOKENS:
            totals[t] += c[t]
    grand = sum(totals.values())
    if grand == 0:
        raise SystemExit("no intermolecular contacts found at these cut-offs")

    out = Path(cli.out_dir); out.mkdir(parents=True, exist_ok=True)
    dest = out / "contact_share_gr_cutoffs.csv"
    with dest.open("w") as fh:
        w = csv.writer(fh)
        w.writerow(["pair", "words", "cutoff_A", "count", "share_percent"])
        for t in PAIR_TOKENS:
            w.writerow([t, PAIR_WORDS.get(t, ""), cutoffs[t], totals[t],
                        f"{100.0 * totals[t] / grand:.4f}"])
        w.writerow(["TOTAL", "", "", grand, "100.0000"])
    (out / "contact_share_gr_cutoffs_provenance.json").write_text(json.dumps({
        "label": cli.label, "topology": cli.topology, "trajectory": cli.trajectory,
        "last_n_frames": cli.last_n, "cutoff_source": str(cli.cutoffs),
        "cutoffs_A": cutoffs,
        "note": "per-pair cut-offs from the Martini 2.1-E reference g(r); the 6.5 A "
                "global-cut-off numbers in contact_share_last_frame.csv are unchanged",
    }, indent=2) + "\n")
    lbl = cli.label or Path(cli.out_dir).name
    print(f"  {lbl}: " + "  ".join(f"{t} {100.0*totals[t]/grand:5.2f}%" for t in PAIR_TOKENS))
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Derive a per-pair contact cut-off from the first minimum of each pair's g(r).

WHY. `contact_share_common.CUTOFF_NM = 0.65` applies one distance to every bead pair,
but those pairs have Lennard-Jones sigma from 0.387 nm (TC5-TC5) to 0.47 nm (Q5-Q5),
so 6.5 A sits at a different multiple of sigma for each. Anderson et al. (J. Phys.
Chem. B 2018, 122, 12331) take each functional-group pair's cut-off from that pair's
own radial distribution function instead. This does the same for the six coarse-grained
bead pairs.

⚠ THE CUT-OFFS ARE DERIVED ONCE, FROM THE REFERENCE, AND THEN APPLIED TO EVERY RUN.
Deriving them per run would give each run its own definition of a contact and make the
shares incomparable between runs -- which is the one thing the contact-share number is
for. The reference is Martini 2.1-E, the same curve the free-energy target is built on.

⚠ THESE ARE PEAK-NORMALISED CURVES ("each curve divided by its own maximum", see any
rdf_provenance.json), not standard g(r) with bulk = 1. A constant scale does not move a
turning point, so first-peak and first-minimum POSITIONS are unaffected; the g VALUES
printed here are not comparable between pairs.

Usage:  pair_cutoffs_from_rdf.py <rdf_by_pair.csv> [-o out.json]
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

PAIRS = ["SC1_SC1", "SC1_SC23", "SC23_SC23", "SC1_BB", "SC23_BB", "BB_BB"]
GLOBAL_CUTOFF_A = 6.5          # the fallback, and what the project used until now


def smooth(y, w=5):
    """Light box smoothing, so a single noisy bin cannot invent a turning point."""
    if w < 3:
        return y
    k = np.ones(w) / w
    return np.convolve(np.pad(y, w // 2, mode="edge"), k, mode="valid")[:len(y)]


def first_minimum(r, g, rise_frac=0.15):
    """First local minimum AFTER the first local maximum.

    Deliberately the FIRST maximum, not the global one: SC23_BB's tallest peak is a
    second-shell feature at 8.95 A, and taking the global maximum there skips straight
    past the real first shell at ~5 A and returns a meaningless cut-off. Caught by
    reading the curves before trusting the finder.
    """
    gs = smooth(np.asarray(g, float))
    # start once the curve has genuinely left the excluded-volume region
    thr = rise_frac * gs.max()
    start = int(np.argmax(gs > thr))
    i = start
    while i + 1 < len(gs) and gs[i + 1] >= gs[i]:
        i += 1                                   # climb to the first maximum
    peak = i
    while i + 1 < len(gs) and gs[i + 1] <= gs[i]:
        i += 1                                   # descend to the first minimum
    if i >= len(gs) - 2 or i == peak:
        return None, peak                        # never turned over
    return i, peak


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv_path")
    ap.add_argument("-o", "--out", default=None)
    cli = ap.parse_args(argv)

    rows = list(csv.DictReader(open(cli.csv_path)))
    r = np.array([float(x["r_angstrom"]) for x in rows])

    out = {"source_csv": str(cli.csv_path),
           "global_cutoff_A": GLOBAL_CUTOFF_A,
           "note": "first minimum of each pair's own g(r); peak-normalised curves, "
                   "so positions are meaningful and g values are not comparable between pairs",
           "cutoffs_A": {}, "detail": {}}
    print(f"  {'pair':11s}{'1st peak':>10s}{'1st min':>10s}{'cut-off':>10s}   vs global 6.5 A")
    print("  " + "-" * 62)
    for p in PAIRS:
        g = np.array([float(x[f"g_{p}_normalised"]) for x in rows])
        imin, ipeak = first_minimum(r, g)
        if imin is None:
            cut, how = GLOBAL_CUTOFF_A, "FELL BACK to the global cut-off (no clear minimum)"
        else:
            cut, how = float(r[imin]), "first minimum"
        out["cutoffs_A"][p] = round(cut, 2)
        out["detail"][p] = {"first_peak_A": round(float(r[ipeak]), 2),
                            "first_min_A": None if imin is None else round(float(r[imin]), 2),
                            "how": how}
        flag = "" if imin is not None else "   <- fallback"
        print(f"  {p:11s}{r[ipeak]:10.2f}{(np.nan if imin is None else r[imin]):10.2f}"
              f"{cut:10.2f}   {cut - GLOBAL_CUTOFF_A:+.2f} A{flag}")

    dest = Path(cli.out) if cli.out else Path(cli.csv_path).parent / "pair_cutoffs.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n  wrote {dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

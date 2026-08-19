#!/usr/bin/env python3
"""Put the paper's own chosen set, SC4/SC4-Q4, on the same axis as every other
protocol-P* dimer measurement, using the identical estimator.

Writes pstar/pstar_results.json["sc4sc4q4"] and prints the comparison table.
Reads only; runs no simulation.
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_pstar import analyse, PSTAR

D = json.load(open(PSTAR / "pstar_results.json"))
new = analyse(PSTAR / "sc4sc4q4")
if new is None or new["n_windows"] < 31:
    got = 0 if new is None else new["n_windows"]
    print(f"sc4sc4q4 not finished yet ({got}/31 windows)")
    sys.exit(1)
D["sc4sc4q4"] = new
(PSTAR / "pstar_results.json").write_text(json.dumps(D, indent=2))

ORDER = [
    ("m21E",     "Martini 2.1-E  (the target force field)",              "tube, fraction 0.58"),
    ("sc4sc4q4", "M3 SC4/SC4-Q4  real beads  -- the PAPER'S BEST SET",   "tube, fraction 0.58 (best of 11)"),
    ("beadswap", "M3 SC3/TC3-Q3  real beads",                            "tube-forming S/T set, fraction < 0.4"),
    ("routeA",   "M3 SC3/TC3-Q3  eps-emulated (what the optimiser reaches)", "same set, stock beads"),
    ("stock",    "stock Martini 3 SC4/TC5-Q5",                           "no aggregation, AP ~ 1.0"),
]
print(f"\n{'parameter set':<58s} {'depth':>14s} {'r* (nm)':>8s} {'bound':>6s}   phenotype")
print("-" * 130)
for k, lbl, pheno in ORDER:
    if k not in D:
        continue
    r = D[k]
    print(f"{lbl:<58s} {r['depth']:7.2f} +- {r['depth_err']:4.2f} {r['pos']:8.3f} "
          f"{'yes' if r['bound'] else 'NO':>6s}   {pheno}")

if "sc4sc4q4" in D and "beadswap" in D:
    best, marg = D["sc4sc4q4"]["depth"], D["beadswap"]["depth"]
    print(f"\nbest set minus marginal set: {best - marg:+.2f} kJ/mol "
          f"({best/marg:.2f}x)  -- combined error {(D['sc4sc4q4']['depth_err']**2 + D['beadswap']['depth_err']**2)**0.5:.2f}")
    print(f"floor of the success band moves {marg:.2f} -> {best:.2f} kJ/mol"
          if best > marg else
          f"the paper's BEST set is SHALLOWER than the marginal one: {best:.2f} < {marg:.2f}")
    lo, hi = min(best, marg), D["m21E"]["depth"]
    print(f"band implied by the two measured tube-formers + the target: "
          f"[{lo:.2f}, {hi:.2f}] kJ/mol")

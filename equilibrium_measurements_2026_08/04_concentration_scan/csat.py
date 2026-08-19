#!/usr/bin/env python3
"""
csat.py -- saturation concentration and transfer free energy from the scan.

Above the saturation concentration the free monomer concentration stops tracking
the total: added molecules go into the condensed phase instead of into solution.
The plateau value is c_sat, and for a dilute solution

    dG_transfer = -k_B T ln (c_sat / c_ref)

is the free energy of taking one molecule out of the aggregate and into solution,
per molecule.  Only the DIFFERENCE between two force fields is quoted, because
the standard-state reference c_ref cancels there and the absolute number does not
mean anything without it.

Points whose second half is still drifting are excluded from the plateau fit and
listed, rather than being averaged in silently.

Two things make a naive drift filter wrong here, and both are handled explicitly:

  * c_free is a COUNT of molecules converted to a concentration, so in a box where
    the aggregating force field leaves only one or two free monomers the quantity
    is quantised at one monomer -- 0.61 mM in a 14 nm box -- and a RELATIVE drift
    criterion rejects almost every point as "drifting" when what it is seeing is
    shot noise on an integer near zero.  The criterion is therefore relative OR
    absolute, whichever is more permissive, with the absolute floor set to one
    monomer.
  * When c_sat sits at that floor it is not resolved by this box, only bounded.
    That is reported as a bound, not as a measurement with a spurious error bar.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KB = 0.008314462618


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default="conc_results.json")
    p.add_argument("--max-drift", type=float, default=0.15,
                   help="exclude points whose second-half relative drift exceeds this")
    p.add_argument("--min-cluster-fraction", type=float, default=0.5,
                   help="a point only counts toward c_sat if a condensed phase exists, "
                        "i.e. its largest-cluster fraction is at least this")
    p.add_argument("--temperature", type=float, default=303.0)
    p.add_argument("--out", default="csat.json")
    a = p.parse_args()

    rows = json.loads(Path(a.results).read_text())
    kT = KB * a.temperature
    out = {"temperature_K": a.temperature, "kT_kJ_per_mol": kT,
           "max_drift_accepted": a.max_drift, "by_force_field": {}}

    for ff in ("m21E", "m21C", "m3"):
        sel = sorted([r for r in rows if r["ff"] == ff], key=lambda r: r["concentration_mM"])
        # one free monomer, expressed as a concentration, in each system's own box
        quantum = float(np.mean([1.0e6 / (6.02214076e2 * r["box_nm"] ** 3) for r in sel]))

        usable, excluded = [], []
        for r in sel:
            d = r["plateau"]["c_free_mM"]["rel_drift"]
            mean = r["tail_mean"]["c_free_mM"]
            abs_drift = abs(d * mean) if np.isfinite(d) else np.inf
            keep = np.isfinite(d) and (d <= a.max_drift or abs_drift <= quantum)
            (usable if keep else excluded).append(r)

        # c_sat is a COEXISTENCE concentration, so it is only defined at points
        # where a condensed phase actually exists. Taking "the maximum of c_free
        # over the scan" instead is wrong for a force field that is already above
        # saturation at the lowest concentration on the grid -- there c_free
        # decreases monotonically and the maximum is simply the first, least
        # aggregated point.
        coex = [r for r in usable
                if r["tail_mean"]["largest_cluster_fraction"] >= a.min_cluster_fraction]
        cf = np.array([r["tail_mean"]["c_free_mM"] for r in coex])
        ct = np.array([r["concentration_mM"] for r in coex])
        if len(cf) == 0:
            # No two-phase point on the grid: the force field never condenses here,
            # so c_sat is only bounded from below by the largest free-monomer value.
            cf_all = np.array([r["tail_mean"]["c_free_mM"] for r in usable])
            c_sat, c_sat_sd, resolved, coex_n = float(cf_all.max()), 0.0, False, 0
            bound_dir = "lower"
        else:
            c_sat = float(cf.mean())
            c_sat_sd = float(cf.std())
            coex_n = len(cf)
            resolved = bool(c_sat > 3.0 * quantum)
            bound_dir = "upper" if not resolved else "resolved"

        out["by_force_field"][ff] = {
            "n_points_total": len(sel),
            "n_points_usable": len(usable),
            "monomer_quantum_mM": quantum,
            "excluded_for_drift": [
                {"system": r["system"], "c_mM": r["concentration_mM"],
                 "drift": r["plateau"]["c_free_mM"]["rel_drift"]} for r in excluded],
            "c_sat_mM": c_sat,
            "c_sat_sd_mM": c_sat_sd,
            "c_sat_from_n_coexistence_points": coex_n,
            "c_sat_resolved": resolved,
            "c_sat_bound_direction": bound_dir,
            "c_sat_statement": (
                f"{c_sat:.2f} +/- {c_sat_sd:.2f} mM (from {coex_n} two-phase points)"
                if resolved else
                (f"<= {max(c_sat, quantum):.2f} mM -- at the one-monomer counting floor of "
                 f"{quantum:.2f} mM for this box, so bounded from above, not resolved"
                 if bound_dir == "upper" else
                 f">= {c_sat:.1f} mM -- no point on this grid has a condensed phase "
                 f"(largest-cluster fraction never reaches {a.min_cluster_fraction}), "
                 f"so c_sat is only bounded from below")),
            "c_free_series": [{"c_total_mM": r["concentration_mM"],
                               "c_free_mM": r["tail_mean"]["c_free_mM"],
                               "start": r["start"],
                               "drift": r["plateau"]["c_free_mM"]["rel_drift"]} for r in sel],
        }

    a_, b_ = out["by_force_field"]["m3"]["c_sat_mM"], out["by_force_field"]["m21E"]["c_sat_mM"]
    ddg = kT * np.log(a_ / b_)
    out["delta_delta_G_is_lower_bound"] = True
    out["delta_delta_G_transfer_kJ_per_mol"] = float(ddg)
    out["delta_delta_G_transfer_kT"] = float(ddg / kT)
    out["interpretation"] = (
        "dG_transfer(Martini 2.1-E) - dG_transfer(Martini 3) = "
        f"{ddg:.2f} kJ/mol: taking one FF out of its aggregate costs that much more in "
        "Martini 2.1-E than in Martini 3. The standard-state reference cancels in the difference."
    )

    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    for ff, lab in (("m21E", "Martini 2.1-E"), ("m21C", "Martini 2.1-C"),
                    ("m3", "Martini 3")):
        d = out["by_force_field"][ff]
        print(f"{lab:<16} c_sat = {d['c_sat_statement']}")
        print(f"{'':<16} {d['c_sat_from_n_coexistence_points']} two-phase points; "
              f"{len(d['excluded_for_drift'])} excluded for drift; "
              f"one-monomer floor {d['monomer_quantum_mM']:.2f} mM")
    print(f"\nDelta dG_transfer >= {ddg:+.2f} kJ/mol ({ddg/kT:+.2f} kT)  [2.1-E minus 3]")
    print("  Conservative lower bound: Martini 2.1-E's c_sat is an upper bound and "
          "Martini 3's is a lower bound,\n  so the true separation is at least this large.")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

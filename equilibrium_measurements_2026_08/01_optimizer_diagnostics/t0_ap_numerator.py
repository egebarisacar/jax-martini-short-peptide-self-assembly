#!/usr/bin/env python3
"""
T0.3 -- the aggregation-propensity numerator.

AP is defined in the literature as SASA(initial, dispersed) / SASA(final).  The
optimizer instead uses, as the numerator, sasa_values[0] -- which after the
tail-slice in process_ff_sim is the frame at step `sample_every` of THAT
iteration's own production run.  Because every resample warm-starts from the
previous iteration's last frame, that numerator falls as the system condenses,
tracking the denominator, and the ratio is driven mechanically toward 1.

This script reads the per-resample summary.txt files of a completed run,
recomputes AP against a FIXED numerator measured once on the dispersed initial
structure the target actually points at, and writes both series out.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--system", default="FF50")
    p.add_argument("--temp", default="303K")
    p.add_argument("--fixed-sasa0", type=float, required=True,
                   help="nm^2, from gmx sasa on the target's initial_structure")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    rows = []
    for d in sorted(Path(a.run_dir, "ref_traj").glob("iter*"),
                    key=lambda q: int(re.sub(r"\D", "", q.name))):
        f = d / a.system / a.temp / "summary.txt"
        if not f.exists():
            continue
        text = f.read_text()
        def grab(pat):
            m = re.search(pat, text)
            return float(m.group(1)) if m else None
        init = grab(r"Initial SASA:\s*([0-9.]+)")
        tail = grab(r"Raw tail-mean SASA:\s*([0-9.]+)")
        ap = grab(r"Raw AP \(tail mean\):\s*([0-9.]+)")
        if None in (init, tail, ap):
            continue
        rows.append({
            "iteration": int(re.sub(r"\D", "", d.name)),
            "numerator_used": init,
            "tail_mean_sasa": tail,
            "ap_as_reported": ap,
            "ap_fixed_numerator": a.fixed_sasa0 / tail,
        })

    rows.sort(key=lambda r: r["iteration"])
    out = {
        "run_dir": str(a.run_dir),
        "fixed_sasa0_nm2": a.fixed_sasa0,
        "n_resample_iterations": len(rows),
        "series": rows,
    }
    if rows:
        first, last = rows[0], rows[-1]
        out["summary"] = {
            "numerator_first": first["numerator_used"],
            "numerator_last": last["numerator_used"],
            "numerator_fold_decrease": first["numerator_used"] / last["numerator_used"],
            "tail_sasa_first": first["tail_mean_sasa"],
            "tail_sasa_last": last["tail_mean_sasa"],
            "tail_sasa_fold_decrease": first["tail_mean_sasa"] / last["tail_mean_sasa"],
            "ap_reported_first": first["ap_as_reported"],
            "ap_reported_last": last["ap_as_reported"],
            "ap_fixed_first": first["ap_fixed_numerator"],
            "ap_fixed_last": last["ap_fixed_numerator"],
        }
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out.get("summary", {}), indent=2))
    print(f"[t0.3] {len(rows)} resample iterations -> {a.out}")


if __name__ == "__main__":
    main()

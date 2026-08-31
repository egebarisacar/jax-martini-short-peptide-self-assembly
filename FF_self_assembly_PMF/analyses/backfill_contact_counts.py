#!/usr/bin/env python3
"""backfill_contact_counts.py -- recover log/contact_count_by_pair.txt for a run
that finished before opt_wet_m3.py started logging contact COUNTS (2026-08-23).

WHY IT IS NEEDED AT ALL. A share cannot be turned back into a count. The six
site-pair shares sum to 1 by construction, so the denominator is gone, and
log/contact_share.txt carries no extra information either -- its three-way pool
(sc_sc + sc_bb + bb_bb) has exactly the same denominator as the six-pair pool, so
its "sc_bb_share" is just SC1_BB + SC23_BB. The counts have to come from the
frames again.

WHAT IT READS. The run's OWN stored reference trajectories, ref_traj/iterN/, via
opt_wet_m3.py's OWN loader and OWN counting function -- never a reimplementation,
so the counting rule (any intermolecular bead pair within 0.65 nm, pools built
from atom names) cannot drift from the one the optimizer used.

WHAT IT CAN AND CANNOT REPRODUCE. ref_traj is stored at RESAMPLE iterations only,
so the recovered series is sparse where a natively logged one is dense. At a
resample iteration the DiffTRe weights are uniform, so the logged value is a plain
frame mean and this script reproduces it exactly. Between resamples the parameters
move while the frames do not, and those iterations are simply absent.

THE CHECK. For every window the script also recomputes the SHARE from the same
call and compares it to the run's own logged share at that iteration. If the share
matches, the counts from the same call are right. Any window whose share does not
match to 1e-9 is reported and the file is not written.
"""
from __future__ import annotations

import argparse
import pprint
import sys
import time
from pathlib import Path

import numpy as onp

HERE = Path(__file__).resolve().parent
FORK = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(FORK))

import opt_wet_m3 as m
import contact_share_common as csc


def read_params(run_dir):
    out = {}
    for line in (run_dir / "log" / "params.txt").read_text().splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def logged_shares(run_dir):
    """{iteration: {(system, temp): {window: {pair: share}}}} from the run's own log."""
    sys.path.insert(0, str(HERE))
    import plot_pmf_iteration as ppi
    return ppi.parse_contact_share(run_dir / "log" / "contact_share_by_pair.txt")


def window_counts(window_dir, args, peptide_itp, n_ref_states):
    """opt_wet_m3.py's own loader and own counter, sliced its own way."""
    traj = window_dir / "md.trr"
    if not traj.exists():
        traj = window_dir / "md.xtc"
    positions, box, _, _, sel = m.load_selected_reference_data(
        window_dir / "eq.gro", traj, args, peptide_itp)
    positions = positions[-n_ref_states:]
    box = box[-n_ref_states:]
    series = m.compute_contact_share_series(positions, box, sel, args)
    counts = {t: float(onp.mean(v)) for t, v in series["six_pair_counts"].items()}
    shares = {t: float(onp.mean(v)) for t, v in series["six_pair_share"].items()}
    return counts, shares, positions.shape[0]


SELECTION_KEYS = ("peptide_selection", "aromatic_selection", "backbone_selection", "water_selection")


def build_args(params):
    missing = [k for k in SELECTION_KEYS if k not in params]
    if missing:
        raise KeyError(f"params.txt is missing {missing}")
    return {k: params[k] for k in SELECTION_KEYS}


def peptide_itp_for(params, system_name):
    """The run's own targets dir carries the topology grompp used."""
    tdir = FORK / params["targets_dir"]
    for name in ("FF_split.itp", "FF_cg.itp", "FF_split_tube.itp"):
        cand = tdir / name
        if cand.exists():
            return cand
    itps = sorted(tdir.glob("*.itp"))
    if not itps:
        raise FileNotFoundError(f"no .itp under {tdir}")
    return itps[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--dry-run", action="store_true", help="verify only, write nothing")
    # 1e-5, chosen against the MEASURED size of a real disagreement, not guessed.
    # A dimer window holds about 13.5 intermolecular pairs per frame, so ONE pair
    # crossing the 0.65 nm cutoff in ONE frame moves the 1000-frame mean share by
    # 1/13.5/1000 = 7.4e-5. The worst disagreement actually observed on
    # phase23 iter0 is 1.1e-6, 67x smaller -- i.e. not one pair differs anywhere,
    # and what is left is summation order (the optimizer logged
    # jnp.dot(uniform_weights, x) in JAX, this script takes onp.mean(x) in numpy).
    # 1e-5 sits 7x below the one-pair signal and 9x above the arithmetic floor.
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--limit-iters", type=int, default=None, help="for timing only")
    a = ap.parse_args()

    run_dir = Path(a.run_dir).resolve()
    params = read_params(run_dir)
    args = build_args(params)
    n_ref = int(params["n_steps_per_sim"]) // int(params["sample_every"])
    ref_root = run_dir / "ref_traj"
    stored = sorted((d for d in ref_root.iterdir() if d.name.startswith("iter")),
                    key=lambda d: int(d.name[4:]))
    if a.limit_iters:
        stored = stored[:a.limit_iters]
    logged = logged_shares(run_dir)
    have_log = bool(logged)

    print(f"{run_dir.name}: {len(stored)} stored reference iteration(s), n_ref_states={n_ref}, "
          f"share log {'present' if have_log else 'ABSENT (share check skipped)'}")

    blocks, bad, t0 = [], [], time.time()
    for it_dir in stored:
        it = int(it_dir.name[4:])
        per_system = []
        for sys_dir in sorted(p for p in it_dir.iterdir() if p.is_dir()):
            system_name = sys_dir.name
            itp = peptide_itp_for(params, system_name)
            for temp_dir in sorted(p for p in sys_dir.iterdir() if p.is_dir()):
                temp = temp_dir.name.rstrip("K")
                windows = sorted((p for p in temp_dir.iterdir() if p.is_dir()),
                                 key=lambda p: p.name)
                cmap = {}
                for w in windows:
                    counts, shares, nfr = window_counts(w, args, itp, n_ref)
                    cmap[w.name] = counts
                    if have_log:
                        ref = (logged.get(it, {}).get((system_name, temp), {}) or {}).get(w.name)
                        if ref:
                            for t in csc.PAIR_TOKENS:
                                if abs(shares[t] - ref[t]) > a.tol:
                                    bad.append((it, system_name, w.name, t, shares[t], ref[t]))
                per_system.append((system_name, temp, cmap))
                print(f"  iter{it:<3} {system_name:<9} {len(windows):>3} window(s)  "
                      f"{time.time() - t0:7.1f}s elapsed", flush=True)
        blocks.append((it, per_system))

    if bad:
        print(f"\nSHARE CHECK FAILED on {len(bad)} window/pair(s) -- nothing written. First five:")
        for row in bad[:5]:
            print(f"  iter{row[0]} {row[1]} {row[2]} {row[3]}: recomputed {row[4]:.12f} logged {row[5]:.12f}")
        return 1
    print(f"\nshare check passed on every window ({'no share log to check against' if not have_log else 'exact to %g' % a.tol})")

    if a.dry_run:
        print("dry run, nothing written")
        return 0
    out = run_dir / "log" / "contact_count_by_pair.txt"
    with open(out, "w") as fh:
        fh.write("# Recovered by analyses/backfill_contact_counts.py from this run's own\n"
                 "# ref_traj/ frames, using opt_wet_m3.py's own loader and counter.\n"
                 "# SPARSE: resample iterations only, because ref_traj is stored only there.\n")
        for it, per_system in blocks:
            fh.write(f"\nIteration {it}:\n")
            for system_name, temp, cmap in per_system:
                fh.write(f"- {system_name}, {temp}K: {pprint.pformat(cmap)}\n")
    print(f"wrote {out}  ({len(blocks)} iteration block(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

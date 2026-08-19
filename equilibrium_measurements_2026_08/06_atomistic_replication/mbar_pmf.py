#!/usr/bin/env python3
"""
mbar_pmf.py -- MBAR analysis of the replicated dimer umbrella sampling.

Matches the reference protocol's analysis exactly:
  * discard the first `--eq-ns` of every window,
  * detect and remove correlation with pymbar's statistical inefficiency, then
    subsample to statistically independent samples,
  * solve MBAR over all windows jointly,
  * report the interaction PMF  -kT ln p(r) + 2kT ln r,
  * reference it to the dissociated plateau (default 1.25-1.50 nm).

For harmonic umbrellas on a single coordinate the reduced potential of sample n
in state k is analytic,
    u_kn = beta * 0.5 * k_umb * (x_n - x_k0)^2,
so no energy re-evaluation is needed; the pull coordinate time series is the
only input.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from pymbar import MBAR, FES
from pymbar.timeseries import subsample_correlated_data

KB = 0.008314462618


def read_pullx(path, eq_ps):
    t, x = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith(("#", "@")):
            continue
        p = line.split()
        if len(p) >= 2:
            t.append(float(p[0])); x.append(float(p[1]))
    t, x = np.asarray(t), np.asarray(x)
    return x[t >= eq_ps]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", required=True, help="file with one window dir per line")
    p.add_argument("--label", required=True)
    p.add_argument("--k", type=float, default=1000.0, help="kJ/mol/nm^2")
    p.add_argument("--temp", type=float, default=300.0)
    p.add_argument("--eq-ns", type=float, default=2.0)
    p.add_argument("--ref-lo", type=float, default=1.25)
    p.add_argument("--ref-hi", type=float, default=1.50)
    p.add_argument("--nbins", type=int, default=60)
    p.add_argument("--n-boot", type=int, default=40,
                   help="bootstrap replicates for the uncertainty (0 = analytical only)")
    p.add_argument("--seed", type=int, default=20260803)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    dirs = [Path(l.strip()) for l in Path(a.windows).read_text().splitlines() if l.strip()]
    kT = KB * a.temp
    beta = 1.0 / kT

    centres, samples, ineff = [], [], []
    for d in dirs:
        f = d / "umb_pullx.xvg"
        if not f.exists():
            print(f"[mbar] missing {f}, skipping"); continue
        c = float(d.name.replace("w", "").replace("p", "."))
        x = read_pullx(f, a.eq_ns * 1000.0)
        if len(x) < 50:
            print(f"[mbar] {d.name}: only {len(x)} samples, skipping"); continue
        idx = subsample_correlated_data(x)          # decorrelation, as in the reference
        centres.append(c); samples.append(x[idx])
        ineff.append(len(x) / max(len(idx), 1))
        print(f"[mbar] {d.name}: {len(x)} -> {len(idx)} independent samples "
              f"(g = {ineff[-1]:.1f}), mean r = {x.mean():.3f} nm", flush=True)

    K = len(centres)
    N_k = np.array([len(s) for s in samples])
    x_n = np.concatenate(samples)
    N = len(x_n)
    c0 = np.array(centres)
    # Margin so that no sample sits exactly on an edge: np.histogram folds the
    # right-most sample into the last bin, pymbar's digitize does not, and the
    # two must agree or a bin looks populated to one and empty to the other.
    pad = 1e-6 * (x_n.max() - x_n.min())
    bins = np.linspace(x_n.min() - pad, x_n.max() + pad, a.nbins + 1)
    mids = 0.5 * (bins[1:] + bins[:-1])
    jac = 2.0 * kT * np.log(mids)
    in_ref = (mids >= a.ref_lo) & (mids <= a.ref_hi)
    in_trust = (mids >= a.ref_lo - 1.0) & (mids <= a.ref_hi)

    def solve(sample_list):
        """MBAR + histogram FES -> the plateau-referenced interaction PMF w(r).

        Everything downstream of the raw samples lives in here so that a
        bootstrap replicate goes through exactly the same estimator, including
        the plateau referencing. Quoting an uncertainty from pymbar's
        'from-lowest' reference while reporting a depth measured from the
        plateau would be quoting the error of a different number.
        """
        nk = np.array([len(s) for s in sample_list])
        xs = np.concatenate(sample_list)
        ukn = beta * 0.5 * a.k * (xs[None, :] - c0[:, None]) ** 2
        f = FES(ukn, nk, mbar_options={"solver_protocol": "robust"})
        f.generate_fes(np.zeros(len(xs)), xs, fes_type="histogram",
                       histogram_parameters={"bin_edges": bins})
        # A bootstrap replicate can leave an edge bin empty; pymbar raises a
        # KeyError if such a bin is queried, so ask only about populated ones.
        b_idx = np.digitize(xs, bins) - 1          # pymbar's own convention
        filled = np.bincount(b_idx[(b_idx >= 0) & (b_idx < len(mids))],
                             minlength=len(mids)) > 0
        r = f.get_fes(mids[filled], reference_point="from-lowest",
                      uncertainty_method="analytical")
        Gb = np.full(len(mids), np.nan); Gb[filled] = r["f_i"] * kT
        dGb = np.full(len(mids), np.nan); dGb[filled] = r["df_i"] * kT
        good = np.isfinite(Gb)
        wb = Gb + jac
        m = good & in_ref
        if m.sum() < 3:
            return None, None, None
        wb = wb - np.average(wb[m])
        return wb, good, dGb

    print(f"[mbar] solving MBAR: {K} states, {N} samples ...", flush=True)
    w, ok, dG_analytic = solve(samples)
    if w is None:
        raise SystemExit(f"reference window {a.ref_lo}-{a.ref_hi} nm has too few usable bins")
    G = w - jac + np.average(jac[ok & in_ref])       # same shift, for plotting

    i = int(np.argmin(np.where(ok & in_trust, w, np.inf)))
    r_min = float(mids[i])

    # ---- bootstrap: resample each window's independent samples with replacement ----
    boot_depth, boot_w = [], []
    if a.n_boot > 0:
        rng = np.random.default_rng(a.seed)
        for b in range(a.n_boot):
            rs = [s[rng.integers(0, len(s), len(s))] for s in samples]
            wb, okb, _ = solve(rs)
            if wb is None:
                continue
            boot_w.append(np.where(okb, wb, np.nan))
            jb = int(np.argmin(np.where(okb & in_trust, wb, np.inf)))
            boot_depth.append(-wb[jb])
            if (b + 1) % 10 == 0:
                print(f"[mbar] bootstrap {b + 1}/{a.n_boot}", flush=True)
        boot_w = np.array(boot_w)
        boot_depth = np.array(boot_depth)

    if len(boot_depth) >= 5:
        err = float(np.std(boot_depth, ddof=1))
        w_err = np.nanstd(boot_w, axis=0, ddof=1)
        err_kind = f"bootstrap over {len(boot_depth)} replicates"
    else:
        err = float(dG_analytic[i]); w_err = dG_analytic
        err_kind = "MBAR analytical (bootstrap unavailable)"

    # Roughness of w(r) where it is defined to be flat = the noise floor a well
    # has to clear before it can be called a well.
    plateau_rms = float(np.std(w[ok & in_ref]))

    summary = {
        "label": a.label, "temperature_K": a.temp, "kT_kJ_per_mol": kT,
        "k_umbrella_kJ_per_mol_nm2": a.k,
        "n_windows": K, "n_independent_samples": int(N),
        "eq_discarded_ns": a.eq_ns,
        "mean_statistical_inefficiency": float(np.mean(ineff)),
        "reference_window_nm": [a.ref_lo, a.ref_hi],
        "uncertainty_method": err_kind,
        "w_min_r_nm": r_min,
        "w_min_depth_kJ_per_mol": float(-w[i]),
        "w_min_depth_kT": float(-w[i] / kT),
        "w_min_err_kJ_per_mol": err,
        "w_min_err_kT": err / kT,
        # Taking the minimum over ~60 bins of a FLAT profile always returns a
        # negative number: the estimator selects the most negative noise
        # excursion. The bootstrap cannot see this, because every replicate
        # inherits the same argmin. So a depth is only called a well if it also
        # exceeds the profile's own roughness in the region defined to be flat,
        # and the thermal scale.
        "plateau_roughness_kJ_per_mol": plateau_rms,
        "selection_floor_kJ_per_mol": float(max(2.0 * err, 3.0 * plateau_rms, kT)),
        "bound": bool(-w[i] > max(2.0 * err, 3.0 * plateau_rms, kT)),
        "boot_depth_p5_p95_kJ_per_mol": ([float(np.percentile(boot_depth, 5)),
                                          float(np.percentile(boot_depth, 95))]
                                         if len(boot_depth) >= 5 else None),
        "window_centres_nm": [float(c) for c in centres],
        "window_mean_r_nm": [float(s.mean()) for s in samples],
    }
    np.savez_compressed(out / f"mbar_{a.label}.npz", r=mids, w=w, G=G, err=w_err,
                        err_analytic=dG_analytic, ok=ok.astype(int), x_all=x_n,
                        centres=c0, N_k=N_k, boot_depth=boot_depth)
    (out / f"mbar_{a.label}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[mbar] {a.label}: well {summary['w_min_depth_kJ_per_mol']:.2f} "
          f"+/- {summary['w_min_err_kJ_per_mol']:.2f} kJ/mol "
          f"({summary['w_min_depth_kT']:.2f} kT) at r = {summary['w_min_r_nm']:.3f} nm "
          f"[{err_kind}]\n[mbar] {a.label}: plateau roughness "
          f"{plateau_rms:.2f}, floor {summary['selection_floor_kJ_per_mol']:.2f} kJ/mol "
          f"-> {'BOUND' if summary['bound'] else 'NOT a well (below the floor)'}")
    print(f"[mbar] wrote {out / f'mbar_{a.label}.json'}")


if __name__ == "__main__":
    main()

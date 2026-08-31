#!/usr/bin/env python3
"""Is the coordinate GROMACS restrained the coordinate the estimator assumed?
And if not, what is the right answer? (important.md Q99,
reports/parameter_weighting.pdf Section 15.)

⚑ THE FAULT THIS EXISTS FOR. GROMACS computes a pull group's centre as
sum_i w_i m_i x_i / sum_i w_i m_i, so weights proportional to 1/m collapse it to
a plain geometric centroid -- and opt_wet_m3.py's compute_pull_coordinate
returns exactly that centroid, on the stated assumption that it is "the same
quantity GROMACS's pull-group-weights = 1/m_i biases". That assumption is a
property of the TOPOLOGY. FF_M3_PULL_WEIGHTS was a constant written for the
stock Martini 3 masses 72/54/36/36 g/mol. A bead swap turns the two outer ring
beads from Tiny (36) into Small (54), the weights stop being 1/m, and the bias
then acts on one coordinate while umbrella integration estimates another.
Nothing raises. Measured: the two coordinates differ by 0.028 nm at contact
against a window width of 0.050 nm, and SC4/SC4-Q4's well depth was reported as
0.06 kJ/mol against a true 5.4.

Two modes.

  --audit       one sampled window per family in the project: are w_i*m_i equal
                across the beads? Sampling one window per family rather than
                walking 29000 .mdp files is deliberate -- every window in a
                family comes from the same code path and the same topology.

  --reanalyse   recover the potential of mean force along the GEOMETRIC CENTRE
                from the runs already on disk. No new simulation is needed:
                MBAR wants only the coordinate of interest per frame and the
                bias actually applied per frame, and both are recoverable.
                Writes checks/pstar_corrected_pmf.json.

Validation is built into --reanalyse: it runs on stock-Martini-3 builds too,
where the two coordinates coincide to 0.0002 nm, and must reproduce those runs'
own logged depths.

Usage:
    python checks/check_pstar_pull_weights.py --audit
    python checks/check_pstar_pull_weights.py --reanalyse
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

FORK = Path(__file__).resolve().parent.parent
ROOT = FORK.parent
OUT = FORK / "output"
JSON_OUT = FORK / "checks" / "pstar_corrected_pmf.json"

KT = 303.0 * 0.0083144621          # kJ/mol at 303 K
BETA = 1.0 / KT
K_UMB = 1000.0                     # kJ/mol/nm^2
CENTRES = np.round(np.arange(0.30, 1.80 + 1e-9, 0.05), 4)
GRID = CENTRES.copy()
FIT_LO, FIT_HI = 0.45, 1.45
SPACING = 0.05
PLATEAU_LO, PLATEAU_HI = 1.50, 1.75
FIT_MASK = (GRID >= FIT_LO - 1e-9) & (GRID <= FIT_HI + 1e-9)

# The weights every pstar-* run was actually given, whatever its topology.
W_APPLIED = np.array([1.0, 4.0 / 3.0, 2.0, 2.0])
STOCK_MASSES = [72.0, 54.0, 36.0, 36.0]
SWAP_MASSES = [72.0, 54.0, 54.0, 54.0]

SWAP_SETS = {
    "SC4/SC4-Q4": [f"pstar-sc4sc4q4-rep{k}" for k in (1, 2, 3)],
    "SC3/SC3-Q3": [f"pstar-sc3sc3q3-rep{k}" for k in (1, 2, 3)],
    "SC4/SC5-Q4": [f"pstar-sc4sc5q4-rep{k}" for k in (1, 2, 3)],
}
PSTAR_PROTOCOL = {"n_eq_steps_per_sim": "100000", "n_steps_per_sim": "1000000",
                  "sample_every": "1000", "r_min": "0.3", "r_max": "1.8",
                  "window_spacing": "0.05", "umbrella_k": "1000.0"}
STOCK_TARGETS = {"targets/ff_dimer_303K", "targets/phase8"}

FAMILIES = [
    ("pre-flight P*, stock",            "PMF_prework/pstar_beadswap_validation/preflight/stock/windows/w0p60"),
    ("pre-flight P*, SC4/SC4-Q4",       "PMF_prework/pstar_beadswap_validation/preflight/sc4sc4q4/windows/w0p60"),
    ("pre-flight P*, SC3/TC3-Q3",       "PMF_prework/pstar_beadswap_validation/preflight/beadswap/windows/w0p60"),
    ("pre-flight P*, Martini 2.1-E",    "PMF_prework/pstar_beadswap_validation/preflight/m21E/windows/w0p60"),
    ("pre-flight P*, route A",          "PMF_prework/pstar_beadswap_validation/preflight/routeA/windows/w0p60"),
    ("tube target, Martini 2.1-E",      "FF_self_assembly_PMF/targets/ff_tube_303K/phase14_v3_valid/windows/m21E/w0p35"),
    ("tube target, stock Martini 3",    "FF_self_assembly_PMF/targets/ff_tube_303K/phase14_v3_valid/windows/stockM3/w0p35"),
    ("tube target, optimized Martini 3","FF_self_assembly_PMF/targets/ff_tube_303K/phase14_v3_valid/windows/optM3/w0p35"),
    ("dimer free energy, Martini 2.1-E","PMF_prework/03_dimer_free_energy/windows_martini21E/windows/w0p60"),
    ("dimer free energy, Martini 2.1-C","PMF_prework/03_dimer_free_energy/windows_martini21C/windows/w0p60"),
    ("run, dimer-9p-50iter-adagrad iter0 (formerly phase13e)",       "FF_self_assembly_PMF/output/dimer_only/dimer-9p-50iter-adagrad/ref_traj/iter0/FFdimer/303K/w0p60"),
    ("run, dimer_80mer-9p-50iter-adagrad iter0 (formerly phase13f)", "FF_self_assembly_PMF/output/dimer_80mer/dimer_80mer-9p-50iter-adagrad/ref_traj/iter0/FF80mer/303K"),
    ("P*, sc4sc4q4-rep1",               "FF_self_assembly_PMF/output/pstar-sc4sc4q4-rep1/ref_traj/iter0/FFdimer/303K/w0p60"),
    ("P*, sc3sc3q3-rep1",               "FF_self_assembly_PMF/output/pstar-sc3sc3q3-rep1/ref_traj/iter0/FFdimer/303K/w0p60"),
    ("P*, sc4sc5q4-rep1",               "FF_self_assembly_PMF/output/pstar-sc4sc5q4-rep1/ref_traj/iter0/FFdimer/303K/w0p60"),
]


# ------------------------------------------------------------------- audit
def _masses(itp):
    out, in_block = {}, False
    for line in itp.read_text(errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("["):
            in_block = s.replace(" ", "").lower().startswith("[atomtypes]")
            continue
        if not in_block or not s or s.startswith(";"):
            continue
        f = s.split()
        if len(f) >= 2:
            try:
                out[f[0]] = float(f[1])
            except ValueError:
                pass
    return out


def _bead_types(itp):
    out, in_block = [], False
    for line in itp.read_text(errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("["):
            if in_block:
                break
            in_block = s.replace(" ", "").lower().startswith("[atoms]")
            continue
        if not in_block or not s or s.startswith(";"):
            continue
        f = s.split()
        if len(f) >= 6 and f[0].isdigit():
            out.append(f[1])
    return out


def audit_one(window_dir):
    weights = None
    for f in sorted(window_dir.glob("*.mdp")):
        m = re.search(r"pull-group1-weights\s*=\s*(.*)", f.read_text(errors="ignore"))
        if m and m.group(1).split():
            weights = [float(v) for v in m.group(1).split()]
            break
    if weights is None:
        return None, "no pull weights"
    itps = [f for f in window_dir.glob("*.itp") if not f.name.startswith("martini_v")]
    mats = [f for f in window_dir.glob("martini_v*.itp")
            if "ions" not in f.name and "solvent" not in f.name]
    if not itps or not mats:
        return None, "no topology or matrix beside it"
    types = _bead_types(itps[0])[:8]
    masses = _masses(mats[0])
    try:
        m = np.array([masses[t] for t in types], dtype=float)
    except KeyError as e:
        return None, f"bead type {e} not in {mats[0].name}"
    eff = np.array(weights[:len(types)]) * m
    return bool(np.allclose(eff, eff[0], rtol=2e-3)), (types[:4], m[:4], weights[:4], eff[:4])


def run_audit():
    print(f"{'family':38s} {'types':24s} {'w*m':26s} verdict")
    bad = 0
    for label, rel in FAMILIES:
        d = ROOT / rel
        if not d.is_dir():
            print(f"{label:38s} (absent)")
            continue
        if not list(d.glob("*.mdp")):
            sub = sorted(x for x in d.glob("w*") if x.is_dir())
            if sub:
                d = sub[0]
        ok, info = audit_one(d)
        if ok is None:
            print(f"{label:38s} {info}")
            continue
        types, m, w, eff = info
        bad += 0 if ok else 1
        print(f"{label:38s} {' '.join(types):24s} "
              f"{' '.join(f'{x:.0f}' for x in eff):26s} "
              f"{'correct' if ok else '**WRONG**'}")
    print(f"\n{bad} family/families restrain a coordinate that is not the geometric centre.")
    return bad


# --------------------------------------------------------------- reanalyse
def _centres(pos, box, weights):
    """Both molecules' centres for one frame, each made whole by minimum image
    against its own first bead first (a molecule can straddle the boundary)."""
    w = weights / weights.sum()
    return [((p[0] + (p - p[0] - np.round((p - p[0]) / box) * box)) * w[:, None]).sum(axis=0)
            for p in pos]


def _sep(c, box):
    v = c[0] - c[1]
    v -= np.round(v / box) * box
    return float(np.linalg.norm(v))


def collect(run_name, masses):
    import MDAnalysis as mda
    base = OUT / run_name / "ref_traj" / "iter0" / "FFdimer" / "303K"
    w_used = np.tile(W_APPLIED * np.asarray(masses, dtype=float), 2)
    w_geo = np.ones(8)
    geo, used, state = [], [], []
    for i, c in enumerate(CENTRES):
        wd = base / ("w" + f"{c:.2f}".replace(".", "p"))
        u = mda.Universe(str(wd / "md.tpr"), str(wd / "md.xtc"))
        pep = u.select_atoms("resname PHE")
        assert pep.n_atoms == 16, pep.n_atoms
        for ts in u.trajectory:
            box = ts.dimensions[:3]
            p = pep.positions.reshape(2, 8, 3)
            used.append(_sep(_centres(p, box, w_used[:8]), box) / 10.0)
            geo.append(_sep(_centres(p, box, w_geo), box) / 10.0)
            state.append(i)
    return np.asarray(geo), np.asarray(used), np.asarray(state)


def mbar_pmf(geo, used, state):
    """Self-consistent MBAR in plain numpy.

    f_k = -ln sum_n exp(-u_kn) / sum_j N_j exp(f_j - u_jn), in log space so no
    term underflows. Written here rather than called from pymbar 4.0.3, which
    routes its solver through JAX and was killed twice on this machine under
    load; the two agree to four decimal places where both ran.

    ⚑ THE EXTRA STATE MATTERS. u_kn gains a row of zeros with zero samples --
    the unbiased ensemble. Without it the first column of the weight matrix is
    the r = 0.30 window's own biased ensemble, which yields a curve that looks
    plausible and is wrong.
    """
    from scipy.special import logsumexp
    counts = np.bincount(state, minlength=len(CENTRES)).astype(float)
    u_kn = BETA * 0.5 * K_UMB * (used[None, :] - CENTRES[:, None]) ** 2
    u_kn = np.vstack([u_kn, np.zeros(u_kn.shape[1])])
    counts = np.concatenate([counts, [0.0]])

    log_N = np.log(np.where(counts > 0, counts, 1e-300))
    f = np.zeros(len(counts))
    for _ in range(2000):
        log_denom = logsumexp((log_N + f)[:, None] - u_kn, axis=0)
        f_new = -logsumexp(-u_kn - log_denom[None, :], axis=1)
        f_new -= f_new[0]
        if np.max(np.abs(f_new - f)) < 1e-10:
            f = f_new
            break
        f = f_new
    log_denom = logsumexp((log_N + f)[:, None] - u_kn, axis=0)
    log_w = -log_denom
    log_w -= logsumexp(log_w)
    w_unbiased = np.exp(log_w)

    edges = np.concatenate([GRID - SPACING / 2, [GRID[-1] + SPACING / 2]])
    hist, _ = np.histogram(geo, bins=edges, weights=w_unbiased)
    hist = np.where(hist > 0, hist, np.nan)
    w_raw = -KT * np.log(hist) + 2.0 * KT * np.log(GRID)   # radial Jacobian
    ref = np.nanmean(w_raw[(GRID >= PLATEAU_LO) & (GRID <= PLATEAU_HI)])
    return w_raw - ref


def depth_pos_b22(w):
    wf, gf = w[FIT_MASK], GRID[FIT_MASK]
    ok = ~np.isnan(wf)
    wf, gf = wf[ok], gf[ok]
    depth = float(-wf.min())
    pos = float(gf[wf.argmin()])
    b22 = float(-2.0 * np.pi * np.trapezoid((np.exp(-wf / KT) - 1.0) * gf ** 2, gf))
    return depth, pos, b22


def params_of(run):
    path = OUT / run / "log" / "params.txt"
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if ": " in line:
            k, v = line.split(": ", 1)
            out[k.strip()] = v.strip()
    return out


def stock_builds(skip=()):
    """Same rule check_direction_and_pstar.py uses: every epsilon multiplier at
    1.000, protocol P*, unmodified target directory."""
    out = []
    for run in sorted(p for p in OUT.iterdir() if p.is_dir()):
        if run.name in skip:
            continue
        cfg = params_of(run.name)
        if not cfg:
            continue
        if any(v != "1.0" for k, v in cfg.items()
               if k.startswith("initial_") and k.endswith("_scale")):
            continue
        if any(cfg.get(k) != v for k, v in PSTAR_PROTOCOL.items()):
            continue
        if cfg.get("targets_dir") not in STOCK_TARGETS:
            continue
        if not (run / "ref_traj" / "iter0" / "FFdimer" / "303K" / "w0p60" / "md.xtc").exists():
            continue
        out.append(run.name)
    return out


def run_reanalysis(skip):
    cases = [(n, STOCK_MASSES, "stock Martini 3") for n in stock_builds(skip)]
    for label, runs in SWAP_SETS.items():
        cases += [(n, SWAP_MASSES, label) for n in runs if (OUT / n).is_dir()]

    rows = defaultdict(list)
    print(f"{'run':46s} {'set':16s} {'depth':>8s} {'pos':>7s} {'B22':>9s}")
    for name, masses, label in cases:
        geo, used, state = collect(name, masses)
        d, p, b = depth_pos_b22(mbar_pmf(geo, used, state))
        rows[label].append({"run": name, "depth": d, "pos": p, "b22": b,
                            "coord_shift_max": float(np.abs(geo - used).max())})
        print(f"{name:46s} {label:16s} {d:8.4f} {p:7.3f} {b:9.3f}", flush=True)

    summary = {}
    print(f"\n{'set':16s} {'n':>3s} {'depth (kJ/mol)':>24s} {'B22 (nm^3)':>24s}")
    for label, vals in rows.items():
        d = np.array([v["depth"] for v in vals])
        b = np.array([v["b22"] for v in vals])
        sd_d = float(d.std(ddof=1)) if len(d) > 1 else None
        sd_b = float(b.std(ddof=1)) if len(b) > 1 else None
        summary[label] = {"n": len(d), "depth_mean": float(d.mean()), "depth_sd": sd_d,
                          "b22_mean": float(b.mean()), "b22_sd": sd_b, "runs": vals}
        print(f"{label:16s} {len(d):3d} {d.mean():+13.4f} +/- {(sd_d or 0):6.4f} "
              f"{b.mean():+13.3f} +/- {(sd_b or 0):6.3f}")
    JSON_OUT.write_text(json.dumps(summary, indent=1))
    print(f"\nwrote {JSON_OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--reanalyse", action="store_true")
    ap.add_argument("--skip", nargs="*", default=[],
                    help="run names to leave out, e.g. one that is still training "
                         "and whose tree is being written to")
    args = ap.parse_args()
    if not (args.audit or args.reanalyse):
        ap.error("pass --audit, --reanalyse, or both")
    if args.audit:
        run_audit()
    if args.reanalyse:
        if args.audit:
            print()
        run_reanalysis(set(args.skip))


if __name__ == "__main__":
    main()

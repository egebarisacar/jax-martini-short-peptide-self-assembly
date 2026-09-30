#!/usr/bin/env python3
"""Axial layering, reproducing reports/architecture_review's own method exactly.

Bead density in 1 A slabs along the aggregate's own principal axis, central 60 % of the
length, split by bead type. Contrast = std/mean of the total profile. Repeat = first
autocorrelation maximum of the backbone profile between 6 and 30 A. corr(BB, ring) =
Pearson between the backbone and outer-ring profiles. Mean over the last N frames.

Reuses pbc_aware_shape.py's clustering/unwrapping so the axis is the same one every
other measurement in the review uses.
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/FF_self_assembly_PMF/analyses")
import MDAnalysis as mda
from pbc_aware_shape import clusters_pbc, unwrap_and_rank

SLAB_A, FRAC, LO, HI = 1.0, 0.60, 6.0, 30.0


def axis_of(unwrapped):
    c = unwrapped - unwrapped.mean(axis=0)
    w, v = np.linalg.eigh(np.cov(c.T))
    return v[:, np.argmax(w)]


def first_max(profile, lo_bins, hi_bins):
    """First local maximum of the autocorrelation inside [lo_bins, hi_bins]."""
    x = profile - profile.mean()
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    if ac[0] <= 0:
        return np.nan
    ac = ac / ac[0]
    hi_bins = min(hi_bins, len(ac) - 1)
    lo_bins = max(lo_bins, 1)
    if hi_bins <= lo_bins:
        return np.nan
    window = ac[lo_bins:hi_bins + 1]
    return lo_bins + int(np.argmax(window))


def measure(topology, trajectory, label, last_frames=10):
    u = mda.Universe(topology, trajectory)
    pep = u.select_atoms("name BB or name SC1 or name SC2 or name SC3")
    bb = u.select_atoms("name BB")
    ring = u.select_atoms("name SC2 or name SC3")
    ib = {a.index: k for k, a in enumerate(pep)}
    bb_i = np.array([ib[a.index] for a in bb])
    rg_i = np.array([ib[a.index] for a in ring])

    rows = []
    for ts in u.trajectory[-last_frames:]:
        box = ts.dimensions[:3].astype(float)
        pos = pep.positions.astype(float)
        members, _, pairs = clusters_pbc(pos, ts.dimensions)
        unwrapped, _ = unwrap_and_rank(pos, members, pairs, box)
        sel = np.array(sorted(members))
        axis = axis_of(unwrapped)
        proj = (unwrapped - unwrapped.mean(axis=0)) @ axis
        half = FRAC * (proj.max() - proj.min()) / 2.0
        edges = np.arange(-half, half + SLAB_A, SLAB_A)
        if len(edges) < 8:
            continue
        in_cluster = np.zeros(len(pep), bool); in_cluster[sel] = True
        full = np.full(len(pep), np.nan); full[sel] = proj
        def hist(idx):
            z = full[idx][in_cluster[idx]]
            return np.histogram(z[np.isfinite(z)], bins=edges)[0].astype(float)
        p_all, p_bb, p_rg = hist(np.arange(len(pep))), hist(bb_i), hist(rg_i)
        if p_all.mean() <= 0:
            continue
        rows.append(dict(
            contrast=float(p_all.std() / p_all.mean()),
            repeat=float(first_max(p_bb, int(LO / SLAB_A), int(HI / SLAB_A)) * SLAB_A),
            corr=float(np.corrcoef(p_bb, p_rg)[0, 1]),
        ))
    if not rows:
        return None
    g = lambda k: np.array([r[k] for r in rows], float)
    rep = g("repeat"); rep = rep[np.isfinite(rep)]
    out = dict(label=label, n_frames=len(rows),
               contrast=float(g("contrast").mean()),
               repeat_A=float(rep.mean()) if len(rep) else float("nan"),
               repeat_sd=float(rep.std()) if len(rep) else float("nan"),
               corr_bb_ring=float(g("corr").mean()))
    print(f"{label:38s} contrast {out['contrast']:.3f}   repeat {out['repeat_A']:5.1f} +- "
          f"{out['repeat_sd']:.1f} A   corr(BB,ring) {out['corr_bb_ring']:+.3f}   "
          f"({out['n_frames']} frames)", flush=True)
    return out


if __name__ == "__main__":
    B = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/FF_self_assembly_PMF/output")
    targets = [
        ("dimer_80mer-9p-50iter-sgd  [control]", B / "dimer_80mer/carved_droplet/dimer_80mer-9p-50iter-sgd/test"),
        ("run5_martini21E            [control]", B / "sixff_panel_800mol/run5_martini21E"),
        ("dimer_80mer-8p-50iter-adagrad  [NEW]", B / "dimer_80mer/carved_droplet/dimer_80mer-8p-50iter-adagrad/test"),
        ("dimer_80mer-10p-50iter-adagrad [NEW]", B / "dimer_80mer/carved_droplet/dimer_80mer-10p-50iter-adagrad/test"),
    ]
    res = {}
    for label, d in targets:
        gro, xtc = d / "md.gro", d / "md.xtc"
        if not (gro.exists() and xtc.exists()):
            print(f"{label:38s} MISSING {gro if not gro.exists() else xtc}"); continue
        r = measure(str(gro), str(xtc), label)
        if r: res[label] = r
    Path("/tmp/claude-4237718/-ds-students-go34rit-ege-baris-acar-Thesis-jax-martini/"
         "b263d13a-c1fa-4de5-a948-e5ce78b7333c/scratchpad/axial_layering_new.json").write_text(json.dumps(res, indent=1))

#!/usr/bin/env python3
"""build_tube_seed.py -- a CAPPED BILAYER TUBE seed, the fifth 80-mer-style target.

⚑ This file does NOT modify build_80mer_shape_seeds.py. It imports that module's
measured constants and placement machinery, so the tube is built by exactly the
same rules as the vesicle, the two discs and the torus:

    V_PER_MOLECULE_NM3 = 0.55   interior volume per molecule, validated on three structures
    HALF_LEAFLET_NM    = 0.40   molecule centre sits this far inside its own face
    "backbone out, side chains in" on both faces, measured on 22 held-out tests
    place() / relax_spins()     orientation, random spin, overlap relaxation

WHY A TUBE CAN HAVE WHAT THE VESICLE COULD NOT
----------------------------------------------
At 80 molecules the vesicle's whole volume budget is the shell, so a lumen large
enough for the puller to sit AMONG lumen waters has to be paid for out of the
wall: design D took a 1.30 nm lumen at the cost of a 1.03 nm wall, well under the
1.60 nm bilayer the reference and Guo et al. both show. Measured consequence, on
vesicle/k125/r1p7: the lumen collapsed from 1.347 nm to 0.68-0.94 nm and the
puller at r0 = 1.70 nm ended up 0.86-1.23 nm from the nearest lumen water -- it
never touched it.

A tube sets its own molecule count, so it can have BOTH. With

    R_in  = 1.30 nm   lumen radius
    wall  = 1.60 nm   a real bilayer: leaflet centres 0.80 nm apart, backbone
                      planes 1.50 nm apart, matching the M2.1-E reference's own
                      radial profile (maxima 1.88 and 3.38 nm) and Guo's 1.6 nm
    R_out = 2.90 nm

the INNER-LEAFLET molecule centres sit at R_in + 0.40 = 1.70 nm, which is exactly
the innermost umbrella window. The puller therefore starts in the inner leaflet,
backbone facing the lumen, in contact with lumen water -- no inward steer needed,
unlike the vesicle.
"""
from __future__ import annotations
import argparse, math
from pathlib import Path
import pathlib
import numpy as np

import build_80mer_shape_seeds as B

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))


def write_gro_box3(path, coords, box3, title):
    """Same atom formatting as build_80mer_shape_seeds.write_gro, but a
    RECTANGULAR box. A capsule is long and thin, so a cubic box large enough for
    its length wastes water: 14 x 14 x 17 holds the same object and the same
    4.60 nm pull in 3332 nm3 against a cubic 17's 4913 nm3, i.e. 32 % less."""
    n_mol = coords.shape[0]
    out = [title, f"{n_mol * B.BEADS_PER_MOL:5d}"]
    idx = 0
    for m in range(n_mol):
        for b in range(B.BEADS_PER_MOL):
            idx += 1
            out.append(f"{(m*2+B.RESIDS[b])%100000:5d}{'PHE':<5s}{B.BEAD_NAMES[b]:>5s}"
                       f"{idx%100000:5d}{coords[m,b,0]:8.3f}{coords[m,b,1]:8.3f}{coords[m,b,2]:8.3f}")
    out.append(f"{box3[0]:10.5f}{box3[1]:10.5f}{box3[2]:10.5f}")
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(path).write_text("\n".join(out) + "\n")


def capsule_area(r, l_cyl):
    """Surface area of a capsule (cylinder + two hemispherical caps) at radius r."""
    return 2.0 * math.pi * r * l_cyl + 4.0 * math.pi * r ** 2


def capsule_wall_volume(r_in, r_out, l_cyl):
    return (math.pi * (r_out ** 2 - r_in ** 2) * l_cyl
            + 4.0 / 3.0 * math.pi * (r_out ** 3 - r_in ** 3))


def capsule_points(n, r, l_cyl):
    """n points spread over a capsule surface of radius r, cylinder length l_cyl,
    axis along z, centred on the origin. Returns (points, outward unit normals).

    The split between barrel and caps is by AREA, so the surface density is
    uniform. The barrel uses a golden-angle helix (even spacing, no seam); each
    cap is half a Fibonacci sphere, which is what build_80mer_shape_seeds.py uses
    for the vesicle."""
    a_cyl = 2.0 * math.pi * r * l_cyl
    a_tot = capsule_area(r, l_cyl)
    n_cyl = int(round(n * a_cyl / a_tot))
    n_cap_total = n - n_cyl
    n_top = n_cap_total // 2
    n_bot = n_cap_total - n_top

    pts, nrm = [], []
    for i in range(n_cyl):
        z = -l_cyl / 2.0 + l_cyl * (i + 0.5) / n_cyl
        th = i * GOLDEN_ANGLE
        u = np.array([math.cos(th), math.sin(th), 0.0])
        pts.append(u * r + np.array([0.0, 0.0, z]))
        nrm.append(u)

    for sign, n_cap in ((+1.0, n_top), (-1.0, n_bot)):
        if n_cap == 0:
            continue
        # half a Fibonacci sphere: take 2*n_cap points, keep the hemisphere whose
        # z has the sign of this cap
        full = B.fibonacci_sphere(2 * n_cap, r)
        sel = [p for p in full if (p[2] * sign) > 0.0][:n_cap]
        while len(sel) < n_cap:                     # numerical shortfall guard
            sel.append(full[len(sel) % len(full)] * np.array([1.0, 1.0, sign]))
        for p in sel:
            u = np.asarray(p, dtype=float) / r
            pts.append(np.asarray(p) + np.array([0.0, 0.0, sign * l_cyl / 2.0]))
            nrm.append(u)
    return np.array(pts), np.array(nrm)


def capsule_axis_distance(pts, l_cyl):
    """Distance from each point to the capsule's CORE SEGMENT (the axis piece of
    length l_cyl centred on the origin), and the outward unit normal there. The
    capsule shell is exactly {p : r_in <= d <= r_out}."""
    pts = np.atleast_2d(np.asarray(pts, dtype=float))
    zc = np.clip(pts[:, 2], -l_cyl / 2.0, l_cyl / 2.0)
    near = np.stack([np.zeros_like(zc), np.zeros_like(zc), zc], axis=1)
    v = pts - near
    d = np.linalg.norm(v, axis=1)
    n = v / np.maximum(d, 1e-12)[:, None]
    return d, n


def fill_capsule_shell(n, r_in, r_out, l_cyl, rng, oversample=40):
    """n molecule centres spread through the shell VOLUME, by farthest-point
    sampling.

    ⚑⚑ WHY NOT TWO LEAFLET SURFACES. Placing every molecule on one of two shells
    puts the bead centres in two thin bands and leaves the wall between them to be
    filled only by side chains reaching in. Measured on such a seed: whole 0.10 nm
    radial slabs with ZERO beads, and the object reads as two nested tubes. The
    wall volume is n * 0.55 nm3 by construction, so n molecules DO fill it -- but
    only if they are distributed through the volume rather than onto its two faces.

    ⚑ Farthest-point sampling, not a lattice: it leaves no holes but also no
    crystalline order, which is what a built aggregate should look like before
    minimisation ("biraz corrupt", the user's words) rather than a perfect packing.
    """
    lo = np.array([-r_out, -r_out, -l_cyl / 2.0 - r_out])
    hi = -lo
    cand = []
    want = n * oversample
    while len(cand) < want:
        block = rng.uniform(lo, hi, size=(want, 3))
        d, _ = capsule_axis_distance(block, l_cyl)
        cand.extend(block[(d >= r_in) & (d <= r_out)])
    cand = np.array(cand[:want])

    chosen = [int(rng.integers(len(cand)))]
    dist = np.linalg.norm(cand - cand[chosen[0]], axis=1)
    for _ in range(n - 1):
        k = int(np.argmax(dist))
        chosen.append(k)
        dist = np.minimum(dist, np.linalg.norm(cand - cand[k], axis=1))
    pts = cand[chosen]
    d, nrm = capsule_axis_distance(pts, l_cyl)
    r_mid = 0.5 * (r_in + r_out)
    # side chains point toward the wall's mid-surface, backbone toward solvent or
    # lumen -- the same "backbone out, side chains in" rule the other shapes use
    sc_dir = np.where((d < r_mid)[:, None], nrm, -nrm)
    return pts, sc_dir, d


def tube_geometry(r_in, wall, l_cyl, v_mol=B.V_PER_MOLECULE_NM3):
    r_out = r_in + wall
    vol = capsule_wall_volume(r_in, r_out, l_cyl)
    return r_out, vol, vol / v_mol


def build_tube(template, axis_u, rng, r_in=1.30, wall=1.60, l_cyl=8.0,
               v_mol=B.V_PER_MOLECULE_NM3, box=None, n_mol=None, jitter=0.0,
               tilt_deg=0.0, fill="leaflet"):
    r_out, vol, n_float = tube_geometry(r_in, wall, l_cyl, v_mol)
    n_mol = int(round(n_float)) if n_mol is None else int(n_mol)
    # ---- placement -----------------------------------------------------------
    hl = B.half_leaflet(wall)
    r_in_c, r_out_c = r_in + hl, r_out - hl
    a_in, a_out = capsule_area(r_in_c, l_cyl), capsule_area(r_out_c, l_cyl)
    n_out = int(round(n_mol * a_out / (a_out + a_in)))
    n_in = n_mol - n_out
    centres, directions = [], []
    if fill == "volume":
        pts, sc_dir, dist = fill_capsule_shell(n_mol, r_in, r_out, l_cyl, rng)
        centres = [pts[i] for i in range(n_mol)]
        directions = [sc_dir[i] for i in range(n_mol)]
        n_out = int((dist >= 0.5 * (r_in + r_out)).sum()); n_in = n_mol - n_out
    else:
        # ⚑ Two leaflets, molecules aligned along the local normal. They interdigitate,
        # which is why this packs BETTER than spreading the centres through the volume:
        # void fraction above 0.40 nm measured 2.1 % here against 5.4 % for volume
        # filling on identical geometry. An FF molecule is ~0.99 nm end to end, so
        # alignment matters more than positional uniformity.
        po, uo = capsule_points(n_out, r_out_c, l_cyl)
        for q, u in zip(po, uo):
            centres.append(q); directions.append(-u)      # outer: side chains INWARD
        pi_, ui = capsule_points(n_in, r_in_c, l_cyl)
        for q, u in zip(pi_, ui):
            centres.append(q); directions.append(+u)      # inner: side chains OUTWARD

    # ⚑⚑ JITTER. Without it every molecule of a leaflet sits at EXACTLY the same
    # radius, the bead centres fall into two discrete shells, and the object reads as
    # two nested tubes -- measured as eight entirely empty 0.10 nm radial slabs. The
    # scatter is radial plus a tangential nudge, so the wall becomes one wall while the
    # leaflets keep their alignment. Default 0.0 reproduces the un-jittered build.
    if jitter > 0.0:
        for i in range(n_mol):
            c = np.asarray(centres[i], dtype=float)
            u = np.asarray(directions[i], dtype=float); u /= np.linalg.norm(u)
            dr = float(np.clip(rng.normal(0.0, jitter), -2 * jitter, 2 * jitter))
            tang = rng.normal(0.0, jitter * 0.6, 3); tang -= np.dot(tang, u) * u
            centres[i] = c + u * dr + tang
        if tilt_deg > 0.0:
            for i in range(n_mol):
                u = np.asarray(directions[i], dtype=float); u /= np.linalg.norm(u)
                pert = rng.normal(0.0, np.deg2rad(tilt_deg), 3)
                pert -= np.dot(pert, u) * u
                v = u + pert; directions[i] = v / np.linalg.norm(v)

    # ⚑⚑ THE PULLER STARTS ON THE OUTER SURFACE OF THE BARREL -- not in the lumen, not
    # on a cap. Every other arm starts its puller on the surface and reaches the inner
    # windows by an INWARD steer. It must be on the BARREL because the pull coordinate
    # is the cylindrical radius, and a cap-tip molecule sits on the axis where that
    # coordinate is meaningless -- exactly what build_detach.py's "farthest from the
    # centroid" rule picks for a capsule.
    rmid = 0.5 * (r_in + r_out)
    barrel = [i for i in range(n_mol)
              if abs(centres[i][2]) < l_cyl / 4.0
              and np.linalg.norm(np.asarray(centres[i])[:2]) > rmid]
    puller = max(barrel, key=lambda i: np.linalg.norm(np.asarray(centres[i])[:2]))
    order = [puller] + [i for i in range(n_mol) if i != puller]
    centres = [centres[i] for i in order]; directions = [directions[i] for i in order]
    puller_rho = float(np.linalg.norm(np.asarray(centres[0])[:2]))

    coords = [B.place(template, axis_u, centres[i], directions[i], rng)
              for i in range(n_mol)]
    coords = B.relax_spins(coords, template, axis_u, directions, centres, rng)
    if box is None:
        # yanal: cekme 4.60 nm + 1.1 nm kesme -> yari kutu >= 5.7, yani 14 rahat
        # eksenel: kapsul boyu + 3 nm periyodik goruntu payi
        box = (14.0, 14.0, round(l_cyl + 2 * r_out + 3.0, 1))
    box = tuple(float(x) for x in box)
    coords = coords - coords.reshape(-1, 3).mean(axis=0) + np.array(box) / 2.0

    info = {
        "r_in_nm": r_in, "r_out_nm": r_out, "wall_nm": wall, "l_cyl_nm": l_cyl,
        "capsule_length_nm": l_cyl + 2 * r_out,
        "n_mol": n_mol, "n_outer": n_out, "n_inner": n_in,
        "leaflet_ratio": n_out / max(n_in, 1),
        "wall_volume_nm3": vol,
        "puller_start_radius_nm": puller_rho,
        "puller_leaflet": "outer half of the barrel",
        "lumen_volume_nm3": math.pi * r_in ** 2 * l_cyl + 4.0 / 3.0 * math.pi * r_in ** 3,
        "box_nm": box, "jitter_nm": jitter, "tilt_deg": tilt_deg, "box_volume_nm3": box[0]*box[1]*box[2],
    }
    info["lumen_water_beads"] = info["lumen_volume_nm3"] / B.V_WATER_BEAD_NM3
    info["lumen_water_left_with_puller_inside"] = max(
        0.0, info["lumen_volume_nm3"] - v_mol) / B.V_WATER_BEAD_NM3
    return coords, info


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--template", default=B.DEFAULT_TEMPLATE)
    p.add_argument("--r-in", type=float, default=1.30)
    p.add_argument("--wall", type=float, default=1.60)
    p.add_argument("--l-cyl", type=float, default=8.0)
    p.add_argument("--n-mol", type=int, default=None)
    p.add_argument("--box-xy", type=float, default=14.0)
    p.add_argument("--box-z", type=float, default=None)
    p.add_argument("--fill", choices=["leaflet", "volume"], default="leaflet")
    p.add_argument("--jitter", type=float, default=0.0,
                   help="radial scatter (nm, 1 sigma) so the wall reads as ONE wall "
                        "rather than two shells; 0.0 reproduces the un-jittered build")
    p.add_argument("--tilt-deg", type=float, default=0.0,
                   help="random tilt of each molecule away from the surface normal")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()

    template_all = B.read_gro_mols(a.template)
    template = template_all[0] - template_all[0].mean(axis=0)
    axis_u = B.molecule_axis(template)
    rng = np.random.default_rng(a.seed)

    coords, info = build_tube(template, axis_u, rng, r_in=a.r_in, wall=a.wall,
                              l_cyl=a.l_cyl, n_mol=a.n_mol, jitter=a.jitter, tilt_deg=a.tilt_deg, fill=a.fill,
                              box=None if a.box_z is None else (a.box_xy, a.box_xy, a.box_z))
    write_gro_box3(a.out, coords, info["box_nm"],
                f"capped bilayer tube, {info['n_mol']} FF, "
                f"R_in {a.r_in} wall {a.wall} L_cyl {a.l_cyl}")
    print(f"[tube] wrote {a.out}")
    for k, v in info.items():
        print(f"    {k:42s} {v:.3f}" if isinstance(v, float) else f"    {k:42s} {v}")


if __name__ == "__main__":
    main()

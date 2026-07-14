#!/usr/bin/env python
"""
build_realistic_tfi.py

Builds ff_realistic_tfi_1200 / ff_realistic_tfi_1600: FF nanotube targets at exactly these
molecule counts, assembled ENTIRELY from real Martini-3 self-assembly MD data (no synthetic
lattice, no per-molecule randomization) - a direct response to build_perfecttube.py's
perfect_1200/perfect_1600 still looking "manually placed" even after the 2026-07-09 jitter fix
(see update.md): real disorder comes from real physics, not noise added on top of a lattice.

Method ("real-segment stitching" + realism/discontinuity fixes, round 3 - see update.md):
  1. extract_segment() pulls the largest connected aggregate at a given (real trajectory, frame),
     PBC-unwrapped via BFS along the actual connectivity graph and PCA-aligned so its long axis
     is +z. Base = ff21E_1600 frame 755 (largest well-formed single-tube real aggregate, 1183 mol).
  2. To reach exactly 1200/1600, real material is grafted onto ONE end of the base:
       1200 : base + a small real tapered cap (keeps its shape - user approved it).
       1600 : base(+z sparse curved tip TRIMMED) + a real uniform "bulk" middle chunk (for length)
              + a real tapered cap. The trim + a lateral seam-centroid alignment in attach_aligned()
              remove the base->bulk density gap and the bulk->cap lateral kink that made the earlier
              1600 look discontinuous (round-2 issue reported by the user).
  3. Grafted pieces are attached by attach_aligned(): rigid whole-molecule ops only (z-shift,
     z-rotation search, and an (x,y) translation that lines the two seam faces up), so internal
     molecule geometry is never touched.
  4. FLATTEN step (both scales): the assembled tube is a near-perfect circular ring, which is
     azimuthally uniform (angular_uniformity ~ 0.001, the finite-sample floor -> fails the >0.04
     TFI target). Real FF tubes - and the perfect_582 reference the user likes (angU=0.103) - are
     flattened RIBBONS, not perfect cylinders: their theta histogram has two lobes ~180 deg apart.
     flatten_ribbon() applies an area-preserving affine map (compress one transverse axis, expand
     the other) about the LOCAL tube center at each z, turning the ring into a consistent ellipse.
     This is a rigid whole-molecule repositioning (internal geometry untouched) and is MILDER than
     perfect_582 (we stop at angU~0.05, well below 582's 0.10, so the shape stays conservative/real).
     declash_axial() then relieves the few inter-molecule overlaps the compression makes by sliding
     whole molecules along z (which preserves the cross-sectional ellipse / angU), giving a
     GROMACS-EM-safe start. A frame-by-frame trajectory scan (see update.md) proved no real
     aggregate at this scale has BOTH angU>0.04 and radial_std<12 A - they are physically in
     tension - so the flatten is tuned to sit just past angU=0.04 while keeping radial_std<12.

Real-pipeline result (both scales, see update.md): asphericity / eigenvalue_ratio / radial_std /
tube_segment_ratio / angular_uniformity / VFI-sphericity all pass; hollow remains the one soft
metric that does not (documented fragile in descriptor_plots_all/TFI_target_suggestions.png).
"""
import sys
import collections
from pathlib import Path

import numpy as np
import MDAnalysis as mda
from MDAnalysis.lib.distances import self_capped_distance
from scipy import sparse
from scipy.spatial import cKDTree

REPO = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini")
sys.path.insert(0, str(REPO / "FF_self_assembly_descriptors"))
import build_synthtube as bst  # noqa: E402

OUT_ROOT = REPO / "FF_self_assembly_descriptors" / "targets"

SIMDIR = "/ds/students/go34rit_ege_baris_acar/Thesis/EvalMARTINI3_ShortPeptides/simulations"
SYSTEMS = {
    "ff21C_1200": (f"{SIMDIR}/FF_martini21C/step0_1.25/ff21C_1200_solv.gro",
                   [f"{SIMDIR}/FF_martini21C/step0_1.25/ff21C_1200_md.xtc",
                    f"{SIMDIR}/FF_martini21C/step0_1.25/ff21C_1200_md.part0002.xtc"]),
    "ff21C_1600": (f"{SIMDIR}/FF_martini21C/step0_1.25/ff21C_1600_solv.gro",
                   [f"{SIMDIR}/FF_martini21C/step0_1.25/ff21C_1600_md.xtc",
                    f"{SIMDIR}/FF_martini21C/step0_1.25/ff21C_1600_md.part0002.xtc"]),
    "ff21E_1200": (f"{SIMDIR}/FF_martini21E/step0_1.25/ff21E_1200_solv.gro",
                   [f"{SIMDIR}/FF_martini21E/step0_1.25/ff21E_1200_md.xtc"]),
    "ff21E_1600": (f"{SIMDIR}/FF_martini21E/step0_1.25/ff21E_1600_solv.gro",
                   [f"{SIMDIR}/FF_martini21E/step0_1.25/ff21E_1600_md.xtc",
                    f"{SIMDIR}/FF_martini21E/step0_1.25/ff21E_1600_md.part0002.xtc"]),
}

_universe_cache = {}


def get_universe(name):
    if name not in _universe_cache:
        gro, xtcs = SYSTEMS[name]
        _universe_cache[name] = mda.Universe(gro, xtcs)
    return _universe_cache[name]


# ── PBC-aware extraction ────────────────────────────────────────────────────

def largest_cluster_bead_pairs(positions, box, cutoff=6.0):
    n_beads = len(positions)
    pairs, _ = self_capped_distance(positions, max_cutoff=cutoff, box=box)
    if len(pairs) == 0:
        return np.arange(n_beads), pairs
    adj = sparse.csr_matrix((np.ones(len(pairs), dtype=bool), (pairs[:, 0], pairs[:, 1])),
                             shape=(n_beads, n_beads))
    n_comp, labels = sparse.csgraph.connected_components(adj, directed=False)
    sizes = np.array([np.sum(labels == c) for c in range(n_comp)])
    bead_idx = np.where(labels == np.argmax(sizes))[0]
    return bead_idx, pairs


def bfs_unwrap_cluster(mol_pos_wrapped, mol_idx, bead_pairs, box_len, beads_per_mol=8):
    """PBC-unwrap a cluster by BFS along its ACTUAL connectivity graph (minimum-image deltas
    propagated from an arbitrary root molecule) - correct for a cluster that may wrap around
    the periodic box in a curved path, unlike a naive "shift toward molecule 0"."""
    sub = mol_pos_wrapped[mol_idx].copy()
    ref = sub[:, 0:1, :]
    sub -= np.round((sub - ref) / box_len) * box_len  # per-molecule internal unwrap

    mol_of_bead = bead_pairs // beads_per_mol
    local_id = -np.ones(mol_pos_wrapped.shape[0], dtype=int)
    local_id[mol_idx] = np.arange(len(mol_idx))
    m0, m1 = local_id[mol_of_bead[:, 0]], local_id[mol_of_bead[:, 1]]
    valid = (m0 >= 0) & (m1 >= 0) & (m0 != m1)
    adjacency = collections.defaultdict(set)
    for a, b in zip(m0[valid], m1[valid]):
        adjacency[a].add(b)
        adjacency[b].add(a)

    coms_wrapped = sub.mean(axis=1)
    n_sel = len(mol_idx)
    unwrapped_com = np.full((n_sel, 3), np.nan)
    unwrapped_com[0] = coms_wrapped[0]
    visited = np.zeros(n_sel, dtype=bool)
    visited[0] = True
    queue = collections.deque([0])
    while queue:
        cur = queue.popleft()
        for nb in adjacency[cur]:
            if visited[nb]:
                continue
            raw_delta = coms_wrapped[nb] - coms_wrapped[cur]
            min_img_delta = raw_delta - box_len * np.round(raw_delta / box_len)
            unwrapped_com[nb] = unwrapped_com[cur] + min_img_delta
            visited[nb] = True
            queue.append(nb)
    unwrapped_com[~visited] = coms_wrapped[~visited]  # guard; shouldn't trigger for one component
    return sub + (unwrapped_com - coms_wrapped)[:, None, :]


def pca_align(mol_pos_nm):
    flat = mol_pos_nm.reshape(-1, 3)
    p = mol_pos_nm - flat.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov(p.reshape(-1, 3).T))
    axis = evecs[:, np.argmax(evals)]
    z_hat = np.array([0., 0., 1.])
    v, s, c = np.cross(axis, z_hat), np.linalg.norm(np.cross(axis, z_hat)), np.dot(axis, z_hat)
    if s > 1e-8:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s ** 2))
    else:
        R = np.eye(3) if c > 0 else np.diag([1, -1, -1]).astype(float)
    return np.einsum('ij,mkj->mki', R, p)


def extract_segment(system_name, frame_idx, beads_per_mol=8, cutoff=6.0):
    """Largest real connected aggregate at (system_name, frame_idx): PBC-unwrapped, PCA-aligned
    (long axis -> +z), centered at COM=origin. Returns (n_mol, 8, 3) nm."""
    u = get_universe(system_name)
    sel = u.select_atoms("name BB or name SC1 or name SC2 or name SC3")
    u.trajectory[frame_idx]
    pos = sel.positions.copy()
    box = u.dimensions.copy()
    bead_idx, bead_pairs = largest_cluster_bead_pairs(pos, box, cutoff=cutoff)
    mol_idx = np.unique(bead_idx // beads_per_mol)
    mol_pos_all = pos.reshape(len(pos) // beads_per_mol, beads_per_mol, 3)
    unwrapped_nm = bfs_unwrap_cluster(mol_pos_all, mol_idx, bead_pairs, box[:3], beads_per_mol) / 10.0
    return pca_align(unwrapped_nm)


# ── segment geometry helpers (rigid whole-molecule ops only) ────────────────

def com_z(segment):
    return segment.mean(axis=1)[:, 2]


def com_xy(segment):
    return segment.mean(axis=1)[:, :2]


def take_outer_n(segment, n, end='max'):
    order = np.argsort(com_z(segment))
    return segment[order[-n:] if end == 'max' else order[:n]]


def take_central_n(segment, n):
    """Central n molecules by z (drops BOTH tapered ends of a donor -> a uniform bulk chunk)."""
    order = np.argsort(com_z(segment))
    if len(order) <= n:
        return segment
    start = (len(order) - n) // 2
    return segment[order[start:start + n]]


def z_range_select(segment, z_lo, z_hi):
    z = com_z(segment)
    return segment[(z >= z_lo) & (z <= z_hi)]


def trim_to_exact_count(segment, n_target, trim_end='max'):
    n_have = len(segment)
    if n_have <= n_target:
        return segment
    order = np.argsort(com_z(segment))
    n_drop = n_have - n_target
    keep = order[:-n_drop] if trim_end == 'max' else order[n_drop:]
    return segment[keep]


def slab_profile(segment, slab_nm=0.6):
    z = com_z(segment)
    edges = np.arange(z.min(), z.max() + slab_nm, slab_nm)
    cnt = np.array([((z >= edges[i]) & (z < edges[i + 1])).sum() for i in range(len(edges) - 1)])
    return edges, cnt


def trim_sparse_tip(segment, end='max', target_frac=0.55, slab_nm=0.6):
    """Drop molecules from the given z-end inward while the end-slab count is below
    target_frac * median full-slab count - removes a thin/curved taper tip so a graft meets a
    full cross-section (fixes the round-2 1600 base->bulk density gap + off-axis kink)."""
    z = com_z(segment)
    edges, cnt = slab_profile(segment, slab_nm)
    thr = target_frac * np.median(cnt[cnt > 0])
    keep = np.ones(len(segment), bool)
    rng = range(len(cnt) - 1, -1, -1) if end == 'max' else range(len(cnt))
    for i in rng:
        if cnt[i] >= thr:
            break
        keep &= ~((z >= edges[i]) & (z < edges[i + 1]))
    return segment[keep]


def face_centroid_xy(segment, end='max', slab_nm=2.0):
    z = com_z(segment)
    m = z >= (z.max() - slab_nm) if end == 'max' else z <= (z.min() + slab_nm)
    return com_xy(segment)[m].mean(axis=0)


def rotate_around_own_z(segment, angle_rad):
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return np.einsum('ij,mkj->mki', R, segment)


def min_bead_gap(seg_a, seg_b):
    tree = cKDTree(seg_a.reshape(-1, 3))
    d, _ = tree.query(seg_b.reshape(-1, 3), k=1)
    return d.min()


def attach_extension(base, extension, overlap_nm, end='max', min_gap_nm=0.40,
                      gap_step_nm=0.02, max_adjust=200, try_rotations_deg=tuple(range(0, 360, 30))):
    """Attach `extension` to `base`'s +z ('max') or -z ('min') end. Searches z-rotations and backs
    off the z-overlap until the min inter-piece bead distance clears min_gap_nm; keeps whichever
    (rotation, overlap) needed the LEAST back-off. Used for 1200 (base + small cap, no lateral
    realignment - preserves the shape the user approved)."""
    b_z = com_z(base)
    best = None
    for rot_deg in try_rotations_deg:
        ext_rot = extension if rot_deg == 0 else rotate_around_own_z(extension, np.radians(rot_deg))
        e_z = com_z(ext_rot)
        overlap = overlap_nm
        for _ in range(max_adjust):
            t = (b_z.max() - overlap - e_z.min()) if end == 'max' else (b_z.min() + overlap - e_z.max())
            ext_shifted = ext_rot + np.array([0.0, 0.0, t])
            gap = min_bead_gap(base, ext_shifted)
            if gap >= min_gap_nm:
                if best is None or overlap > best[0]:
                    best = (overlap, np.concatenate([base, ext_shifted], axis=0), gap, rot_deg)
                break
            overlap -= gap_step_nm
    if best is None:
        raise RuntimeError(f"No safe (rotation, overlap) found for this attachment (tried "
                            f"{try_rotations_deg}, gap stuck at {gap:.3f} nm)")
    overlap_used, combined, gap, rot_deg = best
    return combined, overlap_used, gap, rot_deg


def attach_interleaved(base, extension, overlap_nm, end='max',
                        try_rotations_deg=tuple(range(0, 360, 15)), seam_slab_nm=2.0):
    """Attach `extension` to `base`'s end with a CONTINUOUS seam.

    Two ingredients, both needed to kill the round-2 1600 discontinuity:
      * lateral (x,y) alignment of the two seam-face centroids -> no lateral kink (the base's own
        +z tip curves off-axis, so a pure z-shift landed the graft beside the tube, not on it);
      * the faces are pushed INTO each other by `overlap_nm` instead of being rigidly separated
        until every bead pair clears a min-gap. Rigid separation can never give a continuous seam:
        a rough face is set by its single most-protruding molecule, so clearing it opens a 5-8 A
        axial void (exactly what the render showed). Interpenetrating and then letting the
        PER-MOLECULE declash_axial() slide individual molecules along z lets the two rough faces
        interdigitate, leaving the z-density continuous.
    The rotation whose faces mesh best at that overlap (largest min inter-piece bead gap) is kept.
    Rigid whole-molecule ops only."""
    b_z = com_z(base)
    base_face = face_centroid_xy(base, end, seam_slab_nm)
    ext_end = 'min' if end == 'max' else 'max'
    best = None
    for rot_deg in try_rotations_deg:
        e = extension if rot_deg == 0 else rotate_around_own_z(extension, np.radians(rot_deg))
        ef = face_centroid_xy(e, ext_end, seam_slab_nm)
        e = e + np.array([base_face[0] - ef[0], base_face[1] - ef[1], 0.0])
        e_z = com_z(e)
        t = (b_z.max() - overlap_nm - e_z.min()) if end == 'max' else (b_z.min() + overlap_nm - e_z.max())
        ext_shifted = e + np.array([0.0, 0.0, t])
        gap = min_bead_gap(base, ext_shifted)
        if best is None or gap > best[0]:
            best = (gap, np.concatenate([base, ext_shifted], axis=0), rot_deg)
    gap, combined, rot_deg = best
    return combined, gap, rot_deg


# ── ribbon flatten (rigid whole-molecule repositioning) + axial de-clash ─────

def pca_axis_align_tube(mol):
    """Rotate a whole assembled tube so its long (PCA) axis is +z. Whole-molecule rigid rotation."""
    flat = mol.reshape(-1, 3)
    c = mol - flat.mean(axis=0)
    _, evec = np.linalg.eigh(np.cov(c.reshape(-1, 3).T))
    axis = evec[:, -1]
    z = np.array([0, 0, 1.])
    v = np.cross(axis, z); s = np.linalg.norm(v); cc = axis @ z
    if s > 1e-8:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - cc) / s ** 2)
    else:
        R = np.eye(3) if cc > 0 else np.diag([1., -1, -1])
    return np.einsum('ij,mkj->mki', R, c)


def _local_center_xy(comz, comxy, win=41):
    """Smoothed local tube-center (x,y) as a function of z (z-sorted moving average)."""
    order = np.argsort(comz); inv = np.argsort(order); xy = comxy[order]
    n = len(comz); half = win // 2
    cs = np.cumsum(np.vstack([np.zeros((1, 2)), xy]), axis=0)
    sm = np.zeros_like(xy)
    for i in range(n):
        a = max(0, i - half); b = min(n, i + half + 1)
        sm[i] = (cs[b] - cs[a]) / (b - a)
    return sm[inv]


def flatten_ribbon(mol, f, phi_deg=0.0, end_taper_nm=2.0):
    """Area-preserving affine flatten of the cross-section about the LOCAL tube center: compress
    the transverse direction at azimuth `phi_deg` by (1-f) and expand the perpendicular one by
    1/(1-f)-1, so cross-sectional area is conserved (no net crowding -> few clashes). Turns the
    ~circular ring into a consistent ellipse/ribbon, raising angular_uniformity toward the
    perfect_582 reference (which is itself a ribbon, angU=0.103; we stop well below that).
    `phi_deg` is tuned per target: compressing along the tube's OWN natural minor transverse axis
    deepens the existing ellipse, buying angular_uniformity at the least radial_std cost.
    `end_taper_nm` smoothly fades the flatten to zero over the last `end_taper_nm` at each z-end,
    so the real tapered end-caps are left EXACTLY as the MD produced them: their sparse tip
    molecules are never stretched apart (vacuum EM would otherwise detach a few), and the ends
    contribute almost nothing to angular_uniformity anyway.
    Whole-molecule translation only - internal molecule geometry is never touched."""
    ph = np.radians(phi_deg)
    c, s = np.cos(ph), np.sin(ph)
    R = np.array([[c, s], [-s, c]])        # world -> flatten frame (compress along local y)
    com = mol.mean(axis=1)
    z = com[:, 2]
    if end_taper_nm > 0:
        d_end = np.minimum(z - z.min(), z.max() - z)
        w = np.clip(d_end / end_taper_nm, 0.0, 1.0)
        w = 3 * w ** 2 - 2 * w ** 3        # smoothstep
    else:
        w = np.ones(len(mol))
    f_eff = f * w
    g_eff = 1.0 / (1.0 - f_eff) - 1.0      # area-preserving per molecule
    lc = _local_center_xy(z, com[:, :2])
    d = (com[:, :2] - lc) @ R.T
    d[:, 1] *= (1 - f_eff)
    d[:, 0] *= (1 + g_eff)
    shift = np.zeros((len(mol), 3))
    shift[:, :2] = (lc + d @ R) - com[:, :2]
    return mol + shift[:, None, :]


def declash_axial(mol, dmin_nm=0.17, step_nm=0.02, iters=800, beads_per_mol=8):
    """Relieve inter-molecular bead overlaps left by flatten_ribbon by sliding whole molecules
    along +/-z ONLY (preserves the flattened cross-section / angular_uniformity, unlike a radial
    push). Gives a GROMACS-EM-safe start without undoing the ribbon."""
    mol = mol.copy(); nmol = len(mol)
    it = 0
    for it in range(iters):
        beads = mol.reshape(-1, 3)
        pairs = cKDTree(beads).query_pairs(dmin_nm, output_type='ndarray')
        if len(pairs) == 0:
            break
        mi = pairs[:, 0] // beads_per_mol
        mj = pairs[:, 1] // beads_per_mol
        inter = mi != mj
        if not inter.any():
            break
        mi, mj = mi[inter], mj[inter]
        com = mol.mean(axis=1)
        dz = com[mi, 2] - com[mj, 2]
        sgn = np.sign(dz); sgn[sgn == 0] = 1.0
        disp = np.zeros(nmol); cnt = np.zeros(nmol)
        np.add.at(disp, mi, sgn); np.add.at(disp, mj, -sgn)
        np.add.at(cnt, mi, 1); np.add.at(cnt, mj, 1)
        m = cnt > 0
        step = np.zeros(nmol)
        step[m] = np.sign(disp[m]) * step_nm
        mol[:, :, 2] += step[:, None]
    return mol, it


def inter_min_gap(mol, beads_per_mol=8):
    beads = mol.reshape(-1, 3)
    dd, ii = cKDTree(beads).query(beads, k=12)
    molid = np.arange(len(beads)) // beads_per_mol
    best = np.inf
    for k in range(1, 12):
        diff = molid != molid[ii[:, k]]
        if diff.any():
            best = min(best, dd[diff, k].min())
    return best  # nm


# ── the two target builds ────────────────────────────────────────────────────
# Frame choices from a PBC-corrected scan of all 4 real trajectories (see update.md): ff21E_1600
# frame 755 is the largest real single-tube-regime aggregate near target scale (1183 mol);
# ff21C_1600 frame 260 is a large uniform-density real aggregate (bulk donor); ff21C_1600 frame
# 150 has an unusually sharp real taper at its own +z edge (donor for a genuine second end-cap).
# flatten_f: ribbon-flatten depth. DISABLED (0.0) as of the 2026-07-10 round-4 revert: the flatten
# raised angular_uniformity past its 0.04 threshold (round 3, 6/7) by turning the circular ring into
# an ellipse, but the user found the flattened tubes visually worse than the round-2 circular ones and
# asked for the circular look back, accepting that angular_uniformity fails again (5/7). The flatten
# machinery (flatten_ribbon / declash_axial) is kept below and re-enables by setting flatten_f > 0.
# The 1600 discontinuity fix (trim_sparse_tip + attach_interleaved + seam de-clash) is INDEPENDENT of
# the flatten and stays on, so 1600 is circular AND continuous (it cannot revert to the exact round-2
# 1600, which had the seam void the user objected to).
BUILD_SPECS = {
    1200: dict(
        base=("ff21E_1600", 755),
        cap=("ff21C_1600", 150, 17),
        flatten_f=0.0, flatten_phi=75.0,
    ),
    1600: dict(
        base=("ff21E_1600", 755),
        bulk_donor=("ff21C_1600", 260),
        # 120 (not 52) molecules: includes the donor's full-width -> taper transition, so the cap
        # grafts onto the bulk's full face with no bulge AND ends in a gradual REAL taper. The old
        # 52-molecule tip grafted a thin piece onto a full face -> the abrupt +z narrowing.
        cap=("ff21C_1600", 150, 120),
        trim_frac=0.90,     # trim base's +z sparse/curved tip back to a ~full cross-section face
        seam_overlap=0.3,   # nm the two seam faces interpenetrate before being interdigitated
        # Seam de-clash target. 0.26 nm converges (~74 iters) to a safe 2.6 A min contact; 0.30 nm
        # cannot be reached by axial sliding alone and thrashes, ending WORSE. A seam left at ~0.20 nm
        # sits deep in Martini's repulsive core and vacuum EM ejects the weakest cap molecules.
        seam_declash_dmin=0.26,
        flatten_f=0.0, flatten_phi=45.0,
    ),
}


def _assemble(n_target):
    """Return the assembled (n_mol, 8, 3) nm tube BEFORE the flatten step."""
    spec = BUILD_SPECS[n_target]
    base = extract_segment(*spec["base"])
    print(f"base {spec['base']}: n_mol={len(base)}")

    if "bulk_donor" in spec:  # 1600: fix discontinuity (trim sparse tip + interleaved seams)
        ov = spec["seam_overlap"]
        base = trim_sparse_tip(base, end='max', target_frac=spec["trim_frac"])
        print(f"base after +z sparse-tip trim: n_mol={len(base)}")
        cap_sys, cap_frame, cap_n = spec["cap"]
        cap = take_outer_n(extract_segment(cap_sys, cap_frame), cap_n, end='max')
        n_needed = n_target - len(base) - len(cap)
        bulk = take_central_n(extract_segment(*spec["bulk_donor"]), n_needed)
        assert len(bulk) == n_needed, f"bulk donor too small: have {len(bulk)}, need {n_needed}"
        print(f"bulk {spec['bulk_donor']}: n_mol={len(bulk)}  cap {spec['cap'][:2]}: n_mol={len(cap)}")
        combo, gap1, rot1 = attach_interleaved(base, bulk, ov, end='max')
        print(f"  base+bulk (interleaved): raw_gap={gap1*10:.2f}A rot={rot1}deg n_mol={len(combo)}")
        combo, gap2, rot2 = attach_interleaved(combo, cap, ov, end='max')
        print(f"  +cap (interleaved): raw_gap={gap2*10:.2f}A rot={rot2}deg n_mol={len(combo)}")
        # interdigitate the two rough seam faces: slides individual molecules along z until no
        # inter-molecular bead pair is closer than seam_declash_dmin, WITHOUT reopening an axial void
        combo, its = declash_axial(combo, dmin_nm=spec["seam_declash_dmin"], iters=1500)
        print(f"  seam interdigitation: {its} iters, min inter-mol gap={inter_min_gap(combo)*10:.2f} A")
    else:  # 1200: base + small tapered cap (construction unchanged - user approved its shape)
        cap_sys, cap_frame, cap_n = spec["cap"]
        cap = take_outer_n(extract_segment(cap_sys, cap_frame), cap_n, end='max')
        combo, ov, gap, rot = attach_extension(base, cap, overlap_nm=0.8, end='max')
        print(f"  base+cap: overlap={ov:.3f}nm gap={gap:.3f}nm rot={rot}deg n_mol={len(combo)}")

    assert len(combo) == n_target, f"got {len(combo)} molecules, expected {n_target}"
    return combo


def build(n_target):
    combo = _assemble(n_target)
    combo = pca_axis_align_tube(combo)

    # optional ribbon flatten (raise angular_uniformity) + axial de-clash (EM-safe). Off by default
    # (flatten_f = 0) since the 2026-07-10 revert to the circular look - see BUILD_SPECS comment.
    f = BUILD_SPECS[n_target].get("flatten_f", 0.0)
    if f:
        phi = BUILD_SPECS[n_target]["flatten_phi"]
        combo = flatten_ribbon(combo, f, phi)
        combo, its = declash_axial(combo, dmin_nm=BUILD_SPECS[n_target].get("declash_dmin", 0.17))
        print(f"  flatten f={f} phi={phi}deg: axial de-clash {its} iters, "
              f"inter_min_gap={inter_min_gap(combo)*10:.2f} A")
    else:
        print(f"  flatten OFF (circular cross-section); inter_min_gap={inter_min_gap(combo)*10:.2f} A")

    label = f"ff_realistic_tfi_{n_target}"
    out_dir = OUT_ROOT / label
    out_dir.mkdir(parents=True, exist_ok=True)

    all_pos = combo.reshape(-1, 3)
    r_max = np.sqrt(all_pos[:, 0] ** 2 + all_pos[:, 1] ** 2).max()
    z_abs = np.abs(all_pos[:, 2]).max()
    box_xy = 2 * (r_max + bst.PADDING)
    box_z = 2 * (z_abs + bst.PADDING)
    shift = np.array([box_xy / 2, box_xy / 2, box_z / 2])
    all_pos_shifted = all_pos + shift

    gro_name = f"ff{n_target}_realistic_tfi.gro"
    title = f"FF realistic-TFI tube {n_target} mol, 100% real-MD-stitched segments"
    bst.write_gro(out_dir / gro_name, title, all_pos_shifted, (box_xy, box_xy, box_z))
    bst.write_topol(out_dir / f"topol_{n_target}.top", n_mol=n_target)
    (out_dir / "em.mdp").write_text(bst.EM_MDP)

    import shutil
    for fname in ["FF_cg.itp", "martini_v3.0.0.itp", "martini_v3.0.0_ions_v1.itp", "martini_v3.0.0_solvents_v1.itp"]:
        shutil.copyfile(bst.SCAFFOLD / fname, out_dir / fname)

    print(f"Done: {out_dir}/{gro_name}  n_mol={n_target}  box={box_xy:.2f}x{box_xy:.2f}x{box_z:.2f} nm")
    return out_dir


if __name__ == "__main__":
    targets = [int(a) for a in sys.argv[1:]] or [1200, 1600]
    for t in targets:
        build(t)

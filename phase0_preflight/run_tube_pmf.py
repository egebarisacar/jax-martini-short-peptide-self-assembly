#!/usr/bin/env python3
"""run_tube_pmf.py -- Phase 11 (crystal-growth PMF, plan_FF_PMF.md
Phase 11 Phase A.3/A.4). Adapted from this directory's own
run_dimer_pmf_sbeads.py (eq/steer/windows/run stage structure, mdrun-batching
"N at a time" logic) for the ONE structural difference the tube needs:

  - geometry = direction (pull along the tube axis, vec 0 0 1), not distance
    between two free molecules -- see observables/pmf.py's own jacobian
    option, which must be "none" for this coordinate (no r^2 volume element
    to correct for a molecule pulled off a flat face).
  - pull groups are ONE puller molecule and ONE specific lattice neighbour
    ("reference"), not the whole-molecule molA/molB split.
  - 70 of the 72 molecules (reference + the rest of the tube) carry backbone
    position restraints (FF_split_tube.itp / FF_split_tube_m21E.itp,
    unconditional -- not #ifdef-guarded), so refcoord-scaling=com is
    required under pressure coupling (grompp WARNING otherwise).

Force-field switching: FF_self_assembly_PMF/targets/ff_tube_303K/
already carries every itp variant this script needs --
FF_split_tube.itp (Martini 3 bonded terms + restraints) paired with EITHER
martini_v3.0.0.itp (stock) OR a scaled copy (optimized), and
FF_split_tube_m21E.itp (Martini 2.1-E bonded terms + restraints) paired with
martini_v2.1.itp. Coordinates are shared across all three (Phase A.1 step 5:
"Build ONCE and hand the SAME coordinates to every force field") -- only the
STEER stage needs to actually run to build that shared bank; each force
field then only runs its own `windows`+`run` stages against it.

Stages
  steer   slow constant-velocity pull from r_min to r_max along the tube
          axis, restraints active throughout, saving frames every few ps
  windows extract one starting frame per umbrella centre from the (shared,
          force-field-agnostic) steer trajectory, grompp each window under
          THIS run's force field
  run     execute the windows N-at-a-time
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import time
from pathlib import Path

TUBE_TGT = Path("/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/FF_self_assembly_PMF/targets/ff_tube_303K")
# BUILD is set at the top of main() from --build-dir-name; steer/windows
# live under --phase-dir. Reorganised 2026-08-19 (PHASE_MAP.md): the tube
# target now separates its three generations into phase11_v1_invalid/,
# phase14_v2_wrongpulldir/ and phase14_v3_valid/, with the corrected box
# shared in phase14_build/. Defaults below point at the CURRENT valid
# generation. To touch an older one, pass --phase-dir explicitly.
BUILD = TUBE_TGT / "phase14_build"

# Per-force-field file sets. "topol_top_molecules" is the [ molecules ]
# block tail (after FF_pull/FF_restrained's counts, which are fixed at
# 1/71 by the tube's own construction) -- water count filled in from the
# build's own solvated .gro at runtime.
FF_CONFIG = {
    "stockm3": {
        "itp_files": ["martini_v3.0.0.itp", "martini_v3.0.0_ions_v1.itp",
                      "martini_v3.0.0_solvents_v1.itp", "FF_split_tube.itp"],
        "nonbonded_override": None,  # use martini_v3.0.0.itp as-is (stock)
        "masses": [72.0, 54.0, 36.0, 36.0, 72.0, 54.0, 36.0, 36.0],
    },
    "optm3": {
        "itp_files": ["martini_v3.0.0.itp", "martini_v3.0.0_ions_v1.itp",
                      "martini_v3.0.0_solvents_v1.itp", "FF_split_tube.itp"],
        # Copied in at runtime from phase6c-dimer-4p-200iter's own best_param_set.
        "nonbonded_override": Path(
            "/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini/FF_self_assembly_PMF/"
            "output/phase6c-dimer-4p-200iter/test/best_param_set/"
            "martini_v3.0.0_optimized.itp"
        ),
        "masses": [72.0, 54.0, 36.0, 36.0, 72.0, 54.0, 36.0, 36.0],
    },
    "m21E": {
        "itp_files": ["martini_v2.1.itp", "martini_v2.0_ions.itp",
                      "martini_v2.0_solvents.itp", "FF_split_tube_m21E.itp"],
        "nonbonded_override": None,
        "masses": [72.0, 45.0, 45.0, 45.0, 72.0, 45.0, 45.0, 45.0],
    },
}


def run(cmd, cwd, log=None, check=True, stdin=None):
    print("+ " + " ".join(str(c) for c in cmd), flush=True)
    if log is None:
        return subprocess.run([str(c) for c in cmd], cwd=cwd, check=check,
                               input=stdin, text=True if stdin else None)
    with open(log, "ab") as fh:
        if stdin is not None:
            proc = subprocess.run([str(c) for c in cmd], cwd=cwd, check=check,
                                   input=stdin.encode(), stdout=fh, stderr=subprocess.STDOUT)
            return proc
        return subprocess.run([str(c) for c in cmd], cwd=cwd, check=check,
                               stdout=fh, stderr=subprocess.STDOUT)


def mdrun_cmd(gmx, deffnm, ntomp, gpu_id=None):
    cmd = [gmx, "mdrun", "-deffnm", deffnm, "-ntomp", str(ntomp), "-pin", "off"]
    if gpu_id is None:
        cmd += ["-nb", "cpu"]
    else:
        cmd += ["-nb", "gpu", "-gpu_id", str(gpu_id)]
    return cmd


def pull_weights(masses):
    w = [1.0 / m for m in masses]
    lo = min(w)
    return " ".join(f"{v / lo:.6f}" for v in w)


def pull_block(masses, init_nm, rate_nm_per_ps, k, nstout,
                lateral_cage=True, cage_radius_nm=0.5, cage_k=1000.0,
                pull_vec_z=1):
    """Phase 14 (plan_FF_PMF.md S20.3 step 1, Design A). Coordinate 1 is
    unchanged from Phase 11 -- the z-only umbrella that was always the
    intended measurement. Coordinate 2 is new: a flat-bottom restraint on
    the LATERAL (x,y) distance between puller and reference. Inside
    cage_radius_nm the added term is exactly zero, so it does not touch the
    physics at the lattice site itself; only once the puller tries to drift
    sideways -- which check_puller_stays_on_site.py showed it does, by
    1.7-2.6 nm, in every one of Phase 11's 44 windows -- does the term turn
    on and push it back toward directly above/below the reference. Without
    this, coordinate 1 alone cannot tell "left the site along z" apart from
    "slid around the tube's outside to a different neighbour", which is
    exactly the failure Phase 11 had.
    Set lateral_cage=False to reproduce Phase 11's original single-coordinate
    block byte-for-byte (kept only for the identifiability regression test
    in checks/check_identifiability_tube.py, which reads real Phase-11
    windows and must keep parsing them the same way).
    pull_vec_z (Phase 14 second fix, important.md Q47): GROMACS's own
    geometry=direction convention computes the coordinate value as
    (group2 - group1) projected onto pull-coord1-vec, i.e. (reference -
    puller) here. The puller's own lattice site sits ABOVE the reference's
    (confirmed in both Phase 11's and Phase 14's own build JSONs), so with
    the original vec=(0,0,1) every window's positive target separation
    forced the puller DOWN through the reference and into the rest of the
    restrained lattice -- not up into the fresh water Phase 14 built above
    it. pull_vec_z=1 (default) reproduces that original, wrong-direction
    behaviour byte-for-byte. pull_vec_z=-1 flips the vector so a positive
    target separation instead means (puller - reference), matching the
    puller's actual natural position and the side the water buffer is on."""
    weights = pull_weights(masses)
    lines = [
        "",
        "; ---- direction pull along the tube axis (puller vs. one named ----",
        "; ---- lattice neighbour, restraints on everyone else) ----",
        "pull                       = yes",
        "pull-ngroups               = 2",
        f"pull-ncoords               = {2 if lateral_cage else 1}",
        "pull-group1-name           = puller",
        f"pull-group1-weights        = {weights}",
        "pull-group2-name           = reference",
        f"pull-group2-weights        = {weights}",
        "pull-coord1-type           = umbrella",
        "pull-coord1-geometry       = direction",
        f"pull-coord1-vec            = 0 0 {pull_vec_z}",
        "pull-coord1-groups         = 1 2",
        "pull-coord1-dim            = N N Y",
        "pull-coord1-start          = no",
        f"pull-coord1-init           = {init_nm:.4f}",
        f"pull-coord1-rate           = {rate_nm_per_ps:.6f}",
        f"pull-coord1-k              = {k:.1f}",
    ]
    if lateral_cage:
        lines += [
            "; ---- Phase 14 addition: flat-bottom cage on the LATERAL ----",
            "; ---- separation, zero inside cage_radius_nm, keeps the ----",
            "; ---- puller from re-docking onto a different neighbour ----",
            "pull-coord2-type           = flat-bottom",
            "pull-coord2-geometry       = distance",
            "pull-coord2-groups         = 1 2",
            "pull-coord2-dim            = Y Y N",
            "pull-coord2-start          = no",
            f"pull-coord2-init           = {cage_radius_nm:.4f}",
            f"pull-coord2-k              = {cage_k:.1f}",
        ]
    lines += [
        "pull-pbc-ref-prev-step-com = yes",
        f"pull-nstxout               = {nstout}",
        f"pull-nstfout               = {nstout}",
        "",
    ]
    return "\n".join(lines)


BASE_MDP = """\
integrator               = md
dt                       = 0.020
nstcomm                  = 100
comm-mode                = Linear

nstxout                  = 0
nstvout                  = 0
nstfout                  = 0
nstlog                   = 50000
nstenergy                = 5000
nstxout-compressed       = 0
compressed-x-precision   = 1000

cutoff-scheme            = Verlet
nstlist                  = 20
ns_type                  = grid
pbc                      = xyz
verlet-buffer-tolerance  = 0.005

coulombtype              = reaction-field
rcoulomb                 = 1.1
epsilon_r                = 15
epsilon_rf               = 0
vdw_type                 = cutoff
vdw-modifier             = Potential-shift-verlet
rvdw                     = 1.1

tcoupl                   = v-rescale
tau_t                    = 1.0 1.0
tc-grps                  = solute solvent
ref_t                    = 303 303

Pcoupl                   = C-rescale
Pcoupltype               = isotropic
tau_p                    = 3.0
compressibility          = 3e-4
ref_p                    = 1.0
refcoord-scaling         = com

gen_vel                  = no
gen_temp                 = 303
gen_seed                 = -1

constraints              = none
constraint_algorithm     = Lincs
continuation             = yes
lincs_order              = 8
lincs_iter               = 2
lincs_warnangle          = 30
"""


def write_mdp(path, nsteps, masses, init_nm, rate, k, nstout, gen_vel=False, nstxout_compressed=None,
              lateral_cage=True, cage_radius_nm=0.5, cage_k=1000.0, pull_vec_z=1):
    text = BASE_MDP
    if gen_vel:
        text = text.replace("gen_vel                  = no\ngen_temp                 = 303\ngen_seed                 = -1",
                             "gen_vel                  = yes\ngen_temp                 = 303\ngen_seed                 = -1")
        text = text.replace("continuation             = yes", "continuation             = no")
    if nstxout_compressed is not None:
        text = text.replace("nstxout-compressed       = 0", f"nstxout-compressed       = {nstxout_compressed}")
    text += f"\nnsteps                   = {nsteps}\n"
    text += pull_block(masses, init_nm, rate, k, nstout,
                        lateral_cage=lateral_cage, cage_radius_nm=cage_radius_nm, cage_k=cage_k,
                        pull_vec_z=pull_vec_z)
    path.write_text(text)


def stage_dir_files(ff, out_dir):
    """Copy this force field's itp set + shared index.ndx into out_dir,
    renaming the position-restrained topology include to a fixed name
    (topol.top's own #include line stays force-field-agnostic)."""
    cfg = FF_CONFIG[ff]
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(BUILD / "index.ndx", out_dir / "index.ndx")
    for fname in cfg["itp_files"]:
        src = cfg["nonbonded_override"] if (cfg["nonbonded_override"] and fname == cfg["itp_files"][0]) else (TUBE_TGT / fname)
        shutil.copyfile(src, out_dir / fname)
    n_water = int((BUILD / "tube_solv.gro").read_text().splitlines()[1]) - 576
    include_names = cfg["itp_files"]
    top_text = "\n".join(f'#include "{n}"' for n in include_names) + (
        "\n\n[ system ]\nFF synthetic nanotube, Phase 11 crystal-growth PMF, "
        f"force field {ff}\n\n[ molecules ]\nFF_pull 1\nFF_restrained 71\nW {n_water}\n"
    )
    (out_dir / "topol.top").write_text(top_text)


def centres(r_min, r_max, spacing, r_mid=None, n_outer=None):
    """Phase 14 (S20.3 step 2): the extended box needs r_max well past
    Phase 11's original 2.50 nm to clear >= 3 nm from any tube bead (G14),
    but the physics that actually distinguishes "stayed on site" from "slid
    off" lives in the near-site region, which the original 0.05 nm spacing
    already resolved well. Rather than coarsen that spacing to reach the new
    r_max, or add windows beyond the plan's specified count, split the range
    in two: uniform `spacing` from r_min to r_mid (unchanged resolution),
    then n_outer evenly-spaced windows from r_mid to r_max (coarser, since
    this region only needs to establish a plateau, not resolve structure).
    r_mid/n_outer default to None, which reproduces the original single-
    segment behaviour byte-for-byte (used by the regression test in
    checks/check_identifiability_tube.py, which reads real Phase-11
    windows)."""
    out, r = [], r_min
    while r <= (r_mid if r_mid is not None else r_max) + 1e-9:
        out.append(round(r, 4))
        r += spacing
    if r_mid is not None:
        assert n_outer and n_outer > 0
        outer_spacing = (r_max - r_mid) / n_outer
        for i in range(1, n_outer + 1):
            out.append(round(r_mid + i * outer_spacing, 4))
    return out


def window_name(c):
    return f"w{c:.2f}".replace(".", "p")


def stage_steer(args):
    """Runs ONCE, under stock M3 (the base build's own force field) -- the
    resulting coordinates are force-field-agnostic and shared by every
    subsequent `windows` stage regardless of --ff (Phase A.1 step 5)."""
    st = TUBE_TGT / args.phase_dir / ("steer" + args.tag)
    stage_dir_files("stockm3", st)
    span = args.r_max - args.r_min
    ps = span / args.pull_rate
    nsteps = int(round(ps / 0.020))
    print(f"[steer] {args.r_min} -> {args.r_max} nm at {args.pull_rate} nm/ps "
          f"= {ps:.0f} ps = {nsteps} steps", flush=True)
    write_mdp(st / "steer.mdp", nsteps=nsteps, masses=FF_CONFIG["stockm3"]["masses"],
              init_nm=args.r_min, rate=args.pull_rate, k=args.k, nstout=100,
              gen_vel=True, nstxout_compressed=100,
              lateral_cage=args.lateral_cage, cage_radius_nm=args.cage_radius, cage_k=args.cage_k,
              pull_vec_z=args.pull_vec_z)
    run([args.gmx, "grompp", "-f", "steer.mdp", "-c", BUILD / "eq.gro", "-r", BUILD / "eq.gro",
         "-p", "topol.top", "-n", "index.ndx", "-o", "steer.tpr", "-maxwarn", "5"],
        cwd=st, log=st / "grompp.log")
    run(mdrun_cmd(args.gmx, "steer", args.ntomp_setup, gpu_id=args.gpu_id), cwd=st, log=st / "mdrun.log")
    return st


EM_MDP = """\
integrator               = steep
tinit                    = 0.0
dt                       = 0.025
nsteps                   = 20000
nstcomm                  = 100
emtol                    = 2000

nstxout                  = 0
nstvout                  = 0
nstfout                  = 0
nstlog                   = 1000
nstenergy                = 1000
nstxout-compressed       = 0

cutoff-scheme            = Verlet
nstlist                  = 10
ns_type                  = grid
pbc                      = xyz
verlet-buffer-tolerance  = 0.005

coulombtype              = reaction-field
rcoulomb                 = 1.1
epsilon_r                = 15
vdw_type                 = cutoff
vdw-modifier             = Potential-shift-verlet
rvdw                     = 1.1

tcoupl                   = no
Pcoupl                   = no

gen_vel                  = no

constraints              = none
constraint_algorithm     = Lincs
lincs_order              = 4
lincs_warnangle          = 30
"""


def em_relax_frame(args, ff, in_gro, w):
    """Brief steepest-descent EM under FF\'s own topology before production.
    Required for m21E: the shared coordinate bank was steered under stock M3
    (Phase A.1 step 5\'s own "build once, hand the same coordinates to every
    force field"), and Martini 2.1\'s bead sizes/bonded terms differ enough
    from Martini 3\'s that several close-range windows (0.45-0.70 nm) blew up
    -- LINCS failures escalating to a segfault, confirmed in
    windows/m21E/w0p45/mdrun.log and w0p70/mdrun.log -- when fed straight into
    production without first letting THIS force field relax the clash. Not
    needed for stockm3 (the coordinates\' own force field) or optm3 (identical
    bonded terms/masses to stockm3, epsilon-only change, empirically
    confirmed: all 44 stockm3/optm3 windows ran clean without this step)."""
    (w / "em_pre.mdp").write_text(EM_MDP)
    run([args.gmx, "grompp", "-f", "em_pre.mdp", "-c", in_gro, "-r", in_gro,
         "-p", "topol.top", "-n", "index.ndx", "-o", "em_pre.tpr", "-maxwarn", "5"],
        cwd=w, log=w / "grompp_em_pre.log")
    run(mdrun_cmd(args.gmx, "em_pre", args.ntomp_window), cwd=w, log=w / "mdrun_em_pre.log")
    return w / "em_pre.gro"


def stage_windows(args, ff, steer_dir):
    import numpy as np
    pullx = steer_dir / "steer_pullx.xvg"
    rows = []
    for line in pullx.read_text().splitlines():
        if line.startswith(("#", "@")):
            continue
        parts = line.split()
        if len(parts) >= 2:
            rows.append((float(parts[0]), float(parts[1])))
    times = np.array([r[0] for r in rows])
    dists = np.array([r[1] for r in rows])
    print(f"[windows] {ff}: steered pullx covers {dists.min():.3f}-{dists.max():.3f} nm over {len(rows)} records", flush=True)

    wdir = TUBE_TGT / args.phase_dir / ("windows" + args.tag) / ff
    wdir.mkdir(parents=True, exist_ok=True)
    chosen = [(c, times[int(np.argmin(np.abs(dists - c)))], dists[int(np.argmin(np.abs(dists - c)))])
              for c in centres(args.r_min, args.r_max, args.spacing, r_mid=args.r_mid, n_outer=args.n_outer)]

    conf_dir = TUBE_TGT / args.phase_dir / ("windows" + args.tag) / "_frames"
    conf_dir.mkdir(parents=True, exist_ok=True)
    for c, t, d in chosen:
        gro = conf_dir / f"{window_name(c)}.gro"
        if not gro.exists():
            run([args.gmx, "trjconv", "-s", steer_dir / "steer.tpr", "-f", steer_dir / "steer.xtc",
                 "-o", gro, "-dump", f"{t:.3f}"], cwd=conf_dir, log=conf_dir / "trjconv.log", stdin="0\n")
        print(f"[windows] {ff}: centre {c:.2f} nm <- t={t:.0f} ps (actual {d:.3f} nm)", flush=True)

    for c, t, d in chosen:
        w = wdir / window_name(c)
        stage_dir_files(ff, w)
        start_gro = conf_dir / f"{window_name(c)}.gro"
        if ff not in ("stockm3", "optm3"):
            # Relax this force field's own clashes before production -- see
            # em_relax_frame's own docstring for why (m21E-specific blow-ups
            # found live: w0p45/w0p50/w0p55 exit -11, w0p70 LINCS failure).
            start_gro = em_relax_frame(args, ff, start_gro, w)
        write_mdp(w / "umb.mdp", nsteps=args.prod_steps, masses=FF_CONFIG[ff]["masses"],
                  init_nm=c, rate=0.0, k=args.k, nstout=args.pull_nstout, gen_vel=True,
                  nstxout_compressed=args.pull_nstout,
                  lateral_cage=args.lateral_cage, cage_radius_nm=args.cage_radius, cage_k=args.cage_k,
                  pull_vec_z=args.pull_vec_z)
        run([args.gmx, "grompp", "-f", "umb.mdp", "-c", start_gro,
             "-r", start_gro, "-p", "topol.top", "-n", "index.ndx",
             "-o", "umb.tpr", "-maxwarn", "5"], cwd=w, log=w / "grompp.log")
    return wdir, [window_name(c) for c, _, _ in chosen]


def stage_run(args, wdir, names):
    pending = [n for n in names if not (wdir / n / "umb.gro").exists()]
    print(f"[run] {len(pending)}/{len(names)} windows to run, {args.concurrency} at a time", flush=True)
    running = []
    while pending or running:
        while pending and len(running) < args.concurrency:
            n = pending.pop(0)
            w = wdir / n
            log = open(w / "mdrun.log", "ab")
            cmd = mdrun_cmd(args.gmx, "umb", args.ntomp_window)
            print(f"[run] start {w}", flush=True)
            running.append((n, subprocess.Popen([str(c) for c in cmd], cwd=w, stdout=log, stderr=subprocess.STDOUT), log))
        time.sleep(10)
        still = []
        for n, proc, log in running:
            rc = proc.poll()
            if rc is None:
                still.append((n, proc, log))
            else:
                log.close()
                print(f"[run] {'!! FAILED' if rc != 0 else 'done'} {n} (exit {rc})", flush=True)
        running = still
    print("[run] all windows finished", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ff", choices=list(FF_CONFIG), help="required for windows/run")
    p.add_argument("--r-min", type=float, default=0.35)
    p.add_argument("--r-max", type=float, default=2.50)
    p.add_argument("--spacing", type=float, default=0.05)
    p.add_argument("--r-mid", type=float, default=None,
                    help="Phase 14: switch to --n-outer evenly-spaced windows beyond this "
                    "point, instead of continuing at --spacing all the way to --r-max. "
                    "See centres()'s docstring. Default None reproduces Phase 11's "
                    "original uniform-spacing behaviour.")
    p.add_argument("--n-outer", type=int, default=None,
                    help="Phase 14: number of windows in the coarser outer segment "
                    "(r_mid, r_max]. Required if --r-mid is set.")
    p.add_argument("--k", type=float, default=1000.0)
    p.add_argument("--pull-rate", type=float, default=0.0005)
    p.add_argument("--prod-steps", type=int, default=1_250_000, help="20 fs steps (1.25M = 25 ns)")
    p.add_argument("--pull-nstout", type=int, default=1000, help="20 ps stride, matches sample_every=1000")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--ntomp-setup", type=int, default=8)
    p.add_argument("--ntomp-window", type=int, default=1)
    p.add_argument("--gpu-id", type=int, default=None)
    p.add_argument("--stages", default="steer,windows,run")
    p.add_argument("--gmx", default="/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi")
    p.add_argument("--tag", default="", help="Phase 14: suffix for build/steer/windows dir "
                    "names (e.g. 'v2'), so the rebuilt box never overwrites Phase 11's "
                    "original (still needed for the S20.4 no-new-simulation diagnostics). "
                    "Empty (default) reproduces the original Phase 11 paths.")
    p.add_argument("--phase-dir", default="phase14_v3_valid", help="phase directory under "
                    "TUBE_TGT holding steer/ and windows/ (PHASE_MAP.md). Default is the "
                    "current valid generation; use 'phase11_v1_invalid' or "
                    "'phase14_v2_wrongpulldir' to reach the superseded ones.")
    p.add_argument("--build-dir-name", default="phase14_build", help="name of the build "
                    "subdirectory under TUBE_TGT to read eq.gro from. Default is the corrected "
                    "box shared by Phase 14 v2 and v3; 'phase11_v1_invalid/build' is the "
                    "original. Independent of --phase-dir so the build source and the "
                    "steer/windows destination can be set separately.")
    p.add_argument("--lateral-cage", dest="lateral_cage", action="store_true", default=True,
                    help="Phase 14 Design A (default): add the second, flat-bottom lateral "
                    "pull coordinate. See pull_block()'s docstring.")
    p.add_argument("--no-lateral-cage", dest="lateral_cage", action="store_false",
                    help="reproduce Phase 11's original single-coordinate pull block "
                    "byte-for-byte (regression-test use only).")
    p.add_argument("--cage-radius", type=float, default=0.5,
                    help="nm, flat-bottom radius for the lateral cage (plan_FF_PMF.md S20.3)")
    p.add_argument("--cage-k", type=float, default=1000.0,
                    help="kJ/mol/nm^2, flat-bottom force constant for the lateral cage")
    p.add_argument("--pull-vec-z", type=int, default=1, choices=[1, -1],
                    help="Phase 14 second fix (important.md Q47): pull-coord1-vec's z component. "
                    "Default 1 reproduces Phase 11's and the first Phase 14 attempt's original, "
                    "wrong-direction behaviour byte-for-byte (puller pulled INTO the lattice). "
                    "-1 flips it so a positive target separation means the puller moves further "
                    "above the reference, into the water buffer built there -- the physically "
                    "correct direction, confirmed against both build JSONs' own z-coordinates.")
    args = p.parse_args()

    global BUILD
    BUILD = TUBE_TGT / args.build_dir_name

    stages = set(s.strip() for s in args.stages.split(","))

    if "steer" in stages:
        steer_dir = stage_steer(args)
    else:
        steer_dir = TUBE_TGT / args.phase_dir / ("steer" + args.tag)

    if "windows" in stages or "run" in stages:
        assert args.ff, "--ff is required for windows/run stages"
        if "windows" in stages:
            wdir, names = stage_windows(args, args.ff, steer_dir)
        else:
            wdir = TUBE_TGT / args.phase_dir / ("windows" + args.tag) / args.ff
            names = [window_name(c) for c in centres(args.r_min, args.r_max, args.spacing, r_mid=args.r_mid, n_outer=args.n_outer)]
        if "run" in stages:
            stage_run(args, wdir, names)


if __name__ == "__main__":
    main()

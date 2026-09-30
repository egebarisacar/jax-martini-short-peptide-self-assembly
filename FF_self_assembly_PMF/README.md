# `FF_self_assembly_PMF/` — the free-energy-curve fork

> Created **2026-08-09** as the dimer-only fork, per [plan_FF_PMF.md](../plan_FF_PMF.md) (planned
> with Opus 2026-08-08, implemented with Sonnet, R1.1). **Renamed from `FF_self_assembly_dimer_PMF`
> on 2026-08-16** once it grew a second (80-mer monomer-detachment) and third (tube crystal-growth)
> free-energy profile, and once its trainable space grew a second, 9-group scheme alongside the
> original — see "The nine-group split scheme" section below. Design authority: the plan itself
> (Part One = Phases 1-12, Part Two = Phases 13-14), plus
> [FINDINGS-2026-08-08-dimer-pmf-preflight.md](../before_the_optimizer/fork_design_checks/FINDINGS-2026-08-08-dimer-pmf-preflight.md),
> [PMF_prework/written_record/RESULTS.md](../PMF_prework/written_record/RESULTS.md) (Task A, Task R),
> [FINDINGS-2026-08-01-m21-vs-m3-reachability.md](../PMF_prework/FINDINGS-2026-08-01-m21-vs-m3-reachability.md).
> See the repo-root [context.md](../context.md) and [important.md](../important.md) for how this
> fork fits the thesis as a whole. The sections below describing the original dimer-only fork are
> historical record, kept accurate for 2026-08-09; nothing in them was rewritten to match what came
> later — that is what this note and the two new sections after it are for.

## Output layout, run naming, and where things live (rewritten 2026-08-26)

Every training writes to `output/dimer_only/<shape>/<run-name>/` (loss = dimer PMF curve alone) or
`output/dimer_80mer/<shape>/<run-name>/` (loss also includes the 80-mer detachment curve), where
`<shape>` names the 80-molecule target the loss was trained against. ⚑ It exists only under
`dimer_80mer/`; `dimer_only/` is flat, because that name already says the loss carries no
80-molecule curve —
`carved_droplet` for the droplet carved from an assembled Martini 2.1-E tube, and `sphere`,
`vesicle`, `bidisc`, `torus` or `combined` for the four-shape campaign. That extra level was added
2026-09-11. Rule R4.3c in
`../rules.md`. Run names follow `<systems>-<parameters>-<iterations>[-qualifier]-<optimizer>` (rule
R4.3b, rewritten the same day — see `../PHASE_MAP.md` for the full old→new rename table and every
special case). Inside each run: `log/` (metadata + time series), `obj/` (checkpoints),
`ref_traj/iter<N>/` (the reference frames each iteration reweighted), `analysis/overview/`
(cross-iteration tables/figures; every contact-share figure, CSV and provenance file in its
`contact_share/` subfolder since 2026-09-13), `analysis/iterations/iter<N>/` (per-iteration analyses — moved out
of flat `analysis/iter<N>/` 2026-08-24, see `update.md` cont. 8/10), and `test/` where a run has a
held-out 800-FF test.

**`output/prework_and_smoke_test/`** holds everything that is *not* a training — smoke tests,
estimator checks, one-off diagnostics, and a training's own held-out smoke test if it has one. It
keeps items under their original name (the naming rewrite above applies to trainings only). A
training's own `analysis/`, `log/`, `obj/`, `ref_traj/` never move here even if the training itself
is short-lived — those four subfolders always stay inside the training's own run directory.
**`output/all_simulations_figures/`** holds every analysis that compares *across* multiple trainings
or their held-out tests — anything cross-run goes here, never in `prework_and_smoke_test/`.

> **⭐ WHICH HELD-OUT TESTS A CROSS-RUN FIGURE READS** (user's decision, 2026-09-07). One row per
> training, averaged over **`test_seed1`, `test_seed2` and `test_seed3` only**. `test/` is excluded
> from the rows and from the averages alike, because its `gen_seed` is `-1`: GROMACS draws it from
> the clock and records it nowhere, so a mean containing it could never be reproduced. The rule is
> defined once, in `analyses/nb_params_table_all_runs.py` (`SEED_TESTS`, `seed_test_dirs()`,
> `mean_sd()`), which every generator imports as `drv`. A run row prints `mean ± sd` over n = 3; a
> reference force field is one simulation and prints a single number. The descriptor tables count
> the verdict rather than averaging it — `k/3 pass`, amber where the seeds disagree.
>
> ⚠ **`RUN_ORDER` in that same file is hand-maintained, and `discover_runs()` raises
> `AssertionError` when a training on disk is missing from it.** Add one line there when a training
> finishes, or none of the twelve generators will run. See `markdowns/PHASE_MAP.md`.
`output/sixff_panel_800mol/` (the six-force-field reference panel: stock Martini 3, Martini 2.1-E,
Martini 2.1-C, and the three published tube-forming bead swaps) and `all_simulations_figures/`
itself are neither trainings nor diagnostics and are not part of either split.

## What this fork changes

Base: a verbatim copy of `FF_self_assembly_AP_TFI/`, with the morphology/descriptor/AP layer
deleted (§7.1 of the plan). Same DiffTRe engine, same grouped-LJ-ε trainable-parameter mechanism,
same `N_eff`-triggered resample loop, same Ray fan-out, same run-directory layout (see "Output
layout, run naming, and where things live" above). **The reference simulation, the observable and the loss all
change**: instead of one self-assembly box scored by aggregation propensity, this fork runs **31
umbrella-sampling windows** on the FF–FF geometric-centre distance (0.30 → 1.80 nm, k = 1000 kJ
mol⁻¹ nm⁻², 2 ns discarded + 20 ns production per window at 303 K) and reconstructs the
**association free-energy curve `w(r)`** via differentiable umbrella integration, matching it
against Martini 2.1-E under an identical protocol (**P\***).

The trainable space grows from three ε groups to four: `aromatic_aromatic`, **`aromatic_backbone`**
(new — the group three independent lines of evidence name as missing), `aromatic_water`,
`backbone_water`. **Only two train at launch** (`aromatic_aromatic`, `aromatic_backbone`); both
water groups are frozen at stock Martini 3 (`--freeze-groups`, default
`aromatic_water,backbone_water`) because the dimer PMF alone determines only about one combination
of the four groups (measured: singular values 84.3/4.6/2.7/0.61, preflight §6) and the water ε's
are the experimentally-anchored part of the model.

**Default Martini 3 bead types and parameters throughout — no bead-type screening, ever.** Stock
Martini 3 for FF is `SC4/TC5-Q5` (BB = Q5 ×2, SC1 = SC4, SC2/SC3 = TC5). A published tube-forming set
enters only as a point in ε-multiplier space, used for validation — specifically `SC3/TC3-Q3`, which
keeps every bead **size** (S→S, T→T) and changes only the chemical class, hence is a pure-ε move. ⚠️
It is **not** the paper's best set: `SC4/SC4-Q4` (tube fraction 0.58), `SC3/SC3-Q3` (0.54) and
`SC4/SC5-Q4` (0.42) all rank higher, and all three are S-only (σ 0.340 → 0.410 on the two ring T
beads), so all three are permanently outside an ε-only search space.

## The mathematics, in one paragraph

Inside one umbrella window the bias `B_k(r) = ½k(r−r_k⁰)²` depends on x only through r and not at
all on θ, so it cancels identically in the DiffTRe importance-weight ratio — the existing
reweighting code (`compute_group_base_energies`, `ref_energy_corrections`) is reused verbatim, just
per window. The reweighted per-window mean and variance of r feed **umbrella integration**
(Kästner & Thiel 2005): a closed-form, overlap-free map from per-window moments to a mean-force
curve, integrated (trapezoid) and Jacobian-corrected (`+2k_BT ln r`) into `w(r)`, referenced to a
flat plateau. See [observables/pmf.py](observables/pmf.py) — pure `jnp`, no I/O, transcribed
formula-for-formula from the already-validated numpy version in
[before_the_optimizer/fork_design_checks/analyse_pstar.py](../before_the_optimizer/fork_design_checks/analyse_pstar.py).

The loss is `L(θ) = sqrt(L_pmf + L_drift)`, `L_pmf = Σ_m γ_m · huber_δ((w_θ(r_m) − w_target(r_m)) /
s(r_m))` on a 21-point grid `r ∈ [0.45, 1.45]` at Δ = 0.05 nm, `s(r) = max(σ_bootstrap(r), 1.0
kJ/mol)`, `L_drift = Σ_g λ_g (log s_g)²` (asymmetric: 0.02 on `aromatic_backbone`, 0.20 on
`aromatic_aromatic` — spend the named group first, borrow ring↔ring only when you must).

⚠️ **The loss decides the direction of each step; the update rule decides its size** (2026-08-22).
Adagrad's update is
`Δlog s_g = −lr · g_g / sqrt(0.1 + Σ_t g²_{g,t})`, so a group's gradient magnitude cancels against its
own accumulator and only the sign survives once `|g| >> sqrt(0.1) = 0.316`. Measured across all sixteen
finished runs here: the gradient magnitudes span **1.81× to 36.10×** across the trained groups and the
realised steps span **1.03× to 1.29×**. Replaying each run's own logged gradients through
`optax.adagrad` reproduces its logged trajectory to **≤ 2.4e-10** in log space, so the attribution is
exact. Read that before quoting any individual multiplier as a per-group result.
`--optimizer-type sgd` (added
the same day) is the one rule on the list under which the gradient's own magnitude sets the step;
`dimer_only/dimer-9p-50iter-sgd` (formerly `phase23-dimer-split_5to9p-50iter-sgd`, renamed 2026-08-26) is the control run that uses it.

The intermolecular SC↔BB contact share is computed and logged every iteration
(`compute_contact_share_series`) but carries **weight 0** — measured and rejected as a dimer-stage
loss term (Martini 2.1-E and stock Martini 3 have the same dimer contact composition, 0.2690 vs
0.2712; FINDINGS §7). `--contact-weight` is asserted to stay `0.0`.

## New/changed files

| File | Role |
|---|---|
| `observables/pmf.py` | New. `reweighted_moments`, `local_mean_force`, `integrate_mean_force`, `jacobian_term`, `plateau_reference`, `umbrella_integration_pmf`, `huber`, `pmf_residual`, `drift_loss`, `b22_from_pmf`, `depth_and_position`, `noise_floor`, `fit_tolerance`, plus `normalize_weights`/`effective_sample_size` (moved here from the deleted `observables/self_assembly.py`). |
| `opt_wet_m3.py` | `GROUP_ORDER` → 4 entries (`aromatic_aromatic` renamed from `aromatic_ff_ff`, `aromatic_backbone` new); `compute_group_base_energies`/`build_group_masks` gain the `aromatic_backbone` branch (intermolecular-filtered, mirrors `aromatic_aromatic`); new `compute_pull_coordinate` (geometric-centre r, plan §6.4) and `compute_contact_share_series`; `load_ff_targets` parses a `Dimer`/`Drift`/`Bounds` block instead of `AP`/`Descriptors`/`Morphology`; `setup_ff_sim` loops over windows (the one new nesting level — system→temperature→window), cold-starting every window from the frozen bank every resample (`important.md` Q31 is deliberately overridden here, see plan §6.3); `get_ref_states` flattens window-level grompp/mdrun commands and caps concurrency (`--window-concurrency`); `process_ff_sim` returns per-window moments-ready arrays only (never positions); `loss_fn` reweights per window, runs umbrella integration, computes the Huber residual + drift term; the resample trigger now reads a per-window `N_eff` vector (mean/min rule, plan §7.3 item 7); `--freeze-groups` zeroes gradients (Adagrad accumulator stays at 0); hard bounds `[0.70, 1.60]` are projected after every step. |
| `utils.py` | `fill_template` gains a `pull_block` parameter (substituted before the other keyword replacements, so an embedded `SAMPLE_EVERY` inside the pull block is still caught by the generic pass). |
| `templates/ff_eq.mdp`, `ff_md.mdp` | Rewritten to match protocol P\* exactly (`dt 0.020`, C-rescale, LINCS 8/2, reaction-field ε_r=15/1.1 nm, `nstlist 20`) with a `PULL_BLOCK` placeholder. Verified byte-identical to `PMF_prework/before_the_optimizer/published_bead_swaps/umbrella_windows/stock/windows/w0p60/umb.mdp` on every physics-relevant line — see `checks/check_protocol_equivalence.py`. |
| `build_dimer_target.py` | New. Computes the target curve from `PMF_prework/before_the_optimizer/published_bead_swaps/umbrella_windows/m21E/` (no new simulation) and writes `targets/ff_dimer_303K/reference/pmf_m21E_Pstar.npz`. |
| `targets/ff_dimer_303K/` | New self-contained target: stock-Martini-3 build files + 31-frame frozen starting-structure bank (copied from `PMF_prework/before_the_optimizer/published_bead_swaps/umbrella_windows/stock/`), the target `.npz`, and `ff_dimer_303K.yaml`. |
| `checks/` | New. `check_estimator_exactness.py` (Gate G4), `check_monomer_invariance.py`, `check_identifiability.py` (regression test vs `preflight_identifiability.json`), `check_protocol_equivalence.py` (Gate, Phase 2 step 4). All re-runnable, all pass — see below. |
| `analyses/identifiability_report.py` | New 2026-08-22 (`important.md` Q88.13). What a finished run's answer is actually supported by, **at its own landing point on its own last reference bank** — the sensitivity matrix, how many directions its target resolved, and a per-group interval. Writes `analysis/overview/identifiability.{png,csv,json}`. Traps its own failures and always exits 0. ⛔ **No longer called, 2026-09-30**: `plot_pmf_overview.sh` dropped the invocation (nothing read the JSON/CSV, and the JAX Jacobian/SVD computation over the reference trajectories cost real minutes on every regeneration for a figure that was removed). The script itself is untouched, in case it is wanted again — see `update.md` 2026-09-30. |
| `checks/check_two_profile_identifiability.py` | New 2026-08-22. The sensitivity report `important.md` Q35.8 item 1 asked for and never got: the dimer and 80-mer Jacobians, separately and stacked, built from a run's own `ref_traj/iter<N>/`. `--split-half` is a noise control. |
| `checks/check_group_profile.py` | New 2026-08-22. Pins one group across the search box and re-fits the other eight, holding the smallest per-window `N_eff/N` above a floor so no point is bought with a collapsed weight set. |
| `checks/check_update_rule_alternatives.py` | New 2026-08-22. What a different update rule returns on identical data: adagrad, Adam, RMSProp, plain gradient descent and Levenberg-Marquardt, same loss, same frozen bank, same step count, same bounds. |
| `analyses/analysis_pmf.sh`, `plot_pmf_overview.sh`, `plot_pmf_iteration.py` | New, replacing the deleted `analysis_sasa.sh`/`analysis_rdf.sh`/`analysis_gradients.sh`/descriptor-subparameter scripts. Parse the run's `log/` files and plot loss/N_eff, group-scale trajectories, depth vs the [5.50, 7.24] success band, the latest `w(r)` curve, and window overlap. **Reference/target overlays (added 2026-08-13, applies to every run automatically):** `pmf_depth_band_<System>.png` (pre-existing) draws the dimer success band or, for any other system, `target_depth = max(-w_target)` plus the `gmx_wham_depth_kJ` cross-check band, both from that system's own YAML `external_context`. `mean_force_<System>.png` now also draws `-d(w_target)/dr` (central difference over the target's own `r_fit` grid) as a dashed reference curve, restricted to the fit range — the correct apples-to-apples comparison for the pre-integration raw signal `k(r0-<r>)`, even though the target npz has no per-window moments to reconstruct that raw signal exactly. `contact_share_<System>.png` and `contact_and_b22_FFdimer.png`'s left panel draw the Martini-2.1-E / stock-Martini-3 contact-share reference lines from `external_context.contact_share_m21e`/`contact_share_stockm3` (dimer: 0.2690/0.2712, measured directly at the dimer level, FINDINGS-2026-08-08 §7; 80mer: 0.1926/0.1461, measured on a restrained 80-mer at matched architecture — an approximate cross-check, not this system's own protocol, PMF_prework/written_record/RESULTS.md Task D4). `contact_and_b22_FFdimer.png`'s right panel draws `target B22`, computed by a plain-numpy transcription of `observables/pmf.py::b22_from_pmf` applied to the target curve (`b22_from_target`, kept jax-free per this script's bare-import-isolation convention). All of it is `external_context`/target-npz-derived only — nothing here enters the loss, matching the pre-existing convention for every other reference overlay in this file. |
| `build_80mer_target.py` | New (Phase 8). Sibling of `build_dimer_target.py`: computes the monomer-detachment target curve from `PMF_prework/binding_free_energy/monomer_detachment_umbrella/carved_droplet_restrained/martini21E/` and writes `targets/ff_80mer_303K/reference/pmf_m21E_r.npz`. |
| `targets/ff_80mer_303K/`, `targets/phase8/` | New (Phase 8). The 80-mer target (stock-M3 build files + 24-frame frozen bank, copied from `windows_martini3_restrained/`, plus `ff_80mer_303K.yaml`); `targets/phase8/` holds two thin YAMLs (`template_dir` pointing back at `ff_dimer_303K/`/`ff_80mer_303K/`) so `--targets-dir targets/phase8` loads exactly those two systems without the glob also picking up the other dimer-variant targets under `targets/`. |
| `opt_wet_m3.py` (Phase 8 additions) | `build_pull_block()`, the `Dimer` dict in `load_ff_targets()`, and `compute_pull_coordinate()` all gained optional system-configurable pull-group parameters (names, weights via `expand_pull_weights()`, pbcatom, extra mdp lines, and — the one real bug — the molecule-count split for the reaction coordinate itself). All default to the dimer's exact prior hardcoded values; grompp calls also gained an always-passed `-r` flag (GROMACS 2018+ requires it whenever any `[ position_restraints ]` block exists, harmless no-op otherwise). Full detail, including the two bugs smoke-testing caught: `code_changes.md` 2026-08-10 (night, Phase 8 prep). |
| `checks/check_protocol_equivalence_80mer.py` | New (Phase 8). Sibling of `check_protocol_equivalence.py`: diffs a generated `md.mdp` against `windows_martini3_restrained/windows/w2p70/umb.mdp`. **0 mismatches.** |

**Deleted** (per plan §7.1): `descriptor_metrics.py`, `morphology_metrics.py`, `descriptors_vendor/`,
`observables/shape.py`, `observables/self_assembly.py` (superseded by `pmf.py`, see the resolved
plan inconsistency below), `build_synthtube.py`/`build_perfecttube.py`/`build_realistic_tfi.py`/
`extract_realmd_tube.py`/`make_xtc.py`/`build_step0_target.py`, `targets/` (rebuilt fresh),
`data/ff_monomer/`, and the AP/descriptor-specific `analyses/*.sh`.

**A plan inconsistency, resolved.** Plan §7.1's "keep" list names `observables/self_assembly.py`
alongside the genuinely-unused lipid-era observables (`bonded_distributions.py`, `structural.py`,
`tm.py`, `wasserstein.py`) with the parenthetical "unused but inherited by every fork". That
parenthetical does not actually describe `self_assembly.py` — it is the FF-era AP module, not a
lipid leftover, and AP is exactly what this fork removes. Plan §7.2's file table is explicit and
gives a reason: "`observables/self_assembly.py` | deleted | AP is gone (keep
`normalize_weights`/`effective_sample_size` — move them into `pmf.py`)". Followed §7.2 as the more
specific, reasoned instruction.

## The three infrastructure fixes carried over from `FF_self_assembly_AP_TFI`

Verified present after the copy (plan §7.1 requires this, since these are the reason AP_TFI and not
the leaner `FF_self_assembly/` was the base):

1. Bare-import bootstrap (`sys.path.insert(0, ...)`, `import utils`) — Q32.
2. `-ntmpi 1` added only for non-`gmx_mpi` binaries — Q33 #1.
3. `_run_mdrun_tolerant()` applied to **both** eq and prod mdrun — Q21, Q33 #2.

## A fourth fix, found here: GPU contention with `--ray-num-gpus 0`

Not present in the AP forks (they train on one box per system, never many small concurrent windows).
GROMACS auto-detects and offloads short-range nonbonded to any visible GPU **regardless of what Ray
allocated to the task** — measured directly: 32 concurrent windows all queued on GPU 0, most stalled
at <13% CPU, while GPUs 1–3 sat idle. `execute_commands` now appends `-nb cpu -ntomp
{ray_num_cpus}` to every mdrun call whenever `--ray-num-gpus 0` (the CPU-bound default this fork
uses throughout, plan §8.3: "31 CPU windows beat 1 GPU window"). Confirmed to also be simply
faster for a ~1000-bead system: a single window's 20 000-step eq stage measured 2.6 s CPU-only vs
32 s under default GPU auto-offload (kernel-launch overhead dominates real compute at this scale).

## A fifth fix, found here: the `mpirun -n 1` launcher (⚠ Phase 4b.1, ~1000× slowdown)

**Never launch concurrent windows with bare `mpirun -n 1`.** Open MPI pins every independent
`mpirun -n 1` invocation to the same core by default, so with 31 windows running at once (this
fork's defining structure) they all fight over one or two cores while the rest of the machine sits
idle — measured: an identical `eq.tpr` took 277 s inside the optimizer vs 0.26 s run alone. The
older forks never hit this because they only ever run one simulation at a time. Fixed: `opt_wet_m3.py`
now calls `gmx_mpi` directly with `-pin off` (module constant `MDRUN_USE_MPIRUN_WRAPPER = False`),
matching the already-validated `PMF_prework/binding_free_energy/two_molecule_umbrella/run_dimer_pmf.py::mdrun_cmd`.
Verified physics-identical (same compiled `.tpr`, byte-identical output through both launchers) and
measured ≈38× faster end to end (one resample round: 1166 s → 30.5 s). Full detail and numbers:
`code_changes.md` 2026-08-09 (night), `report.pdf` §10.4. **If this file is ever edited to reintroduce
a bare `mpirun -n 1` ahead of a concurrent-window launch, that is the regression to look for first.**

## A sixth fix, found 2026-08-20: `mdrun -pin on` without `-pinoffset` (177× slowdown)

**Never launch `gmx_mpi mdrun -pin on` without also giving it a `-pinoffset`.** GROMACS always begins
pinning at logical CPU 0. Two jobs launched with `-ntomp 16 -pin on` therefore take the same sixteen
cores, whichever GPU each was given. Their OpenMP compute threads busy-wait at every barrier, so the
two jobs do not share the cores gracefully. They collapse.

Measured 2026-08-20 on this machine, with two identical 400-molecule reaction-field runs
(`before_the_optimizer/fork_design_checks/gpu_bench2/ff400/ff400.tpr`, 39 863 beads, removed 2026-08-24 as regenerable raw
scratch once its numbers were transcribed here), `-ntomp 8`, one on physical GPU 2 and one on physical
GPU 3:

| configuration | job A (steps/s) | job B (steps/s) | GPU 2 / GPU 3 utilization |
|---|---|---|---|
| one job alone | 2351.1 | — | 68 % |
| both pinned to the same 8 cores | **13.3** | **13.3** | **0 % / 0 %** |
| each given its own `-pinoffset` | 2366.6 | 2340.0 | 68 % / 68 % |
| both with `-pin off`, sharing 16 cores | 2230.0 | 2228.3 | 64 % / 65 % |

Both GPUs read 0 % utilization during the collapse, which is why four earlier investigations looked
at the GPUs and found nothing. The bottleneck is the CPU cores.

**The fix used here: drop `-pin on`.** `opt_wet_m3.py` already calls `gmx_mpi mdrun -pin off`, which
is why 26 concurrent window processes ran together without trouble on 2026-08-17 while two pinned
held-out tests collapsed each other. Dropping the flag costs at most 4 % on a single job, measured on
the same system. If pinning is wanted for speed, every concurrent job needs its own `-pinoffset`, and
the offsets must be checked with `taskset -pc` against the compute threads. Most of an `mdrun`
process's threads are CUDA and MPI helpers carrying the full `0-63` mask; only the `-ntomp` compute
threads carry a single-CPU mask, and reading the helper threads by mistake is what hid this bug.

`-pin inherit` is not available on this build. GROMACS 2025.3 accepts only `auto`, `on` and `off`.

Full record, including the reproduction script and the reason the all-atom Particle-Mesh-Ewald runs
never showed the problem: `important.md` Q56, `update.md` 2026-08-20 (cont. 3).

**Still carrying `-pin on` with no offset:** every `output/*/test/run_test.sh` (13 copies), and outside
this fork
`test/realistic{1200,1600}_defaultMartini3/run_segments.sh` and
`FF_self_assembly_AP_TFI/build_step0_target.py`.

## Validation gates run this session

| Gate | Result |
|---|---|
| **G4 — estimator, offline** (Phase 1, blocking) | Exactness vs `pstar_results.json["m21E"]["w"]`: **0.0 kJ/mol** max diff (bit-identical transcription). Cross-check vs the campaign's independent `gmx wham` profile (different protocol, Task A): rms **0.451**, max **0.757** kJ/mol (< 1.0 gate). **PASS.** `checks/check_estimator_exactness.py`. |
| Isolated-monomer invariance (Phase 1 item 4) | All four group energies exactly 0.0 for an isolated monomer (the `[exclusions]` block + intermolecular filter combine correctly). **PASS.** `checks/check_monomer_invariance.py`. |
| Identifiability regression (Phase 1 item 5) | Fork's own machinery (autodiff, not finite-difference) on the 39-window Martini-3 dataset: σ₁ within **1.8%** of `preflight_identifiability.json`, correlation matrix within **0.005**, same qualitative "~1 determined combination" conclusion (ratio σᵢ/σ₁ > 0.1 for exactly 1 mode, both). **PASS.** `checks/check_identifiability.py`. |
| Target sanity (Phase 2 step 3, blocking) | Depth **7.242 kJ/mol** at 0.600 nm, reproduces `pstar_results.json` to <0.02 kJ/mol, inside the pre-registered [6.0, 8.5] bracket. **PASS.** `build_dimer_target.py`. |
| **Protocol equivalence** (Phase 2 step 4, blocking) | Generated window w0p60's `md.mdp` via the fork's own template machinery; diffed against `PMF_prework/before_the_optimizer/published_bead_swaps/umbrella_windows/stock/windows/w0p60/umb.mdp`. **0 mismatches** on every physics-relevant line (dt, Pcoupl, tcoupl, ref_t, rcoulomb, epsilon_r/rf, vdw-modifier, coulombtype, lincs, all pull-* settings). Only `nsteps`/`nstxout-compressed`/`gen_vel`/`gen_seed` differ, exactly as the plan permits. **PASS.** `checks/check_protocol_equivalence.py`. |
| Phase 4 — smoke test | 2 iterations, real GROMACS, `--n-steps-per-sim 2000` (reduced for speed). Runs clean end to end, both losses finite, one resample exercised (`max_approx_iters`), all 11 Phase-4b.3 figures + `iteration_summary.csv` written automatically. `w(r)` shape/depth vary run-to-run at this drastically shortened window length (`gen_seed=-1`, fresh random velocities every grompp call, 40 ps is far too short to average that out) — not yet the quantitative stock-M3-vs-2.1-E residual check, which needs Phase 5's full 20 ns/window length. **PASS** (plumbing), quantitative physics check deferred to Phase 5. |
| Phase 4b — launcher fix + concurrency defaults + analysis layer (blocking, before Phase 5) | See "A fifth fix" above and `code_changes.md`. Resample wall time 1166 s → 30.5 s (≈38×); `w0p40`/`w1p80` mdrun performance 1.04× apart (was ~100×); byte-identical output on a fixed-seed `.tpr` through both launchers (physics unaffected). **PASS.** |
| Phase 5 — estimator agreement, full length (31 windows, 20 ns, stock M3) | Gate 6 (in-loop UI vs `gmx wham`+`refine_pmf.py`): max **0.329**, RMS **0.125 kJ/mol** over [0.45,1.45] (< 0.5 gate). Depth **0.6748 kJ/mol** at r*=0.95 nm, inside 0.58±0.14. Window widths 0.047–0.053 nm (theory 0.050), continuous overlap. **PASS** on all three. `output/phase5-dimer-estimator-check-stockM3/`. |
| Phase 5c(1) — within-window drift | 4×5 ns blocks, weighted-LS trend z-score per window. Max\|z\| = **2.149** (w0p55), < 3σ gate. **PASS.** `analyses/phase5c_drift_check.py`. |
| Phase 5c(2) — forward vs reverse bank (hysteresis) | ⚑ **DOES NOT CLEANLY PASS.** Forward depth 0.6748 kJ/mol @ 0.95 nm vs reverse 0.6152 kJ/mol @ 1.00 nm. 1/21 fit-grid points exceeds `s(r)=1.0 kJ/mol` (r=0.45 nm, Δ=1.06); disagreement structured, concentrated in the repulsive wall (0.45–0.75 nm, 75–106% of budget) vs well/plateau (0.80–1.45 nm, 0–29%). One run each direction, no replicates. See `update.md` 2026-08-10 (later). |
| Phase 5c(3) — length doubling (5 windows, 40 ns) | Mean force unchanged from 20 ns everywhere, worst \|z\| = **1.098**. **PASS.** `output/phase5c-dimer-length-doubling-40ns/`. |
| Phase 5c(4) — correlation time / independent samples | pymbar on Phase 5's own pullx: g = 1.00–1.33/window (mean 1.13); run-length/τ_decorr = 750–1000/window (mean **891**), matching the plan's "≈1000" prediction. `analyses/phase5c_correlation_check.py`. |
| Phase 5b(1) — Route-A loss point | Depth **1.1996 kJ/mol** at r*=0.85 nm, loss **2.5036**, at (aromatic_aromatic 1.000, aromatic_backbone 1.390). Still short of [5.50,7.24] even at the literature point — informational, consistent with §5.1b. `output/phase5b-dimer-routeA-1iter/`. |
| Phase 5b(2) — `.mdp` deviation check | Papers' settings (dt 0.025, Berendsen, lincs 4/1): **1.24 ± 0.94 kJ/mol**. Fork's own (dt 0.020, C-rescale, lincs 8/2): **1.00 ± 0.80 kJ/mol**. Δ=0.24 kJ/mol, well inside the 1 kJ/mol threshold. **Deviation confirmed harmless; default unchanged.** `analyses/phase5b_mdp_deviation_check.py`. |
| **Phase 6 — the real 2-FF optimization** (200 iter, adagrad, lr=0.02, `startA`) | 200/200 iterations, 9445 s (2h37m), 25 resamples. Landed at (aromatic_aromatic 1.4262, aromatic_backbone 1.3797), depth **6.5911 kJ/mol** at r*=0.60 nm — **inside [5.50,7.24]**, close to §8.6's predicted ≈6.5. Full-curve fit (`pmf_evolution.png`) tracks the 2.1-E target closely across [0.45,1.45] from iter ≈66 on. Strict success (10 consecutive clean-residual iterations): **not met** — only iter 199 cleared all 21 fit points, 195–198 each had 1 point fractionally over `s(r)`. `aromatic_aromatic>1.30` flag fired at iter 39 (§8.6 predicted this). No bound ever pinned. **Still oscillating at iter 200** (period ≈45–50 iter, landing region measurably off the pure-reweighting scan's optimum (1.402,1.558) though inside the same valley) — plan's own guidance says `--continue-opt` is the natural next step, not yet done. G8: `N_eff` genuinely moves (real reweighting) but never itself triggers a resample — `max_approx_iters` did all 25. `output/phase6-dimer-2p-200iter/`, `update.md` 2026-08-10 (evening). |
| **Phase 6b — 2p vs 3p identifiability, runs A/B (2-param)** | A (start 1.00,1.00) and B (start 1.15,1.15) both land inside [5.50,7.24] (depths 6.5911, 6.4757). **‖A−B‖ = 0.030** — 3.3% of the valid range. Two independent starts converge to essentially the same answer: the dimer measurement, not the starting guess, determines these two parameters. `update.md` 2026-08-10 (night, cont.). |
| **Phase 6b — runs C/D (old forks' 3-param, `aromatic_backbone` frozen)** | C (start 1.00,1.00,1.00): depth **7.5170** kJ/mol, still swinging 5.33-7.89 over its last 20 iterations. D (start 1.15,0.90,0.90): depth **6.5308** kJ/mol, much more settled (last 10 pre-resample iterations flat at 6.674-6.680). **‖C−D‖ = 0.049 (5.5% of range)** vs A-vs-B's 0.030 (3.3%) — larger, as the plan's pre-registered prediction expected, but only ≈1.65× larger, not "substantially more": a partial, honest result, not a clean confirmation or disconfirmation. `update.md` 2026-08-10 (night, cont. 4). |
| **Phase 8 — target build, protocol equivalence, smoke tests** | Target curve depth **19.659 kJ/mol** (within 0.812 of the gmx-wham cross-check's 20.471, budget 1.5). Protocol equivalence vs `windows_martini3_restrained/windows/w2p70/umb.mdp`: **0 mismatches** on every physics-relevant line (`checks/check_protocol_equivalence_80mer.py`). Two real bugs found via smoke-testing and fixed (missing `grompp -r`; `compute_pull_coordinate()`'s hardcoded 50/50 molecule split, which produced `nan` gradients before the fix). Three escalating smoke tests, the last with a forced mid-run resample, all pass cleanly post-fix. mdrun throughput measured at 586 ns/day (~11x slower than the dimer's own box, not the naive ~30x). **PASS**, staged to auto-launch after Phase 6c. `update.md` 2026-08-10 (night, cont. 3). |

## The nine-group split scheme, and the two other free-energy profiles (added 2026-08-13 through 2026-08-19)

Everything above describes the fork as built on 2026-08-09: one free-energy profile (the FF dimer
curve), four trainable ε groups. Three things grew since:

**Two more free-energy profiles joined the loss, still through the same `w(r)`/umbrella-integration
machinery, just on different reference systems.** The 80-mer monomer-detachment curve (Phase 8, pull
one FF off a pre-formed 80-molecule aggregate) and the tube crystal-growth curve (Phase 11, pull one
FF off a lattice site on a 72-molecule synthetic nanotube). Both reuse `observables/pmf.py` and the
window/resample machinery unchanged — only the reference build, the pull-group definition, and the
target YAML differ. **The tube curve's original measurement is invalid** (the pulled molecule left
its lattice site instead of the coordinate genuinely measuring detachment) and its fix (Phase 14) is,
as of 2026-08-19, still in progress — see `important.md` Q45/Q47 and the `project_phase11_invalid`
memory before trusting any number from `targets/ff_tube_303K/`.

**A second trainable-parameter scheme, `--group-scheme {lumped,split}`, default `lumped` so nothing
above changes unless asked for.** The `lumped` scheme is exactly the four (later five, once
`backbone_backbone` was added) groups described above. The **`split`** scheme (2026-08-16,
plan_FF_PMF.md §14-19, important.md Q42) divides every group touching the FF side-chain ring into
its Small (`S_ring`, the `SC4` bead nearest the backbone) and Tiny (`T_ring`, the two outer `TC5`
beads) halves, for nine groups total:

| Group | Meaning |
|---|---|
| `S_ring_S_ring` | Small ring bead ↔ Small ring bead (self-interaction) |
| `S_ring_T_ring` | Small ring bead ↔ Tiny ring bead |
| `T_ring_T_ring` | Tiny ring bead ↔ Tiny ring bead (self-interaction) |
| `S_ring_backbone` | Small ring bead ↔ either backbone bead |
| `T_ring_backbone` | Tiny ring bead ↔ either backbone bead |
| `S_ring_water` | Small ring bead ↔ water |
| `T_ring_water` | Tiny ring bead ↔ water |
| `backbone_backbone` | backbone ↔ backbone (both termini, no chemistry split — see below) |
| `backbone_water` | backbone ↔ water (both termini) |

**No bead type is ever changed under either scheme** — `SC1` stays `SC4`, `SC2`/`SC3` stay `TC5`,
both `BB` stay `Q5`, water stays `W`, and every bead's σ and charge stay frozen throughout (R3.1).
The split only changes how many independent ε multipliers exist and which bead pairs each one
covers. Water needs no split (only the plain `W` bead occurs in every target system here); the
backbone needs no *size* split (both backbone beads are the same `Q5`), though they are chemically
different (N-terminus +1 vs C-terminus −1, distinguished in Martini 2.1 but not Martini 3) — that
chemistry split is a real, currently-unavailable trainable distinction, explicitly deferred by the
user (2026-08-16) as the next candidate, not attempted here.

**Six replication campaigns, `phase13a`-`phase13f`**, each re-ran an already-finished `lumped`
campaign (`phase6`, `phase6b`, `phase6c`, `phase8b`, `phase9`, `phase9b`) under `--group-scheme
split`, holding every other setting fixed except the newer standing `--n-iters 50` (vs. the parents'
200). Purpose: see what nine independent dials do when the dimer curve alone can only resolve about
four directions (report Part XIII, plan §15.3), given the user's own framing — *"I just want to see
how splitting trainable nonbonded parameters depending on bead sizes will affect the results."*
**Five of six complete as of 2026-08-19**: the split scheme reproduced its parent's qualitative
self-assembly outcome (elongated rod vs. blob) exactly in four of five held-out tests; `phase13d` is
a partial exception, staying blob-class but shifting measurably toward the tube-shape criteria
compared to its own parent `phase8b`. `phase13f` (the sixth, reproducing the 80-mer-inclusive
`phase9b`) was still running as of this update. Full numbers: plan_FF_PMF.md §17.5,
`project_dimer_pmf_800ff_tests` memory.

Launch a split-scheme run the same way as the template at the bottom of this file, adding
`--group-scheme split` and an explicit `--freeze-groups` (always required, `""` included even when
nothing is frozen — see `important.md` Q42.6).

## Held-out validation toolkit: SASA/AP + descriptor/TFI-subparameter analysis (ported 2026-08-13)

This fork's own plan (§7.1) deliberately deleted every descriptor/morphology/AP module when it was
built — the dimer PMF fork's loss never uses them (R3.1's descendant: this fork trains against a
free-energy curve, not a structural score). But the fork's own `test/` directories (see below, and
plan_FF_PMF.md §9's held-out-validation design, §2.4(iv)) hold real 800-FF self-assembly
trajectories under each dimer-PMF run's own optimized parameters — genuine held-out predictions this
project's own descriptor atlas can score, since none of it was ever in the loss. Ported directly from
`FF_self_assembly_AP_TFI/` (verbatim where possible, R4.5) so this fork can score those trajectories
without depending on any other fork or on the external Descriptors checkout:

| Added | Role |
|---|---|
| `descriptors_vendor/{adi,sfi,vfi,tfi,ffi}_analysis.py`, `shape_tracker.py` | Verbatim copy of `FF_self_assembly_AP_TFI/descriptors_vendor/`'s own vendored copy of the 5 descriptor scripts (Aggregate/Sheet/Vesicle/Tube/Fiber Formation Index) plus the unified cross-descriptor tracker. This fork is now self-contained for descriptor analysis — no dependency on the external `Thesis/Descriptors` checkout. |
| `analyses/analysis_sasa.sh` | Verbatim copy. `gmx sasa` on the peptide selection (`BB SC1 SC2 SC3`), writes `sasa.xvg`/`dG.xvg`/`V-d.xvg`. |
| `analyses/run_sasa_ap.sh` | **New** (not a copy — `FF_self_assembly_AP_TFI/analyses/run_step0_ff_analyses.sh`'s own SASA/AP logic is hardcoded to the `ff${run}_md.*` / `EvalMARTINI3_ShortPeptides` naming convention, which this fork's `test/` directories, R4.4, do not use). Thin wrapper around `analysis_sasa.sh` that takes explicit `-g/-s/-x` GRO/TPR/XTC paths, computes AP = SASA(first)/SASA(last) (both raw and tail-averaged, same ratio used throughout this whole project), writes `ap_summary.txt`, and plots (see next row). |
| `analyses/plot_sasa_ap.py` | **New.** Called automatically by `run_sasa_ap.sh` as its final step. One PNG per quantity into `<outdir>/plots/` (never combined, per this fork's own plotting convention): `sasa_vs_time.png`, `dG_vs_time.png`, `volume_vs_time.png`, `density_vs_time.png` (straight from `gmx sasa`'s three `.xvg` outputs), and `ap_running_vs_time.png` (the running ratio SASA(t=0)/SASA(t) across the whole trajectory, with the Sasselli tube band [3.3, 3.8] shaded). Can also be re-run standalone against an already-computed `sasa_ap/` directory. |
| `analyses/run_descriptor_subparams.sh` | Copy of `FF_self_assembly_AP_TFI`'s own orchestrator (runs the 5 descriptor scripts, then the subparameter plotter, then the last-frame tables), with one change: `DESCRIPTORS_DIR`'s default now points at this fork's own `../descriptors_vendor` instead of the external checkout, so a bare invocation never leaves `jax-martini/`. |
| `analyses/plot_descriptor_subparams.py`, `analyses/make_last_frame_tables.py`, `analyses/make_tfi_perfect_comparison.py` | Verbatim copies. Per-subparameter time-series plots + dark-card value tables + the perfect-tube TFI-subparameter comparison table, exactly as used throughout the rest of this project (context.md §8b's descriptor atlas). |

**Usage**, from `FF_self_assembly_PMF/`:
```
analyses/run_sasa_ap.sh -g <run>/test/md.gro -s <run>/test/md.tpr -x <run>/test/md.xtc \
    -o <run>/test/analysis/sasa_ap --sim-label <name>

analyses/run_descriptor_subparams.sh -t <run>/test/md.tpr -x <run>/test/md.xtc \
    -o <run>/test/analysis/descriptor_results --skip 4 --sim-label <name>
```
`--skip 4` (250 of 1000 frames) keeps the 5-descriptor pass to single-digit minutes on this fork's own
~40k-bead 800-FF test boxes while still covering the whole dispersed→assembled trajectory for the
subparameter time series; `make_last_frame_tables.py`'s own `--last-frames` (default 10) does the
tail-averaging for the final numbers regardless of how coarse `--skip` is.

**First applied 2026-08-13** to `phase6`'s and `phase6b`'s own optimized sets (see `update.md`
2026-08-13 for the results and how the two runs' final structures diverge in shape, not just
degree). **By 2026-08-19, run against every finished campaign in this fork** — every `lumped` run
(`phase6`, `phase6b`, `phase6c`, `phase8`, `phase8b`, `phase9`, `phase9b`) and every finished
`split`-scheme replication (`phase13a` through `phase13e`, with `phase13f` to follow once it
finishes) — via `analyses/run_800ff_test.sh` (sets up and launches) and `analyses/analyze_800ff_test.sh`
(runs the three-part suite above on a finished test). Full comparison table: plan_FF_PMF.md §17.5,
`project_dimer_pmf_800ff_tests` memory.

## Known gaps (not fixed, out of scope for this session)

- **`opt_wet_m3.py` parses `window_bank_reverse`/`reverse_gro` but never consumes it** (only
  `window["start_gro"]` is read in `setup_ff_sim`); there is no `--reverse-bank-every` or equivalent
  flag. The reverse bank itself now exists (`targets/ff_dimer_303K/windows_rev/_frames/`, built
  2026-08-10) and Phase 5c check 2 above used it via a separate target YAML
  (`targets/ff_dimer_303K_reverse_bank/`) pointing `window_bank` straight at the reverse frames —
  reusing the already-tested mechanism rather than adding new switching logic. If a campaign ever
  needs to alternate banks *within* one run, that CLI wiring still needs to be written.
- **`mean_force` estimator** (the simpler cross-check the plan mentions as optional) is not
  implemented; `--pmf-estimator` only accepts `umbrella_integration`.
- **Swarm-CG-continuity loss wrapper** (plan §3.4, "recommended only if the user wants the log files
  to stay directly comparable to the AP runs") was not implemented; the loss uses the primary
  Huber-RMS form directly. `--swarmcg-w1`/`--swarmcg-eps` were dropped from the CLI as a result
  (they would otherwise be dead flags).
- **GGG anti-target, Stage B water-group release, S/T split, `backbone_backbone`** — all explicitly
  Stage B/Phase 7+ per the plan; not attempted here.
- **Independent per-system resampling is not implemented.** The resample trigger (`run()`, the
  N_eff/`max_approx_iters` loop) resamples **every** system whenever **either** one fires, and
  `ref_traj/iter{N}/` assumes all systems stay in lock-step under one shared reference iteration index
  — there is no way for, say, only the 80-mer to resample while the dimer's reference frames are
  reused. This is a deliberate simplification (plan_FF_PMF.md Task 3, 2026-08-12), not an
  oversight: the dimer is cheap enough that resampling it "for free" alongside the 80-mer costs little,
  and decoupling the trigger itself would be a materially bigger change than the per-system *window
  length* fix (`n_steps_per_sim`/`n_eq_steps_per_sim`/`sample_every`, now YAML-configurable per system)
  that same session shipped. Worth revisiting if a future multi-system campaign adds a third profile
  whose own N_eff behaves very differently from the other two.

## Running

**`JAX_PLATFORMS=cpu` is required** ahead of the command below when using `--use-ray` with
`--ray-num-gpus 0` in the `jax-martini-gpu` conda env: Ray hides GPUs from workers that request none,
and that GPU-enabled jaxlib build otherwise tries to init the CUDA backend inside every Ray worker
anyway and crashes (`FAILED_PRECONDITION: No visible GPU devices`). Dimer windows are CPU-only by
design, so this only turns off an unwanted default, not real capability.

```
JAX_PLATFORMS=cpu python opt_wet_m3.py \
  --run-name <name> \
  --gromacs-path /home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi \
  --targets-dir targets/ff_dimer_303K \
  --use-ray --ray-num-gpus 0 \
  [--n-iters 200]   # defaults already match plan SS8.3/Phase 4b.2:
                    # --ray-num-cpus 1 --window-concurrency 31
```

`--gromacs-path` must **not** end in a thread-MPI-only `gmx` when `--ray-num-gpus 0` and you want
CPU-only mdrun via `-nb cpu` — `gmx_mpi` (real MPI) is what protocol P\* was validated against.
Heavy runs (Phase 6, 200 iterations, ~40–70 resamples) need explicit user sign-off (R5.3) — see
`plan_FF_PMF.md` §9 Phase 6. A resample here is ~15–25 min, not 12–86 h.

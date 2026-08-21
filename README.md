# JAX-Martini: Differentiable Optimization of Martini 3 for Short-Peptide Self-Assembly

Gradient-based force-field optimization for **diphenylalanine (FF) self-assembly** using
[JAX](https://github.com/jax-ml/jax) + GROMACS, extended from the original
[JAX-Martini lipid optimizer](https://chemrxiv.org/engage/chemrxiv/article-details/67d8f0b9fa469535b9a94bf3)
(Ramirez-Echemendia *et al.*, ChemRxiv 2025).

> Last reviewed **2026-08-21**. Diphenylalanine is written **FF** throughout, after the
> single-letter code for phenylalanine. Aggregation propensity is written **AP**.
>
> ⚠️ **Before quoting any shape-descriptor number** (asphericity, angular uniformity, hollowness,
> eigenvalue ratio, tube fraction, largest cluster size), read
> [reports/project_evaluation.pdf](reports/project_evaluation.pdf) and `important.md` Q79. A review on
> 2026-08-21 found that the descriptor suite applies no periodic-image treatment, which changes the
> verdict for four force fields, and that two of the six tube criteria do not measure what their names
> say. The free-energy results are unaffected.

---

## Scientific Background

Martini 3 (Souza *et al.*, *Nat. Methods* 2021) is the dominant coarse-grained force field
for peptide self-assembly, but Sasselli & Coluzza (*JCTC* 2024, **20**, 224–238) showed it
**fails** on the canonical FF test case. Martini 2.1 forms the characteristic nanotubes.
Martini 3 gives an aggregation propensity of about 1.0, meaning FF does not aggregate at all.
The paper traced this to three causes: over-hydrophilic charged termini, weakened pi-stacking from
"tiny" beads, and mismatched aromatic-to-backbone intermolecular distances. It then screened
discrete bead types by hand to find a tube-forming parameter set.

**This thesis** replaces that slow, heuristic, discrete bead-swap screen with the JAX-Martini
**differentiable optimizer**. The aim is to find the right *continuous* Martini 3 interaction
parameters for FF self-assembly automatically, then generalize to a broader peptide panel.

---

## How the Optimizer Works

Every fork uses **Differentiable Trajectory Reweighting (DiffTRe)**. GROMACS generates a reference
coarse-grained trajectory. JAX then **re-evaluates the energy of those fixed frames** under new
parameters and differentiates the importance weights. It never differentiates through the molecular
dynamics integrator.

With `wᵢ(θ) ∝ exp[−β(E_θ(xᵢ) − E_θ_ref(xᵢ))]`, any equilibrium observable is reweighted as
`Õ(θ) = Σᵢ wᵢ O(xᵢ)`. The effective sample size `N_eff` decides when to resample, which means
launching a fresh GROMACS run. The loss is a multi-objective root-mean-square of target residuals.
The default optimizer is Adagrad.

**What is trained.** Instead of the bonded parameters used in the lipid case, the FF forks train
multipliers on grouped Lennard-Jones ε values. Charges and σ stay fixed. Three schemes exist:

| Scheme | Groups | Used by |
|---|---|---|
| Three-group | `aromatic_ff_ff`, `aromatic_water`, `backbone_water` | `FF_self_assembly/`, `FF_self_assembly_AP_TFI/` |
| Five-group ("lumped") | the above, renamed, plus `aromatic_backbone` and `backbone_backbone` | `FF_self_assembly_PMF/`, default |
| Nine-group ("split") | the five, with every ring term split by bead size into `S_ring` (the Small SC4 bead bonded to the backbone) and `T_ring` (the two Tiny TC5 beads) | `FF_self_assembly_PMF/ --group-scheme split` |

The three-group scheme maps onto the three root causes Sasselli & Coluzza diagnosed. The
`aromatic_backbone` group was added after three independent lines of evidence named it as the
missing one. The nine-group split exists to test whether treating beads of different size as
different interaction partners changes the answer.

---

## Repository Layout

```
jax-martini/
├── FF_self_assembly/          # Fork 1 — AP-only target, the minimal baseline
├── FF_self_assembly_AP_TFI/   # Fork 2 — AP guardrail + morphology contrast loss
├── FF_self_assembly_PMF/      # Fork 3 — free-energy curves (the current active line)
│
├── phase0_preflight/          # Pre-flight checks, protocol-P* reference runs, bead-swap
│                              #   validations, CPU/GPU benchmarks, the tube PMF driver
├── equilibrium_measurements_2026_08/   # The August 2026 measurement campaign (9 task folders)
├── reports/                   # Written reports (LaTeX sources + PDFs)
├── descriptor_plots_all/      # Descriptor figures across every simulation set
│
├── plan.md                    # The overall thesis plan
├── plan_FF_PMF.md             # The free-energy fork's own plan (Phases 1–14)
├── context.md                 # Repository structure and state — read this first
├── important.md               # Locked-in decisions, question by question
├── rules.md                   # Standing working rules
├── writing_style.md           # Binding language contract for everything a reader sees
├── update.md                  # Reverse-chronological changelog
├── code_changes.md            # Per-file record of code changes
├── PHASE_MAP.md               # Which phase lives in which folder, and every rename
│
├── jax-martini_self_assembly_environment.sh   # Recreates the conda environment
├── requirements.txt
└── README.md
```

`jax_martini_original/` (the unmodified upstream lipid optimizer) and `AA_ref_sim/` (all-atom
reference simulations) are excluded from this repository. See the
[original repo](https://github.com/danielpastor97/jax-martini) for the lipid optimizer.

Each fork bundles its own `targets/` directory holding GROMACS structures, topologies and the YAML
target definitions. These are gitignored, because they are large, regenerable and contain
machine-specific paths. They must be rebuilt locally.
`FF_self_assembly_AP_TFI/build_step0_target.py` rebuilds the Step-0 dispersed-peptide reference
state at any peptide count and box size.

### The three forks

| Fork | Trained parameters | What the loss measures |
|---|---|---|
| `FF_self_assembly/` | 3 grouped ε multipliers | Aggregation propensity, target 3.55 |
| `FF_self_assembly_AP_TFI/` | 3 grouped ε multipliers | Aggregation propensity as a low-weight guardrail, plus a morphology contrast loss built from the shape descriptors — see its own [README](FF_self_assembly_AP_TFI/README.md) |
| `FF_self_assembly_PMF/` | 5 or 9 grouped ε multipliers | Free-energy curves: a dimer association curve, an 80-mer monomer-detachment curve, and a tube crystal-growth curve — see its own [README](FF_self_assembly_PMF/README.md) |

> **Removed 2026-08-19: `FF_self_assembly_descriptors/`.** It was the descriptor-ready baseline and
> the fork `FF_self_assembly_AP_TFI/` was originally copied from. It never ran a production
> optimization, and its `output/` directory was empty on the day it was deleted. Its code was either
> byte-identical to the `FF_self_assembly_AP_TFI/` copy or superseded by it. Its one unique target
> set, `ff_synthtube_72_p11`, now lives in `FF_self_assembly_AP_TFI/targets/`. The code remains
> recoverable from git history.

---

## Where the work stands

The project has pivoted away from "optimize against whatever the simulation did by time *T*" and
toward observables that are equilibrium quantities by construction: seeded states, biased
potentials of mean force, and coexistence curves. **That pivot is no longer a proposal. It has been
measured.**

The most recent held-out test is the **tube crystal-growth free-energy curve**, completed
2026-08-19. It measures the free-energy cost of removing one FF molecule from its lattice site on a
preformed nanotube. The optimized Martini 3 set was trained only on the dimer and 80-mer curves, so
this coordinate is genuinely held out.

| Force field | Well depth (kJ/mol) | Site position (nm) |
|---|---|---|
| Stock Martini 3 | 9.65 ± 1.35 | 0.895 |
| Martini 2.1-E | 16.02 ± 2.37 | 0.867 |
| Optimized Martini 3 | 21.42 ± 2.14 | 0.822 |

Depths come from a weighted-histogram analysis with bootstrap error bars, over 44 umbrella windows
per force field. Full derivation in `important.md` Q47.7 to Q47.10. The optimized set overshoots the
Martini 2.1-E target it was trained toward by about 5.4 kJ/mol, which is roughly 1.7 combined
standard deviations. The quoted error bars are probably optimistic, because the windows nearest each
well were still settling when sampling stopped.

### Documents to read first

| File | What it is |
|---|---|
| [context.md](context.md) | Repository structure and current state. The single best entry point. |
| [equilibrium_measurements_2026_08/README.md](equilibrium_measurements_2026_08/README.md) | **The campaign that drove the pivot, and what it measured.** 266 umbrella windows and 48 unbiased runs across three force fields. Martini 3 dissolves a preformed FF aggregate in 5 ns, so its failure is thermodynamic rather than kinetic. Three independent free-energy routes agree on a gap of about 16 kJ/mol. |
| [HANDOFF-sampling-problem-2026-07-31.md](equilibrium_measurements_2026_08/HANDOFF-sampling-problem-2026-07-31.md) | The equilibrium and sampling objection to the original optimizer, what was verified against the code and the papers, and what turned out to be wrong. |
| [FINDINGS-2026-08-01-m21-vs-m3-reachability.md](equilibrium_measurements_2026_08/FINDINGS-2026-08-01-m21-vs-m3-reachability.md) | Whether the published tube-forming parameter sets are reachable inside an ε-only search space. Exactly one is, and only with a fourth parameter group. |
| [plan_FF_PMF.md](plan_FF_PMF.md) | The free-energy fork's plan, Phases 1 to 14, and the live task queue in section 29. |
| [reports/project_evaluation.pdf](reports/project_evaluation.pdf) | **A full review of the project, 21 August 2026.** Four faults in how aggregate shape is measured, each re-measured from the trajectories on disk; the corrected comparison tables; a shape measure that is defined in a periodic box; and a ranked plan. Read this before quoting any shape descriptor. |
| [PHASE_MAP.md](PHASE_MAP.md) | Which phase lives in which folder, plus every rename this repository has been through. |

---

## Getting Started

### 1. Python environment

Use **Python 3.11**. Install JAX for your platform, CPU or CUDA, first:
```bash
# See https://docs.jax.dev/en/latest/installation.html
pip install -r requirements.txt
```

Or recreate the exact working environment from a pinned `pip freeze`:
```bash
bash jax-martini_self_assembly_environment.sh
```

### 2. GROMACS

Any recent GROMACS build works:
```bash
gmx --version    # confirm it is callable
```

Umbrella-sampling work in `FF_self_assembly_PMF/` uses a real-MPI build, invoked as `gmx_mpi`.
Note that a real-MPI build rejects the `-ntmpi` flag.

#### ⚠️ Thread pinning: read this before running two simulations at once

**Never pass `-pin on` to `mdrun` without also passing a `-pinoffset` that no other running job is
using. When in doubt, use `-pin off`.**

GROMACS always begins pinning at logical CPU 0, so two jobs launched with `-pin on` and no offset take
the same cores no matter which GPU each was given. Their OpenMP threads busy-wait rather than yield, so
the two jobs collapse instead of sharing. Measured on the development machine: two jobs on **different
physical GPUs**, pinned to the same eight cores, ran at **13.3 steps/s each against 2351.1 steps/s for
one job alone**, with both GPUs reading 0 % utilization. Giving each job its own `-pinoffset` restored
full speed, and so did dropping the flag.

The safe form:
```bash
CUDA_VISIBLE_DEVICES=<gpu> gmx_mpi mdrun -deffnm md -ntomp <N> -pin off -gpu_id 0 -v
```

`-pin off` costs at most 4 % on a single job. The symptom to recognise is both jobs slowing to the same
rate while every GPU reads 0 % utilization, which looks like GPU contention and is not. Full record:
`important.md` Q56 and `rules.md` R5.5.

### 3. Run: aggregation propensity only

```bash
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
python FF_self_assembly/opt_wet_m3.py \
  --run-name ff50-test \
  --gromacs-path /path/to/bin/gmx \
  --targets-dir FF_self_assembly/targets/ff_step3_50_box6 \
  --output-dir output/ \
  --n-iters 100 --n-steps-per-sim 20000000 --sample-every 20000 \
  --optimizer-type adagrad --lr 0.01 --min-neff-factor 0.97
```

### 4. Run: morphology contrast loss

`FF_self_assembly_AP_TFI/opt_wet_m3.py` calls the external
[Descriptors](https://github.com/Tuttlelab/Descriptors) suite **every iteration**. It is required
for the run to complete, not optional, so the descriptor flags are mandatory:

```bash
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
python FF_self_assembly_AP_TFI/opt_wet_m3.py \
  --run-name ff50-aptfi-test \
  --gromacs-path /path/to/bin/gmx \
  --targets-dir FF_self_assembly_AP_TFI/targets/ff_step3_50 \
  --output-dir output/ \
  --n-iters 100 --n-steps-per-sim 20000000 --sample-every 20000 \
  --optimizer-type adagrad --lr 0.01 --min-neff-factor 0.97 \
  --descriptors-root /path/to/Descriptors \
  --descriptor-python-path /path/to/conda/envs/<env>/bin/python
```

See [FF_self_assembly_AP_TFI/README.md](FF_self_assembly_AP_TFI/README.md) for the full loss design.

### 5. Run: free-energy curves (the current active line)

Launch from inside the fork, so that the relative `--targets-dir` and `--output-dir` resolve. The
settings below are the ones a completed run, `phase13c-dimer-split_4to8p-50iter`, actually used:

```bash
cd FF_self_assembly_PMF
python opt_wet_m3.py \
  --run-name phase13c-dimer-split_4to8p-50iter \
  --gromacs-path /path/to/bin/gmx_mpi \
  --targets-dir targets/ff_dimer_303K \
  --output-dir output/ \
  --group-scheme split \
  --n-iters 50 \
  --n-eq-steps-per-sim 100000 --n-steps-per-sim 1000000 --sample-every 1000 \
  --optimizer-type adagrad --lr 0.02 \
  --min-neff-factor 0.9 --max-approx-iters 5
```

Use `--group-scheme lumped` for the five-group space, which is the default. See
[FF_self_assembly_PMF/README.md](FF_self_assembly_PMF/README.md) for the umbrella-sampling protocol
and the free-energy estimator.

Any fork prints its full flag list with `--help`.

---

## Portable 400-FF campaign

`jax-martini_self_assembly_environment.sh` recreates the `jax-martini-gpu` conda environment from a
pinned `pip freeze`. It does **not** install GROMACS. Point `GMX_PATH` at your own CUDA-capable
GROMACS build, version 2024 or newer.

`FF_self_assembly_AP_TFI/400FF_ap_tfi_optimization.sh` builds a self-contained 400-FF Step-0
dispersed-peptide target at 135 mM, matching the reference concentration of the paper's 1200-FF box.
It clones the external Descriptors suite if missing, then launches the optimizer following this
repository's run-directory convention. The GPU index, conda environment, and iteration and step
counts can all be overridden through environment variables.

```bash
bash jax-martini_self_assembly_environment.sh              # once, to set up the environment
GPU_ID=0 bash FF_self_assembly_AP_TFI/400FF_ap_tfi_optimization.sh
```

---

## Outputs and run naming

Every run writes to `<fork>/output/<run-name>/`:

- `start_command.sh` — the exact command that launched the run
- `log/` — all metadata and time series, one file per quantity (`loss.txt`, `group_scales.txt`,
  `n_effs.txt`, `params.txt`, `grads.txt`)
- `ref_traj/iter<N>/` — the reference frames each iteration reweighted
- `analysis/overview/` — cross-iteration tables and figures
- `analysis/iter<N>/` — per-iteration analyses
- `test/` — held-out test simulations, where a run has them

Runs resume from the latest checkpoint with `--continue-opt`.

Run directories follow one naming convention, recorded as rule R4.3b in [rules.md](rules.md):

```
phase<N><letter>-<systems>-<parameters>-<iterations>[-qualifier]
```

for example `phase13c-dimer-split_4to8p-50iter`. A token never appears in a run name if it is the
same for every run, so the optimizer name, the learning rate and the window length are all left out.
A second starting point is marked `2ndstart`. [PHASE_MAP.md](PHASE_MAP.md) maps every phase to its
folder and records every rename.

---

## Citation

If you use this optimizer, please cite the original work:

> Ramirez-Echemendia DP\*, Krueger RK\*, Tieleman DP, Engel MC. **Gradient-Based Optimization of
> Force Field Parameters for Martini Lipid Models.** ChemRxiv, 2025.
> doi:10.26434/chemrxiv-2025-dtt4k

This repository extends that work for short-peptide self-assembly as part of a Master's thesis
at TU Munich.

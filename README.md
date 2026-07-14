# JAX-Martini: Differentiable Optimization of Martini 3 for Short-Peptide Self-Assembly

Gradient-based force-field optimization for **diphenylalanine (FF) self-assembly** using
[JAX](https://github.com/jax-ml/jax) + GROMACS, extended from the original
[JAX-Martini lipid optimizer](https://chemrxiv.org/engage/chemrxiv/article-details/67d8f0b9fa469535b9a94bf3)
(Ramirez-Echemendia *et al.*, ChemRxiv 2025).

---

## Scientific Background

Martini 3 (Souza *et al.*, *Nat. Methods* 2021) is the dominant coarse-grained (CG) force field
for peptide self-assembly, but Sasselli & Coluzza (*JCTC* 2024, **20**, 224–238) showed it
**fails** on the canonical FF test case: Martini 2.1 forms characteristic nanotubes, while
Martini 3 gives aggregation propensity **AP ≈ 1.0** — FF does not even aggregate. The paper
traced this to three causes (over-hydrophilic charged termini; weakened π-stacking from "tiny"
beads; mismatched aromatic/backbone intermolecular distances) and manually screened discrete bead
types to find a tube-forming parameter set.

**This thesis** replaces that slow, heuristic, discrete bead-swap screen with the JAX-Martini
**differentiable optimizer** — finding the right *continuous* Martini-3 interaction parameters for
FF self-assembly automatically, then generalizing to a broader peptide panel.

---

## How the Optimizer Works (DiffTRe)

All optimizers use **Differentiable Trajectory Reweighting (DiffTRe)**: GROMACS generates a
reference CG trajectory, then JAX **re-evaluates the energy of fixed frames** under new parameters
and differentiates the importance weights — it never differentiates through the MD integrator.

With `wᵢ(θ) ∝ exp[−β(E_θ(xᵢ) − E_θ_ref(xᵢ))]`, any equilibrium observable is reweighted as
`Õ(θ) = Σᵢ wᵢ O(xᵢ)`. The effective sample size `N_eff` decides when to resample (launch a
fresh GROMACS run). The loss is a multi-objective RMS of target residuals; default optimizer is
Adagrad.

**Key extension for peptides:** instead of bonded parameters (lipid case), the FF forks optimize
three grouped Lennard-Jones ε scales — `aromatic_ff_ff`, `aromatic_water`, `backbone_water` —
mapping directly onto the three root causes diagnosed by Sasselli & Coluzza.

---

## Repository Layout

```
jax-martini/
├── FF_self_assembly/                        # Thesis fork 1 — FF peptide, AP-only target
├── FF_self_assembly_descriptors/            # Thesis fork 2 — FF peptide, AP + shape descriptors (logged)
├── FF_self_assembly_AP_TFI/                 # Thesis fork 3 (current spine) — AP guardrail + TFI/VFI
│                                             #   morphology contrast loss; also has build_step0_target.py,
│                                             #   a portable Step-0 (dispersed-peptide) target builder, and
│                                             #   its small monomer/water/EM build inputs under data/ff_monomer/
├── 400FF_ap_tfi_optimization.sh             # Portable launcher: builds a 400-FF target + runs the AP_TFI fork
├── jax-martini_self_assembly_environment.sh # Replicates the jax-martini-gpu conda env (pinned pip freeze)
├── requirements.txt                         # Python dependencies (general/original-optimizer env)
└── README.md
```

The original lipid optimizer (`jax_martini_original/`) and all-atom reference simulations
(`AA_ref_sim/`) are excluded from this repository — see the [original repo](https://github.com/danielpastor97/jax-martini) for the lipid optimizer.
Each FF fork also bundles its own `targets/` (GROMACS structures/topologies/YAML target definitions) —
these are gitignored here (large, regenerable, and machine-specific paths) and must be rebuilt locally;
`FF_self_assembly_AP_TFI/build_step0_target.py` does this for the Step-0 (dispersed-peptide) reference
state at any peptide count/box size (see [Portable 400-FF campaign](#portable-400-ff-campaign) below).

| Fork | Trainable parameters | Loss target(s) |
|---|---|---|
| `FF_self_assembly/` | 3 grouped LJ ε scales | Aggregation propensity AP (target 3.55) |
| `FF_self_assembly_descriptors/` | same | AP + ADI/SFI/VFI/TFI/FFI morphology descriptors (logged, not in loss) |
| `FF_self_assembly_AP_TFI/` | same | AP guardrail (low weight) + TFI asphericity↑ / VFI sphericity↓ / TFI radial_std band / ADI extent contrast loss — see its own [README](FF_self_assembly_AP_TFI/README.md) |

---

## Getting Started

### 1. Python environment

Use **Python 3.11**. Install JAX for your platform (CPU or CUDA) first:
```bash
# See https://docs.jax.dev/en/latest/installation.html
pip install -r requirements.txt
```

### 2. GROMACS

Any recent GROMACS build works:
```bash
gmx --version    # confirm it is callable
```

### 3. Run (FF self-assembly, AP-only)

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

Use `python FF_self_assembly/opt_wet_m3.py --help` for the full flag list.

### 4. Run (with morphology descriptors, logged only)

Same as above but with `FF_self_assembly_descriptors/opt_wet_m3.py` and an additional
`--descriptors-root /path/to/Descriptors` flag pointing at the external
[Descriptors](https://github.com/Tuttlelab/Descriptors) suite (ADI/SFI/VFI/TFI/FFI shape
descriptors). Descriptors are computed and logged but not in the loss here (descriptor targets
are `null` in the YAML) — this fork is superseded as the active thesis spine by
`FF_self_assembly_AP_TFI/` below, kept as the descriptor-*ready* baseline.

### 5. Run (AP guardrail + TFI/VFI morphology contrast loss — current thesis spine)

`FF_self_assembly_AP_TFI/opt_wet_m3.py` calls the same external Descriptors suite **every
iteration** (not optional/logging-only here — required for the run to complete), so
`--descriptors-root`, `--descriptor-conda-env` / `--descriptor-python-path` are required flags,
not just for logging:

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

See [FF_self_assembly_AP_TFI/README.md](FF_self_assembly_AP_TFI/README.md) for the full loss
design (contrast-vector morphology objective, curriculum gating).

---

## Portable 400-FF campaign

Two repo-root scripts prepare and run a from-scratch 400-FF `FF_self_assembly_AP_TFI` campaign on
any server after a fresh `git clone` (no dependency on this session's local paths):

1. **`jax-martini_self_assembly_environment.sh`** — recreates the working conda environment
   (`jax-martini-gpu`) from a pinned `pip freeze`. Does **not** install GROMACS itself (see the
   script's header for why); point `GMX_PATH` at your own CUDA-capable GROMACS ≥2024 install.
2. **`400FF_ap_tfi_optimization.sh`** — builds a self-contained 400-FF Step-0 (dispersed-peptide)
   target at 135 mM (matching the paper's 1200-FF reference concentration; see the script's header
   for the derivation), auto-clones the external Descriptors suite if missing, then launches the
   optimizer following this repo's run-directory convention. All key settings (GPU id, conda env,
   iteration/step counts) are environment-variable-overridable:

```bash
bash jax-martini_self_assembly_environment.sh      # once, to set up the conda env
GPU_ID=0 bash 400FF_ap_tfi_optimization.sh          # build the target + launch the optimizer
```

---

## Outputs

Every run writes to `output/<run-name>/`:
- `log/` — iteration logs
- `params.txt` — parameter trajectory
- `group_scales.txt` — trainable ε-scale history
- `n_effs.txt` — effective sample size per iteration
- `descriptor_*.txt` — (descriptor / AP_TFI forks) morphology descriptor time series
- `asphericity.txt`, `sphericity.txt`, `radial_std.txt`, `morphology_loss.txt`, `lockstep_divergence.txt`
  — (AP_TFI fork only) contrast-loss axes and the `s_aromatic_water − s_backbone_water` divergence signal

Runs can be resumed from the latest checkpoint with `--continue-opt`.

---

## Citation

If you use this optimizer, please cite the original work:

> Ramirez-Echemendia DP\*, Krueger RK\*, Tieleman DP, Engel MC. **Gradient-Based Optimization of
> Force Field Parameters for Martini Lipid Models.** ChemRxiv, 2025.
> doi:10.26434/chemrxiv-2025-dtt4k

This repository extends that work for short-peptide self-assembly as part of a Master's thesis
at TU Munich.

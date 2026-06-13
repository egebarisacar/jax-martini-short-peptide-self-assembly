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
├── FF_self_assembly/              # Thesis fork 1 — FF peptide, AP-only target
├── FF_self_assembly_descriptors/  # Thesis fork 2 — FF peptide, AP + shape descriptors
├── data/                          # Lipid bonded-distribution targets (original optimizer)
├── requirements.txt               # Python dependencies
└── README.md
```

The original lipid optimizer (`jax_martini_original/`) and all-atom reference simulations
(`AA_ref_sim/`) are excluded from this repository — see the [original repo](https://github.com/danielpastor97/jax-martini) for the lipid optimizer.

| Fork | Trainable parameters | Loss target(s) |
|---|---|---|
| `FF_self_assembly/` | 3 grouped LJ ε scales | Aggregation propensity AP (target 3.55) |
| `FF_self_assembly_descriptors/` | same | AP + ADI/SFI/VFI/TFI/FFI morphology descriptors |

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

### 4. Run (with morphology descriptors)

Same as above but with `FF_self_assembly_descriptors/opt_wet_m3.py` and an additional
`--descriptors-root /path/to/Descriptors` flag pointing at the external descriptor suite.
Descriptors are currently computed and logged but not yet in the loss (descriptor targets are
`null` in the YAML); setting real descriptor targets is the planned next step.

---

## Outputs

Every run writes to `output/<run-name>/`:
- `log/` — iteration logs
- `params.txt` — parameter trajectory
- `group_scales.txt` — trainable ε-scale history
- `n_effs.txt` — effective sample size per iteration
- `descriptor_*.txt` — (descriptor fork only) morphology descriptor time series

Runs can be resumed from the latest checkpoint with `--continue-opt`.

---

## Citation

If you use this optimizer, please cite the original work:

> Ramirez-Echemendia DP\*, Krueger RK\*, Tieleman DP, Engel MC. **Gradient-Based Optimization of
> Force Field Parameters for Martini Lipid Models.** ChemRxiv, 2025.
> doi:10.26434/chemrxiv-2025-dtt4k

This repository extends that work for short-peptide self-assembly as part of a Master's thesis
at TU Munich.

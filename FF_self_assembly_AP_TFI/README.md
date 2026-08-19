# `FF_self_assembly_AP_TFI/` — the AP-guardrail + TFI-subparameter contrast fork

> Created **2026-07-08** per `plan.md` Appendix A (originally the standalone `plan_FF_self_assembly_AP_TFI.md`,
> merged into `plan.md` and deleted 2026-07-14; planned with Opus, implemented with Sonnet, R1.1).
> Design authority: `reports/descriptor_subparameter_optimization_strategy.md`
> (Chapter A / §11–§13) and `descriptor_plots_all/TFI_target_suggestions.png`. See the repo-root
> [context.md](../context.md) §7 and [important.md](../important.md) for how this fork fits the
> thesis as a whole.

## What this fork changes

Base: a verbatim copy of `FF_self_assembly_descriptors/` (that fork was **deleted 2026-08-19**,
see root `rules.md` R4.2,
superseded here by the "leave the old forks unchanged" instruction). Same 3 trainable LJ-ε group
scales (`aromatic_ff_ff`, `aromatic_water`, `backbone_water`), same DiffTRe engine. **The objective
changes**: AP is demoted from primary target to a small-weight guardrail, and the loss gains a
**cross-descriptor contrast vector** — asphericity↑ (TFI) / sphericity↓ (VFI, anti-target) /
radial_std band (TFI) / extent floor (ADI) / hollow soft-bonus (TFI) — computed **in-repo** by
`observables/shape.py` instead of only through the external conda `Descriptors` suite.

Why a contrast, not a bigger AP: AP is monotone in buried surface area, so AP-ascent's fixed point is
a sphere (isoperimetric inequality) — a *blob*, not a tube (§8.2/§10 of the strategy report). Penalizing
high sphericity **and** rewarding high asphericity together makes that same sphere the **worst**-scoring
configuration instead of the optimum (§13.7) — see the anti-fingerprint gate result below.

## New/changed files

| File | Role |
|---|---|
| `observables/shape.py` | numpy/scipy per-frame shape series: size-weighted-mean asphericity/radial_std/sphericity over gated (≥50-bead) clusters, extent_fraction, dominant_fraction, hollow_soft. **Not JAX, not in the gradient path** — precomputed once per fixed reference trajectory, exactly like `base_group_energies`/`descriptor_series`. |
| `morphology_metrics.py` | Parses the `Morphology`/`MorphologyGate` YAML blocks; `residual()` implements the four one-sided penalty directions (`max`/`min`/`anti`/`band`); `curriculum_gate()` implements the support-triggered sigmoid gate. |
| `opt_wet_m3.py` | `load_selected_reference_data` now also returns `peptide_indices`; `process_ff_sim` precomputes `shape_series` alongside `descriptor_series`; `load_ff_targets` parses the new `Morphology`/`MorphologyGate` blocks and an explicit AP `weight`; `loss_fn` computes the morphology contrast terms (gated, weighted, normalized) and no longer splits AP/descriptor loss equally via `n_topdown_targets`. **Import fix:** this copy's own modules are now imported bare (`import utils`, `from observables import shape`, …) instead of via `FF_self_assembly_descriptors.<module>` — the directory was originally named `FF_self_assembly_AP+TFI` (a literal `+`, which cannot appear in a dotted package name), and the *original* absolute-import pattern would have silently resolved to the **old** fork's files at runtime; kept as bare imports after the later rename to `FF_self_assembly_AP_TFI` since it makes the fork's imports independent of its directory name entirely. |
| `targets/ff_step3_50/ff50_303K.yaml`, `targets/ff_step0_1200/ff1200_303K.yaml` | Added `Morphology` + `MorphologyGate` blocks; `AP.weight = 0.15`; `Descriptors.TFI.target` set to `null` (superseded by the continuous `Morphology.TFI_asphericity`). |

## Target calibration — a correction versus the plan's literal numbers

The plan's §3 target table (`asph* = 0.70`, evaluated against
`descriptor_plots_all/**/last_frame_tables/last_frame_summary.csv`) assumed that file's `value_mean`
was the **size-weighted mean** over gated clusters. It is not: `make_last_frame_tables.py` uses
`_pick_largest_per_frame`, i.e. the **single largest** gated cluster's raw value. `shape.py` correctly
implements the size-weighted mean (matching `analyses/plot_descriptor_subparams.py`'s
`_per_frame_reductions`, per plan §6/§7 Phase 1) — a *different*, and for `ff21E_1200` (3–4
comparably-sized aggregates in the tail window) *substantially lower*, statistic than "largest only".

Recalibrated from the **swm** columns of the same source CSVs (`TFI_asphericity.csv` /
`TFI_radial_std.csv` / `VFI_sphericity.csv` under each target's `descriptor_subparameter_analysis/`,
last 10 frames, average of `real_md_tubes` + `ff21E_1200`, matching the plan's stated provenance
method):

| Axis | Plan's literal value (largest-only) | Recalibrated value (swm, used here) | Note |
|---|---|---|---|
| TFI asphericity target | 0.70 | **0.62** | real_md_tubes swm=0.639, ff21E_1200 swm=0.595 |
| VFI sphericity ceiling | 0.85 | 0.85 (unchanged) | swm avg 0.843 — plan's ceiling still valid |
| TFI radial_std band | [7, 10] Å | [7, 10] Å (unchanged) | swm avg 8.29 Å — comfortably inside the band |

Only the asphericity target needed correcting; the other two survive under the swm statistic. See the
`_comment` fields in the two target YAMLs for the same note in-line.

## Validation gates run this session (plan §8)

1. **Commensurability gate.** `shape.py`'s size-weighted-mean asphericity/radial_std/sphericity on
   `ff21E_1200` (last 10 raw trajectory frames of
   `EvalMARTINI3_ShortPeptides/simulations/FF_martini21E/step0_1.25/ff21E_1200_md.{gro,xtc}`) matched
   the plotter's own `size_weighted_mean` column (the correct atlas artifact — see above) within
   asph ±0.03, radial_std ±0.35 Å, sphericity ±0.02 — inside the plan's ±0.05/±1 Å/±0.02 tolerances.
   **PASS.**
2. **Anti-fingerprint gate.** Scored the blob (`ff21C_1200`, swm asph≈0.13/sph≈0.88/radial≈13.2) against
   the tube (`ff21E_1200`, swm asph≈0.595/sph≈0.833/radial≈6.77) through the actual YAML target block +
   `morphology_metrics.residual`: blob total ≈ 21.4 (√≈4.62) vs tube total ≈ 0.50 (√≈0.71) — the blob is
   the far-worse-scoring configuration, ~6× higher loss, dominated by the asphericity term (19.3 of
   21.4). **PASS** — confirms the contrast inverts the AP trap (§13.7).
3. **Smoke test.** `--n-iters 2` on `ff_step3_50` (small step counts: `--n-eq-steps-per-sim 200000
   --n-steps-per-sim 500000 --sample-every 50000`, i.e. `n_ref_states=10`), run-name
   `smoke-aptfi-ff50`. See `update.md` for the outcome recorded at the end of this run.

## Descriptor toolkit — now vendored locally (2026-08-01)

`descriptors_vendor/` bundles `shape_tracker.py` + the five `{adi,sfi,vfi,tfi,ffi}_analysis.py` scripts,
byte-identical to `/ds/students/go34rit_ege_baris_acar/Thesis/Descriptors/` (`shape_tracker.py` only ever
shells out to these five, resolving them relative to its own file location, so all six must be co-located
— a bare copy of `shape_tracker.py` elsewhere cannot run). `--descriptors-root` now defaults to this
fork's own `descriptors_vendor/` (`Path(__file__).resolve().parent / "descriptors_vendor"`) instead of the
previously-stale, nonexistent `/home/go34rit/Thesis/Descriptors` default — the same class of issue as the
two entries below, but this one is now fixed rather than merely flagged. `analyses/run_descriptor_subparams.sh`
is unaffected: it already pointed at the correct external absolute path directly, bypassing `shape_tracker.py`
entirely. See root [update.md](../update.md) and [code_changes.md](../code_changes.md), 2026-08-01 entries,
for the full record.

## Known copy-artifact (not fixed, out of scope)

`build_synthtube.py`'s hardcoded output paths still point at
`targets/ff_synthtube_*` (inherited verbatim from the since-deleted base fork). This
script is not called by anything in Phases 0–7 and was left untouched to keep the diff focused (R4.5).
If regenerating synthetic tube targets from this fork, redirect `OUT_DIR`/`OUT_DIR_AXIAL` first.

`targets/ff_step0_1200/ff1200_303K.yaml`'s `template_dir` points at
`/home/go34rit/Thesis/EvalMARTINI3_ShortPeptides/simulations/FF/step0` — a pre-existing path (inherited
from the base fork, not introduced here) that predates a filesystem reorganization; the equivalent data
now lives under `/ds/students/go34rit_ege_baris_acar/Thesis/EvalMARTINI3_ShortPeptides/...`. Not fixed
here (out of scope, and the 1200-FF target isn't exercised by the Phase-7 smoke test) — flag before
launching any 1200-FF run.

## Question (f) — out of scope

Charges, σ, and the 3-group split are unchanged (still only the 3 grouped LJ-ε scales train). Per the
plan, expanding the trainable parameter space is explicitly deferred.

## Running

Same CLI as the base fork's `opt_wet_m3.py` (`--help` for the full flag list); point
`--targets-dir` at this fork's `targets/ff_step3_50` (50-FF pre-screen, Tier 0+1) or
`targets/ff_step0_1200` (Tier 2 promoted). Heavy production runs (50M-step references, 100 iterations)
need explicit user sign-off (R5.3) — see `plan.md` Appendix A §A.7 Phase 8 for the intended
run order (50-FF pre-screen → 1200/1600 → from-scratch test sim → descriptor/subparameter comparison
against the `real_md_tubes`/`ff21E_1200` atlas).

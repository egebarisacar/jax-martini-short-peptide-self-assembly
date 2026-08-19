---
id: WEEK-README-2026-08-03
type: index
status: complete
---

# Week of 2026-08-03 — FF self-assembly in Martini

Everything the week produced, and where it lives. Start here.

## Read in this order

| | |
|---|---|
| [RESULTS.md](RESULTS.md) | Every measurement, with its protocol and its limitations. The archive. |
| [report/report.pdf](report/report.pdf) | 57 pages, 43 figures embedded and explained. Rebuild: `report/build.sh` |
| [FF_martini_seminar_04082026.pptx](FF_martini_seminar_04082026.pptx) | 24 slides, figures only |
| [SPEAKER_NOTES.md](SPEAKER_NOTES.md) | What to say on each slide, then the same campaign task by task |
| [FIGURES.md](FIGURES.md) | All 55 figures, one quantity each, indexed by the question they answer |

## ⚑ The follow-up talk (10.08.2026)

This week's campaign produced an objection and a set of candidate targets. What was done about them
is a second deck, built the same way and living beside this one:

| | |
|---|---|
| [FF_martini_seminar_v2_dimer_PMF.pptx](FF_martini_seminar_v2_dimer_PMF.pptx) | **36 slides.** The optimisation target replaced, the new fork built, checked and run |
| [SPEAKER_NOTES_V2.md](SPEAKER_NOTES_V2.md) | Slide by slide, then the design questions and their answers |
| `make_slides_v2.py` | Builds both of the above from one source |

It covers: why the target changed; whether the equilibration objection is actually answered
(slides 8–11, and the long-form answer in the notes); the five checks run before any code was
written; the campaign result; and the two-starting-point experiment that tests whether the
measurement — rather than the starting guess — determined the answer.

Work it draws on, outside this folder:
[../plan_FF_PMF.md](../plan_FF_PMF.md) (the plan),
[../phase0_preflight/](../phase0_preflight/) (the checks),
[../FF_self_assembly_PMF/](../FF_self_assembly_PMF/) (the fork and its runs),
[../phase0_preflight/FINDINGS-2026-08-08-dimer-pmf-preflight.md](../phase0_preflight/FINDINGS-2026-08-08-dimer-pmf-preflight.md) and
[../reports/dimer_pmf_fork/report.pdf](../reports/dimer_pmf_fork/report.pdf) (the write-ups).

## The five tasks, and where each one lives

| Task | Folder | Headline |
|---|---|---|
| Is the optimiser sampling equilibrium? | [01_optimizer_diagnostics/](01_optimizer_diagnostics/) | No. The reference ensemble drifts 190 → 77 nm² over 2.1 µs and never settles, yet 24 of 28 windows pass a local check. |
| Concentration vs cluster fraction | [04_concentration_scan/](04_concentration_scan/) | Martini 2.1 aggregates at every concentration; the two starting states differ by up to 0.57 after 200 ns, so the curve is not an equilibrium curve. |
| Dimerisation free energy | [03_dimer_free_energy/](03_dimer_free_energy/) · [06_atomistic_replication/](06_atomistic_replication/) | 25 windows over 0.30–1.50 nm. 2.1-E and 2.1-C identical (6.59 vs 6.51 kJ/mol); Martini 3 has no well at all (0.41 ± 0.08, below the noise floor) but a wall from 0.895 nm inward. Protocol systematic ≈ 1 kJ/mol. |
| Assembly free energy | [05_assembly_free_energy/](05_assembly_free_energy/) · [09_rg_umbrella_plumed/](09_rg_umbrella_plumed/) · [08_assembly_alternatives/](08_assembly_alternatives/) | −772 ± 9 kJ/mol for 120 FF. Radius of gyration turned out to be unusable; four other routes agree. |
| Martini 2.1 vs 3, unbiased | [02_unbiased_comparison/](02_unbiased_comparison/) | The side-chain and backbone shells collapse from 110 pm apart to 20 pm. Martini 3 makes 24 % fewer side-chain↔backbone contacts. |

Cross-task summary figures: [07_summary/](07_summary/).

## Scale

**266 completed umbrella windows** — 117 in-house dimer (39 × 3 force fields), **75 replication
(25 × 3)**, 48 monomer detachment (24 × 2), 26 PLUMED assembly (13 × 2 coordinates) — plus **48
unbiased concentration runs** at 200 ns, three 1.25 µs trajectories analysed, and 28 archived
reference trajectories re-analysed. **No production run failed.**

A 13-window radius-of-gyration attempt was abandoned before production because the coordinate is
ill-defined under periodic boundaries for unbonded molecules. That is a result, not a failure.

## Regenerating everything

```bash
conda activate jax-martini-gpu
python make_figures.py      # all 55 figures, into each task's own figures/
python make_slides.py       # the 04.08 deck and SPEAKER_NOTES.md, from one source
python make_slides_v2.py    # the 10.08 deck and SPEAKER_NOTES_V2.md, from one source
cd report && bash build.sh  # report.pdf
```

`make_slides_v2.py` needs the follow-up figures to exist first:

```bash
python ../phase0_preflight/make_report_figures.py
python ../phase0_preflight/make_seminar_figures.py
```

Biased runs that need PLUMED use a separate environment and binary — see
[09_rg_umbrella_plumed/](09_rg_umbrella_plumed/) and `build_gmx_plumed.sh`.

## What is not solid

- Everything is a single run. No repeats.
- Martini 2.1's saturation concentration sits at the box's one-molecule counting limit (0.65 mM), so
  it is a bound, not a value.
- The detachment free energy measures binding to a *restrained* aggregate, not a free one.
- The two all-atom reference values disagree by 8.6×, and one of them is internally inconsistent by
  2.9 kJ/mol between its own text and figure caption. No absolute dimer target can be set from them.
- The assembly free-energy curve covers part of the range and may not have reached its minimum.
- Reported dimer well *positions* are good to about ±0.1 nm — the bottom is flat over ~175 pm.
- The optimiser run behind task 0 is a documented test run; conclusions are about the method, not
  about diphenylalanine.

# phase0_preflight — checks run before building the `FF_self_assembly_PMF` fork

Everything here was produced on **2026-08-08**, before a line of the new fork was written.
Write-up: [../FINDINGS-2026-08-08-dimer-pmf-preflight.md](FINDINGS-2026-08-08-dimer-pmf-preflight.md).
Supervisor-facing PDF: [../reports/dimer_pmf_fork/report.pdf](../reports/dimer_pmf_fork/report.pdf).
Plan it feeds: [../plan_FF_PMF.md](../plan_FF_PMF.md).

## Two kinds of check

**A. No new simulation** — reuses the 39 Martini 3 umbrella windows already in
`equilibrium_measurements_2026_08/03_dimer_free_energy/`.

| Script | Question | Answer |
|---|---|---|
| `preflight_gradient_support.py` | do the ε groups correlate with the umbrella coordinate inside a window? | 0.2–0.38, but this is the **wrong** diagnostic — a stiff restraint pins `r` by design |
| `preflight_pmf_sensitivity.py` | does umbrella integration reproduce `gmx wham`? how far does a ±10 % ε step move the curve? | ✅ 0.22 kJ/mol rms; 0.7–3.4 kJ/mol with `N_eff/N` ≥ 0.80 |
| `preflight_routeA.py` | what does `SC3/TC3-Q3` — the one ε-reachable published tube-forming set, **not** the paper's best (`SC4/SC4-Q4`) — do to the curve, by reweighting? | 0.71 → 4.79 kJ/mol (superseded by the direct run below: 0.58 → 3.77) |
| `preflight_identifiability.py` | how many parameters can the curve determine? | ⚠️ **about one** — singular values 84.3 / 4.6 / 2.7 / 0.61 |
| `preflight_contacts.py` | can the SC↔BB contact share fix that? | the sensitivities are orthogonal (σ₂ 4.6 → 46.6) — but see B |

**B. New simulation** — protocol P\*, 31 windows × 3 force fields, ~11 min each.

```bash
bash run_pstar.sh                       # ~35 min total, CPU only
python analyse_pstar.py                 # umbrella integration -> pstar/pstar_results.json
python contact_share_pstar.py           # -> pstar/contact_share.json
python make_report_figures.py           # -> figures/
python make_pstar_tex.py                # -> ../reports/dimer_pmf_fork/pstar_*.tex
```

| | depth (kJ/mol) | position (nm) | SC↔BB contact share |
|---|---|---|---|
| Martini 2.1-E — the target | **7.24 ± 0.33** | 0.600 | 0.2690 |
| Martini 3 + Route-A ε multipliers | **3.77 ± 0.22** | 0.625 | 0.3269 |
| stock Martini 3 | **0.58 ± 0.14**, not a well | 1.050 | 0.2712 |

⚠️ **The result that changed the plan:** Martini 2.1-E and stock Martini 3 have the *same* dimer
contact share (0.2690 vs 0.2712), so that observable has no target at this scale and was removed from
the loss. It moves to the many-body stage.

⚑ Success band for the fork, both endpoints measured under one protocol: **[5.50, 7.24] kJ/mol**.

## Notes

- `scale_epsilons.py` writes a copy of `martini_v3.0.0.itp` with grouped ε multipliers applied.
  **Bead types are never changed** — this is exactly the move the optimizer makes.
- `pstar/*/` (368 MB of trajectories) is gitignored; regenerate with `run_pstar.sh`.
- GROMACS used: `/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi`.

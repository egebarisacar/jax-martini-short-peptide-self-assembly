# 03_dimer_free_energy — Dimer PMF — in-house protocol

Umbrella sampling on the FF-FF **geometric-centre** distance, imposed with 1/m pull weights so the
same coordinate is biased in both force fields despite their different bead masses.

**Protocol** — 39 windows, 0.30 to 2.20 nm at 0.05 nm, k = 1000 kJ/mol/nm2, 150 ns per window,
20 ns discarded, box 7.77 nm, 303 K. `gmx wham` with a 200-sample Bayesian bootstrap, then
`refine_pmf.py` (trims 5 bins per side, references w(r) to an explicitly flat window).

**Results** — 7.80 +- 0.45 (2.1-E), 7.41 +- 0.43 (2.1-C), 0.55 +- 0.44 (Martini 3, unbound).

**Note** — `gmx wham` reports G(r), which contains the -2kT ln r volume term, so its minimum is
meaningless; only w(r) = G(r) + 2kT ln r is quoted. `anderson2018_reference.json` records the
published all-atom value with its exact quote and an internal inconsistency in that paper.

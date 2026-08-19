# 08_assembly_alternatives — Assembly thermodynamics without a bias

Two routes that need no PLUMED and no new simulation.

**`b22_virial.py`** — the osmotic second virial coefficient, an integral over the dimer PMFs
already measured: B22 = -2pi Int [exp(-w/kT) - 1] r^2 dr over 0.48 to 1.52 nm, hard core below.
Results: -16.90 +- 0.35 (2.1-E), -15.82 +- 0.36 (2.1-C), **+0.38 +- 0.04** (Martini 3). The sign
separates them — in Martini 3 two FF molecules push each other apart on balance. Strictly
two-body, so it cannot distinguish an ordered tube from a shapeless blob.

**`oligomer_free_energy.py`** — cluster-size histograms from the unbiased runs at N = 15, 30, 60,
converted to a standard-state association constant so the ideal translational entropy cancels.
Martini 3 gives the same answer at all three concentrations (spread 0.3 kJ/mol); Martini 2.1 does
not (spread 3.3). Since the concentration dependence was already removed, that residual spread is
the non-equilibrium behaviour of task 0 reappearing in a different observable.

Reversibility is checked, not assumed: a cluster size is only reported if it was entered **and**
left often enough. Martini 2.1 passes only to n = 2, Martini 3 to n = 4.

# 05_assembly_free_energy — Monomer detachment, and the seed-stability test

**Detachment PMF** — one FF pulled off an 80-molecule aggregate carved from a real trajectory,
backbone restrained at 1000 kJ/mol/nm2. 24 windows, 2.70 to 5.00 nm, k = 1000, 50 ns each, 10 ns
discarded, 303 K. Result: 20.47 +- 0.21 kJ/mol (2.1-E) against at least 4.66 (Martini 3); 16.3 at
the matched separation.

**The unplanned test** — the *same* carved aggregate handed to both force fields, unrestrained,
5 ns. Martini 2.1-E keeps 80/80 in one cluster; Martini 3 breaks it into 13 pieces, largest 6/80.
Dissolving an existing aggregate crosses no nucleation barrier, so this shows Martini 3's problem
is thermodynamic, not kinetic. Cost: 5 ns.

**Matched comparison** — both force fields on the same restrained aggregate at nearly the same
total contact count (38.3 vs 40.7 per molecule), leaving composition as the only difference:
Martini 3 makes **24 % fewer side-chain-to-backbone contacts**, which is the one interaction group
the optimiser currently cannot adjust.

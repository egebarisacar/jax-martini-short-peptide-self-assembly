# 04_concentration_scan — Concentration vs largest cluster fraction

48 unbiased runs: 8 concentrations x 2 starting states x 3 force fields, 200 ns each.

**Protocol** — box held **fixed at 14.0 nm** so concentration is the only axis that moves.
N = 15 to 660 FF, 9.6 to 448 mM. Every concentration run from randomly placed molecules **and**
from a preformed seed carved out of a real aggregated trajectory. 303 K, 1 bar, cluster cutoff
0.60 nm.

**Scripts** — `build_conc_systems.py`, `extract_seeds.py`, `run_chain.sh`, `analyse_conc.py`,
`csat.py`.

**Findings** — Martini 2.1 aggregates at every concentration; the two starts differ by up to 0.57
after 200 ns, so this is not an equilibrium curve. Free monomer does converge:
c_sat <= 1.14 mM (2.1-E), <= 1.71 (2.1-C), >= 77 (Martini 3), a transfer free-energy difference of
at least 10.6 kJ/mol.

**Cutoff** — `cutoff_sensitivity.json`: 0.60 nm is the conventional Martini contact distance, not
taken from these RDFs. Recomputing at 0.50 to 0.80 nm does not move the aggregating force fields
at all.

# 09_rg_umbrella_plumed — The assembly free energy, actually biased

The task asked for a bias on the radius of gyration or the SASA. Stock GROMACS biases only
geometric pull coordinates, so PLUMED 2.10.1 was patched into GROMACS 2025.0 and rebuilt from
source (`../build_gmx_plumed.sh`, conda env `gmx-plumed`, ~25 min at -j 8).

⚠️ **Two run-time gotchas** — PLUMED refuses to run under thread-MPI with more than one rank, so
every window needs `-ntmpi 1`; and `grompp -n` fails on an index file copied from another system,
so the flag is dropped.

**Radius of gyration does not work here, and that is a result.** Measured on real frames, 120 FF
in a 13.7 nm box: 5.45 to 34.06 nm depending on force field and starting point. The molecules
share no bonds, so PLUMED's `WHOLEMOLECULES` has no bond graph to walk and cannot join them across
periodic images; `GYRATION` then measures how the periodic copies are spread out. A restraint at
2.5 nm against an apparent 14.8 nm gave a 6e5 kJ/mol bias and the run exploded on step 1. The same
argument rules out SASA: PLUMED's surface-area tools assign radii per atom by element, and a
Martini bead stands for four heavy atoms. Recorded in `rg_pbc_finding.json`.

**What replaced it** — two coordinates that are sums over pair distances, so periodic boundaries
are fine: an intermolecular coordination number, and a peptide-water contact count as the CG
analogue of SASA (2166 assembled against 7085 dispersed, ratio 3.27, the same range the
aggregation-propensity target of 3.3-3.8 came from).

⚠️ **The windows cannot be combined with MBAR.** They wander by 24 while spaced 350 apart, so
there is no overlap. This is forced, not a bad choice of k: the free energy drops steeply, so a
soft spring cannot hold the target and a stiff one pins the window too tightly. `mean_force_pmf.py`
integrates the average force instead, which needs no overlap.

**Results** — coordination: -772 +- 9 kJ/mol for the 120-molecule system, -6.43 per molecule.
Solvation: +1253 +- 13 kJ/mol to re-solvate, +10.45 per molecule, with the slope steepening as
water is added. Two independent coordinates, biased separately, agree from opposite directions.

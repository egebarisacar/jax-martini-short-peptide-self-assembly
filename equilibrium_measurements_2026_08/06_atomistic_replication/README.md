# 06_atomistic_replication — The atomistic dimer protocol, replicated in CG

A colleague's all-atom calculation and the in-house one differed in seven ways at once, so a
disagreement could not be attributed. This copies their protocol exactly in coarse grain.

**Matched** — 2 FF in water, box built at 5.11 nm so it NPT-relaxes to 4.90 nm (their 4.89),
300 K, 1 bar, 50 ps NVT + 100 ps NPT, k = 1000 kJ/mol/nm2, windows every 0.05 nm, 2 ns
equilibration + 20 ns production per window, MBAR after decorrelation, +2kT ln r Jacobian term,
plateau referencing.

**Forced deviations** — 20 fs timestep instead of 0.5 fs (total sampling matched instead); bead
distances instead of heavy-atom distances for the degeneracy diagnostic; mass-weighted centroid,
because that is what their code biases.

⚠️ **Extended 2026-08-04**: the range was 0.50 to 1.50 nm (21 windows) and now runs from **0.30 nm
(25 windows)**. Nothing else changed. 75 windows in total, none failed.

**Results** — 6.59 +- 0.28 (2.1-E), 6.51 +- 0.28 (2.1-C), 0.41 +- 0.08 (Martini 3, below the noise
floor). The extension moved no depth outside its error bar; what it added is the repulsive wall,
and it showed the reported well *position* is only good to about +-0.1 nm because the bottom is
flat over ~175 pm.

**Scripts** — `replicate.py` (build, equilibrate, steer, windows), `mbar_pmf.py` (MBAR plus a
bootstrap of the whole estimator and an explicit noise floor), `rep_degeneracy.py`.

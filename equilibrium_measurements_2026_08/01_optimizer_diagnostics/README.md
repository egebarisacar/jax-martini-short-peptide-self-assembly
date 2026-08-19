# 01_optimizer_diagnostics — Is the optimiser sampling equilibrium?

Tests the objection about the current setup, using the optimiser's own archived frames. No new
simulation.

**Scripts** — `t0_equilibration.py` (split-half drift test inside each reference window),
`t0_gradient_support.py` (covariance of each observable with each trainable group),
`t0_ap_numerator.py` (the aggregation-propensity numerator bug), `plot_t0.py`.

**Source run** — `output/phase8-ff50-prescreen-3Msteps-100iter`: 50 FF, 100 iterations, 28
resamples, 75 ns each (3e6 x 25 fs), 31 frames retained per reference ensemble, 303 K.

**Findings** — the ensemble falls 190 to 77 nm2 and is still falling at the last iteration; 24 of
28 windows nonetheless pass a within-window test (median |z| = 0.79); N_eff never crosses its
threshold; every morphology term in the loss correlates 0.37 or less with the parameters.

⚠️ This is a documented test run. The conclusions are about the estimator, not about FF, and the
gradient-support numbers are deliberately kept out of the talk.

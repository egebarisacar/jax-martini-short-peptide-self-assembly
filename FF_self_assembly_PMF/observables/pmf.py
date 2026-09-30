"""observables/pmf.py -- differentiable umbrella integration for the FF dimer PMF.

Pure jnp, no I/O. This is the fork's only top-down observable (plan_FF_PMF.md
SS3.3/SS3.4): DiffTRe reweights fixed umbrella-window frames exactly as in the AP
forks (the umbrella bias cancels identically inside a window -- SS3.2), and this
module turns the reweighted per-window moments of the pull coordinate r into a
differentiable free-energy curve w(r) via umbrella integration (Kaestner & Thiel,
J. Chem. Phys. 123, 144104, 2005).

The moment/force/integration formulas (reweighted_moments, umbrella_integration_pmf)
are transcribed verbatim from the already-validated numpy implementation in
before_the_optimizer/fork_design_checks/analyse_pstar.py::umbrella_integration -- do not re-derive them
(plan SS9 Phase 1). The Phase-1 exactness test checks this transcription reproduces
PMF_prework/before_the_optimizer/published_bead_swaps/umbrella_windows/pstar_results.json["m21E"]["w"] to < 0.01 kJ/mol.
"""
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp


def normalize_weights(weights, min_weight=1e-30):
    weights = jnp.asarray(weights, dtype=jnp.float64)
    weights = jnp.clip(weights, a_min=min_weight)
    return weights / jnp.sum(weights)


def effective_sample_size(weights):
    weights = normalize_weights(weights)
    return jnp.exp(-jnp.sum(weights * jnp.log(weights)))


def reweighted_moments(r_values, weights):
    """Step 1 (plan SS3.3): reweighted mean and variance of r within one window.

    mu_k(theta) = sum_i w_i r_i ; v_k(theta) = sum_i w_i (r_i - mu_k)^2
    """
    r_values = jnp.asarray(r_values, dtype=jnp.float64)
    weights = normalize_weights(weights)
    mu = jnp.dot(weights, r_values)
    v = jnp.dot(weights, (r_values - mu) ** 2)
    return mu, v


def local_mean_force(mu, var, n_k, centres, grid, k_umb, kT):
    """Steps 2-3 (plan SS3.3): per-window local mean force on a fixed grid,
    combined across windows by their (normalized) local sampling density.

    Variance floor: (0.2 * sigma_window)^2, sigma_window = sqrt(kT / k_umb) --
    identical to before_the_optimizer/fork_design_checks/analyse_pstar.py.
    """
    mu = jnp.asarray(mu, dtype=jnp.float64)
    var = jnp.asarray(var, dtype=jnp.float64)
    n_k = jnp.asarray(n_k, dtype=jnp.float64)
    centres = jnp.asarray(centres, dtype=jnp.float64)
    grid = jnp.asarray(grid, dtype=jnp.float64)

    var_floor = (0.2 * jnp.sqrt(kT / k_umb)) ** 2
    var = jnp.maximum(var, var_floor)

    dr = grid[None, :] - mu[:, None]
    local = dr / (var[:, None] / kT) - k_umb * (grid[None, :] - centres[:, None])
    p = (
        n_k[:, None]
        / jnp.sqrt(2 * jnp.pi * var[:, None])
        * jnp.exp(-(dr**2) / (2 * var[:, None]))
    )
    omega = p / jnp.maximum(p.sum(axis=0, keepdims=True), 1e-300)
    dAdr = (omega * local).sum(axis=0)
    return dAdr


def integrate_mean_force(dAdr, grid):
    """Cumulative trapezoid of dA/dr over the grid -> A(r_m), A(r_0) = 0."""
    grid = jnp.asarray(grid, dtype=jnp.float64)
    trapz_increments = 0.5 * (dAdr[1:] + dAdr[:-1]) * jnp.diff(grid)
    return jnp.concatenate([jnp.zeros((1,), dtype=jnp.float64), jnp.cumsum(trapz_increments)])


def jacobian_term(grid, kT, jacobian="radial"):
    """The +2 kT ln(r) volume-element term: G(r) -> w(r) = A(r) + 2 kT ln(r).
    Correct when r is a 3-D centre-to-centre separation between two molecules
    free in solution (the volume element available at separation r grows as
    r^2, plan_FF_PMF.md SS3.3/SS3.4) -- WRONG for a molecule pulled off
    a flat growth face along a fixed axis (Phase 11, crystal-growth PMF): the
    tube blocks most of the sphere, so there is no r^2 volume element to
    correct for. `jacobian="none"` returns zeros; default "radial" is
    byte-identical to this function's original, single-mode behaviour, so
    every pre-existing target (dimer, 80-mer) is unaffected.

    ⚑ CORRECTED 2026-09-13. This docstring used to cite Anderson, Lake &
    McCullagh 2018 as support for omitting the term, on the grounds that they
    "apply no such term either". True, and it does not carry the argument.
    They omit it because their ESTIMATOR does not contain it -- they integrate
    the measured physical mean force, which returns w(r) directly -- not
    because a centre-to-centre separation does without one. Their own curve has
    a global well at 6.25 A inside a 3-17.5 A range, which the uncorrected
    quantity cannot have. Our estimator is different: local_mean_force below is
    Kastner-Thiel umbrella integration, which estimates the derivative of
    -kT ln P(r) from the DISTRIBUTION of the coordinate, so the volume term is
    inside it and must be removed. The literature calls these the probabilistic
    and classical conventions; everything this project reports is classical.
    Jeon, Mills & Shell 2013 compute the same molecule's dimerisation curve and
    subtract "the ideal (i.e., noninteracting) part of the free energy,
    -kT ln 4 pi r^2" -- the same term. See reports/architecture_review/, the
    section "Why the free-energy curves carry a +2kT ln r term", and
    markdowns/important.md Q141. The geometric argument above stands on its
    own; the citation does not."""
    grid = jnp.asarray(grid, dtype=jnp.float64)
    if jacobian == "none":
        return jnp.zeros_like(grid)
    if jacobian != "radial":
        raise ValueError(f"jacobian must be 'radial' or 'none', got {jacobian!r}")
    return 2.0 * kT * jnp.log(grid)


def plateau_reference(w_raw, grid, plateau_lo, plateau_hi):
    """Reference w(r) to the mean over the flat plateau window."""
    grid = jnp.asarray(grid, dtype=jnp.float64)
    ref_mask = (grid >= plateau_lo) & (grid <= plateau_hi)
    return w_raw - jnp.mean(w_raw[ref_mask])


def umbrella_integration_pmf(mu, var, n_k, centres, grid, k_umb, kT, plateau_lo, plateau_hi, jacobian="radial"):
    """The full map theta -> w_theta(grid): steps 1(moments, computed by the
    caller)-4 of plan SS3.3, in one call. Transcribed verbatim from
    before_the_optimizer/fork_design_checks/analyse_pstar.py::umbrella_integration.

    `jacobian` selects the volume-element correction (see jacobian_term's own
    docstring): "radial" (default, byte-identical to every pre-Phase-11
    target) or "none" (Phase 11's crystal-growth PMF, a directional pull off
    a flat surface, not a 3-D separation between two free molecules).
    """
    dAdr = local_mean_force(mu, var, n_k, centres, grid, k_umb, kT)
    A = integrate_mean_force(dAdr, grid)
    w_raw = A + jacobian_term(grid, kT, jacobian)
    return plateau_reference(w_raw, grid, plateau_lo, plateau_hi)


def huber(x, delta):
    """Standard Huber loss: quadratic (0.5 x^2) for |x| <= delta, linear
    (delta * (|x| - 0.5 delta)) beyond -- so a single bad bin cannot dominate
    the gradient (plan SS3.4). `delta=0` degenerates to plain squares (the
    fallback the plan asks to log alongside the Huber form).
    """
    x = jnp.asarray(x, dtype=jnp.float64)
    if delta <= 0:
        return 0.5 * x**2
    abs_x = jnp.abs(x)
    quadratic = jnp.minimum(abs_x, delta)
    linear = abs_x - quadratic
    return 0.5 * quadratic**2 + delta * linear


def pmf_residual(w_theta, w_target, s_m, gamma_m, huber_delta=3.0):
    """L_pmf(theta) = sum_m gamma_m * huber_delta( (w_theta - w_target) / s_m )
    (plan SS3.4; fit-range slicing is the caller's responsibility -- w_theta,
    w_target, s_m and gamma_m must already be restricted to the fit grid).
    """
    resid = (w_theta - w_target) / s_m
    return jnp.sum(gamma_m * huber(resid, huber_delta))


def drift_loss(log_scales_by_group, lambda_by_group):
    """L_drift(theta) = sum_g lambda_g * (log s_g)^2 -- the asymmetric prior
    toward stock Martini 3 that breaks the pp/pw degeneracy (plan SS3.4/SS3.5).
    """
    total = jnp.asarray(0.0, dtype=jnp.float64)
    for group_name, log_scale in log_scales_by_group.items():
        total = total + lambda_by_group[group_name] * log_scale**2
    return total


def b22_from_pmf(w_theta, grid, kT, fit_lo, fit_hi):
    """B22 = -2 pi * integral[ (exp(-w/kT) - 1) r^2 dr ] over the fit range --
    a position-insensitive scalar diagnostic (plan SS3.4), logged, never
    optimized directly.
    """
    grid = jnp.asarray(grid, dtype=jnp.float64)
    mask = (grid >= fit_lo) & (grid <= fit_hi)
    g = grid[mask]
    integrand = (jnp.exp(-w_theta[mask] / kT) - 1.0) * g**2
    trapz = jnp.sum(0.5 * (integrand[1:] + integrand[:-1]) * jnp.diff(g))
    return -2.0 * jnp.pi * trapz


def depth_and_position(w_theta, grid, fit_lo, fit_hi):
    """Scalar diagnostics: depth = -min_r w(r), r* = argmin (honesty note:
    +-0.1 nm, plan SS3.4/SS4.3) -- logged and gated, never in the loss.
    """
    grid = jnp.asarray(grid, dtype=jnp.float64)
    mask = (grid >= fit_lo) & (grid <= fit_hi)
    w_fit = w_theta[mask]
    g_fit = grid[mask]
    idx = jnp.argmin(w_fit)
    return -w_fit[idx], g_fit[idx]


def noise_floor(depth_err, plateau_roughness, kT):
    """max(2 sigma, 3 x plateau roughness, kT) -- never take argmin of a flat
    PMF without this floor (important.md Q34.6).
    """
    return jnp.maximum(jnp.maximum(2.0 * depth_err, 3.0 * plateau_roughness), kT)


def fit_tolerance(bootstrap_err, floor_kJ=1.0):
    """s(r) = max(sigma_bootstrap(r), pmf_tolerance_kJ) (plan SS4.3). Used once
    at target-build time (Phase 2), not inside the training loop.
    """
    return jnp.maximum(jnp.asarray(bootstrap_err, dtype=jnp.float64), floor_kJ)

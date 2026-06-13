import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp


# The short-peptide self-assembly assessment paper reports the most tube-compatible
# FF systems in an AP window of roughly 3.3-3.8. The midpoint is the default scalar target.
FF_TUBE_AP_LOWER = 3.3
FF_TUBE_AP_UPPER = 3.8
FF_TUBE_AP_TARGET = 0.5 * (FF_TUBE_AP_LOWER + FF_TUBE_AP_UPPER)


def aggregation_propensity(initial_sasa, final_sasa, min_sasa=1e-12):
    initial_sasa = jnp.asarray(initial_sasa, dtype=jnp.float64)
    final_sasa = jnp.asarray(final_sasa, dtype=jnp.float64)
    safe_final_sasa = jnp.clip(final_sasa, a_min=min_sasa)
    return initial_sasa / safe_final_sasa


def normalize_weights(weights, min_weight=1e-30):
    weights = jnp.asarray(weights, dtype=jnp.float64)
    weights = jnp.clip(weights, a_min=min_weight)
    return weights / jnp.sum(weights)


def effective_sample_size(weights):
    weights = normalize_weights(weights)
    return jnp.exp(-jnp.sum(weights * jnp.log(weights)))


def reweighted_tail_mean_sasa(tail_sasa, tail_weights):
    tail_sasa = jnp.asarray(tail_sasa, dtype=jnp.float64)
    tail_weights = normalize_weights(tail_weights)
    return jnp.dot(tail_weights, tail_sasa)


def ap_squared_error(ap_value, target=FF_TUBE_AP_TARGET):
    ap_value = jnp.asarray(ap_value, dtype=jnp.float64)
    return (ap_value - target) ** 2


def ap_range_loss(ap_value, lower=FF_TUBE_AP_LOWER, upper=FF_TUBE_AP_UPPER):
    ap_value = jnp.asarray(ap_value, dtype=jnp.float64)
    below = jnp.maximum(lower - ap_value, 0.0)
    above = jnp.maximum(ap_value - upper, 0.0)
    return below**2 + above**2


def tail_window_start(n_frames, tail_fraction=0.1, min_tail_frames=5):
    if n_frames <= 0:
        raise ValueError("n_frames must be positive")
    if tail_fraction <= 0.0 or tail_fraction > 1.0:
        raise ValueError("tail_fraction must be in the interval (0, 1]")
    tail_count = max(min_tail_frames, int(round(n_frames * tail_fraction)))
    tail_count = min(tail_count, n_frames)
    return n_frames - tail_count
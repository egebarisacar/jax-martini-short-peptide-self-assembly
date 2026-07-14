"""observables/shape.py

In-repo (numpy/scipy) reimplementation of the TFI/VFI shape-descriptor
per-aggregate formulas and the plotter's size-weighted reduction, used by the
AP_TFI asphericity/sphericity/radial_std contrast loss.

Not JAX, and NOT in the gradient path: exactly like `base_group_energies` and
`descriptor_series` in opt_wet_m3.py, this module is evaluated ONCE per fixed
reference trajectory, on fixed frames. DiffTRe only ever differentiates the
Boltzmann importance weights w_i(theta); the clustering / eigendecomposition /
convex-hull code below runs on numpy arrays and never touches theta.

Formulas are copied (not re-derived) from the external Descriptors toolkit so
that reweighted values stay commensurable with the atlas in
descriptor_plots_all/**/last_frame_tables/last_frame_summary.csv:
  - asphericity, radial_std   <- Descriptors/tfi_analysis.py
      (compute_shape_anisotropy, perform_cylindrical_analysis, is_hollow_tube)
  - sphericity                <- Descriptors/vfi_analysis.py (compute_sphericity)
  - size-weighted-mean reduction over size-gated clusters
      <- FF_self_assembly_descriptors/analyses/plot_descriptor_subparams.py
         (_per_frame_reductions)

See plan_FF_self_assembly_AP_TFI.md SS6-SS8 for the design rationale, including
why a single fixed-cutoff clustering pass (mirroring TFI's own clustering) is
used for asphericity/radial_std/sphericity/extent_fraction alike, rather than
each descriptor's own bespoke clustering call.
"""

import numpy as np
from scipy.signal import argrelextrema
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, cKDTree

CLUSTER_CUTOFF_ANGSTROM = 6.0  # matches TFI's `fcluster(..., t=6.0)` / VFI's `query_pairs(6.0)`
SIZE_GATE = 50  # TFI's MIN_TUBE_SIZE; used uniformly for asph/radial_std/sphericity (plan SS6)

# vfi_analysis.py::compute_sphericity constants (copied verbatim)
MIN_ATOMS_SPHERICITY = 10
MIN_VOLUME_SPHERICITY = 100.0
MIN_SPHERICITY_THRESHOLD = 0.2
PERFECT_SPHERE_RATIO = (np.pi ** (1.0 / 3.0)) * 6.0 ** (2.0 / 3.0)

# Fallback scalars used when a frame has zero size-gated clusters (fully
# dispersed regime). These are deliberately the anti-tube fixed point (small
# round blob: asph~0, sph~1, no shell yet) rather than NaN, because DiffTRe's
# reweighted mean Sum_i w_i(theta) * O(x_i) is a plain dot product over ALL
# tail-window frames -- a single NaN frame would poison the whole reweighted
# scalar regardless of how small its weight is. Using a finite, physically
# meaningful "not a tube yet" placeholder keeps the series well-defined while
# the Tier-1 extent gate (SS4) suppresses its influence until real aggregates
# form. See plan SS6 (per-frame reductions) and report SS9.3 (temporal emergence).
FALLBACK_ASPHERICITY = 0.0
FALLBACK_RADIAL_STD = 0.0
FALLBACK_SPHERICITY = 1.0

SHAPE_SERIES_FIELDS = (
    "asphericity_swm",
    "radial_std_swm",
    "sphericity_swm",
    "extent_fraction",
    "dominant_fraction",
    "n_aggregates",
    "hollow_soft",
)


def _cluster_indices(positions, cutoff=CLUSTER_CUTOFF_ANGSTROM):
    """Single-linkage clustering at a fixed distance cutoff.

    Cutting a single-linkage dendrogram at height h yields exactly the
    connected components of the graph with edges at distance <= h, so this
    KD-tree + connected-components form (as vfi_analysis.py uses) gives the
    identical partition to tfi_analysis.py's
    `fcluster(linkage(positions, method='single'), t=cutoff, criterion='distance')`,
    while scaling far better on 1200/1600-FF systems (no O(N^2) linkage matrix).
    """
    n = positions.shape[0]
    if n == 0:
        return np.zeros(0, dtype=int), 0
    pairs = cKDTree(positions).query_pairs(cutoff, output_type="ndarray")
    if len(pairs) == 0:
        return np.arange(n), n
    rows = np.concatenate((pairs[:, 0], pairs[:, 1]))
    cols = np.concatenate((pairs[:, 1], pairs[:, 0]))
    data = np.ones(len(rows), dtype=bool)
    adjacency = csr_matrix((data, (rows, cols)), shape=(n, n))
    n_components, labels = connected_components(adjacency, directed=False)
    return labels, n_components


def _gyration_eigen(positions):
    centered = positions - positions.mean(axis=0)
    gyration_tensor = centered.T @ centered / len(centered)
    eigenvalues, eigenvectors = np.linalg.eigh(gyration_tensor)  # ascending order
    return eigenvalues, eigenvectors, centered


def _asphericity(eigenvalues):
    """Copy of tfi_analysis.py::compute_shape_anisotropy (asphericity term)."""
    ev = np.sort(eigenvalues)
    return float(1.0 - (2.0 * (ev[0] + ev[1]) / (2.0 * ev[2])))


def _radial_distances(centered, eigenvectors):
    """Copy of tfi_analysis.py::perform_cylindrical_analysis (radial part).

    `eigenvectors` come from the gyration tensor (ascending eigenvalues); the
    covariance matrix TFI actually diagonalizes there is `gyration_tensor *
    N/(N-1)` (a uniform scalar since `centered` is already zero-mean), so it
    shares the same eigenvectors -- reusing them here is exact, not approximate.
    """
    principal_axis = eigenvectors[:, -1]
    projections = centered - np.outer(centered @ principal_axis, principal_axis)
    return np.linalg.norm(projections, axis=1)


def _sphericity(positions):
    """Copy of vfi_analysis.py::compute_sphericity, including its floor conditions."""
    n = positions.shape[0]
    if n < MIN_ATOMS_SPHERICITY:
        return 0.0
    try:
        hull = ConvexHull(positions)
    except Exception:
        return 0.0
    if hull.volume < MIN_VOLUME_SPHERICITY:
        return 0.0
    sphericity = PERFECT_SPHERE_RATIO * (hull.volume ** (2.0 / 3.0)) / hull.area
    if sphericity < MIN_SPHERICITY_THRESHOLD:
        return 0.0
    return float(sphericity)


def _is_hollow(r, num_bins=50):
    """Copy of tfi_analysis.py::compute_radial_density + is_hollow_tube."""
    if r.size == 0:
        return False
    max_radius = r.max()
    if max_radius <= 0:
        return False
    try:
        bins = np.linspace(0, max_radius, num_bins)
        density, _ = np.histogram(r, bins=bins, density=True)
        density_smooth = np.convolve(density, np.ones(5) / 5, mode="same")
        maxima = argrelextrema(density_smooth, np.greater)[0]
        minima = argrelextrema(density_smooth, np.less)[0]
        if len(maxima) > 0 and len(minima) > 0:
            shell_peak = density_smooth[maxima[0]]
            core_min = density_smooth[minima[0]]
            if core_min < shell_peak * 0.5:
                return True
    except Exception:
        return False
    return False


def _per_cluster_geometry(positions):
    eigenvalues, eigenvectors, centered = _gyration_eigen(positions)
    asphericity = _asphericity(eigenvalues)
    r = _radial_distances(centered, eigenvectors)
    radial_std = float(np.std(r))
    sphericity = _sphericity(positions)
    hollow = _is_hollow(r)
    return asphericity, radial_std, sphericity, hollow


def compute_shape_frame(positions, size_gate=SIZE_GATE, cluster_cutoff=CLUSTER_CUTOFF_ANGSTROM):
    """Reduce one frame's peptide-bead positions to the per-frame contrast scalars.

    positions: (n_beads, 3) array (Angstrom) of ALL peptide beads for this
    frame (the BB/SC1/SC2/SC3 selection -- see `peptide_indices` in
    opt_wet_m3.py::load_selected_reference_data). Coordinates are used exactly
    as loaded by MDAnalysis (box-wrapped, no PBC unwrap), matching the external
    descriptor suite's own convention.

    Returns a dict with scalar fields (see SHAPE_SERIES_FIELDS):
      asphericity_swm, radial_std_swm, sphericity_swm -- size-weighted mean
          over size-gated (>= size_gate) clusters (mirrors
          analyses/plot_descriptor_subparams.py::_per_frame_reductions).
      extent_fraction   -- largest cluster size / total beads, over ALL
          clusters (no gate) -- the Tier-0 ADI-extent driver.
      dominant_fraction -- largest gated cluster size / sum of gated sizes;
          falls back to extent_fraction when no cluster passes the gate.
      n_aggregates      -- number of size-gated clusters.
      hollow_soft       -- bead-fraction of gated clusters classified hollow
          (boolean per cluster, TFI's own is_hollow_tube); 0.0 fallback.
    """
    positions = np.asarray(positions, dtype=np.float64)
    n_total = positions.shape[0]
    if n_total == 0:
        raise ValueError("compute_shape_frame received zero beads")

    labels, n_components = _cluster_indices(positions, cutoff=cluster_cutoff)
    sizes = np.array([int(np.sum(labels == c)) for c in range(n_components)], dtype=np.float64)
    largest_size = float(sizes.max()) if n_components > 0 else 0.0
    extent_fraction = largest_size / n_total

    gated_asph, gated_radial, gated_sph, gated_hollow, gated_sizes = [], [], [], [], []
    for cluster_id in range(n_components):
        size = sizes[cluster_id]
        if size < size_gate:
            continue
        cluster_positions = positions[labels == cluster_id]
        asph, radial, sph, hollow = _per_cluster_geometry(cluster_positions)
        gated_asph.append(asph)
        gated_radial.append(radial)
        gated_sph.append(sph)
        gated_hollow.append(1.0 if hollow else 0.0)
        gated_sizes.append(size)

    gated_sizes = np.asarray(gated_sizes, dtype=np.float64)
    n_gated = len(gated_sizes)
    total_gated = float(gated_sizes.sum()) if n_gated > 0 else 0.0

    if n_gated == 0 or total_gated <= 0:
        return {
            "asphericity_swm": FALLBACK_ASPHERICITY,
            "radial_std_swm": FALLBACK_RADIAL_STD,
            "sphericity_swm": FALLBACK_SPHERICITY,
            "extent_fraction": extent_fraction,
            "dominant_fraction": extent_fraction,
            "n_aggregates": 0.0,
            "hollow_soft": 0.0,
        }

    def _swm(values):
        return float(np.average(values, weights=gated_sizes))

    return {
        "asphericity_swm": _swm(gated_asph),
        "radial_std_swm": _swm(gated_radial),
        "sphericity_swm": _swm(gated_sph),
        "extent_fraction": extent_fraction,
        "dominant_fraction": float(gated_sizes.max() / total_gated),
        "n_aggregates": float(n_gated),
        "hollow_soft": float(np.sum(gated_sizes * np.asarray(gated_hollow)) / total_gated),
    }


def compute_shape_series(positions_over_frames, size_gate=SIZE_GATE, cluster_cutoff=CLUSTER_CUTOFF_ANGSTROM):
    """Vectorize compute_shape_frame over the leading (frame) axis.

    positions_over_frames: (n_frames, n_beads, 3) array of peptide-bead
    positions only.

    Returns dict[str, np.ndarray] of shape (n_frames,) -- the same shape of
    object as `descriptor_series` (descriptor_metrics.load_descriptor_series),
    so it slots into the existing DiffTRe reweighting plumbing unmodified.
    """
    positions_over_frames = np.asarray(positions_over_frames, dtype=np.float64)
    n_frames = positions_over_frames.shape[0]
    series = {name: np.empty(n_frames, dtype=np.float64) for name in SHAPE_SERIES_FIELDS}
    for frame_idx in range(n_frames):
        frame_result = compute_shape_frame(
            positions_over_frames[frame_idx], size_gate=size_gate, cluster_cutoff=cluster_cutoff
        )
        for name in SHAPE_SERIES_FIELDS:
            series[name][frame_idx] = frame_result[name]
    return series

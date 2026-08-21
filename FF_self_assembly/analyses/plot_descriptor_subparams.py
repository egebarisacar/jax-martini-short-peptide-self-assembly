#!/usr/bin/env python3
"""
plot_descriptor_subparams.py

Standalone plotter for the per-aggregate subparameter CSVs produced by the
5 modified *_analysis.py descriptor scripts.

CLI:
    plot_descriptor_subparams.py
        --descriptor-root <folder containing adi_results/ sfi_results/ ...>
        [--sim-label STR]
        [--out-subdir descriptor_subparameter_analysis]
        [--overview]

Output (written inside --descriptor-root/<out-subdir>/):
  <DESC>/<DESC>_<subparam>.csv            -- per-frame reductions (w/ p10/p90)
  <DESC>/<DESC>_<subparam>.png            -- clean single-axis time-series
  <DESC>/<DESC>_<bool>.csv/.png           -- pass-fraction for boolean flags
  <DESC>/<DESC>_n_aggregates.png          -- per-descriptor diagnostic
  <DESC>/<DESC>_dominant_fraction.png     -- per-descriptor diagnostic
  <DESC>/<DESC>_frame_diagnostics.csv     -- n_aggregates + dominant_fraction
  ADI/ADI_cluster_summary.csv
  ADI/ADI_cluster_sizes.png               -- largest/mean + p10-p90 band
  ADI/ADI_n_aggregates.png                -- diagnostic
  ADI/ADI_dominant_fraction.png           -- diagnostic
  descriptor_overview.png                 -- only with --overview
"""

import argparse
import glob
import os
import sys
import warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Thresholds (from important.md Q22/Q26-Q29)
# (op, value, unit_label)
# op: '<', '<=', '>', '>='  or None (no single-sided threshold)
# ---------------------------------------------------------------------------
THRESHOLDS = {
    'TFI': {
        'radial_std':         ('<',  12.0,  'Å'),
        'angular_uniformity': ('>',   0.04, ''),
        'tube_segment_ratio': ('>=',  0.5,  ''),
        'asphericity':        ('>',   0.5,  ''),
        'eigenvalue_ratio':   ('<',   0.30, ''),
    },
    'VFI': {
        'sphericity':         ('>=',  0.5,  ''),
        'hollowness':         ('>=',  0.05, ''),
        'asphericity':        ('<=',  1.1,  ''),
        'acylindricity':      ('<=',  2.5,  ''),
    },
    'FFI': {
        'shape_ratio1':       ('>=',  1.5,  ''),
        'shape_ratio2':       ('>=',  1.5,  ''),
        'mean_angle':         (None,  None, 'deg'),
        'std_angle':          ('<',   50.0, 'deg'),
        'fop':                (None,  0.1,  ''),    # |fop| > 0.1
    },
    'SFI': {
        'planarity_rmsd':     ('<',   0.9,  'Å'),
        'curvature_rmsd':     ('<',   2.0,  'Å'),
    },
    'ADI': {},
}

DESCRIPTOR_SPECS = {
    'ADI': {
        'pattern':       'adi_results/adi_subparams_*.csv',
        'size_col':      'size_beads',
        'gate_col':      None,
        'subparam_cols': [],
        'bool_cols':     [],
        'adi_special':   True,
    },
    'SFI': {
        'pattern':       'sfi_results/sfi_subparams_*.csv',
        'size_col':      'size_peptides',
        'gate_col':      None,
        'subparam_cols': ['planarity_rmsd', 'curvature_rmsd'],
        'bool_cols':     [],
        'adi_special':   False,
    },
    'TFI': {
        'pattern':       'tfi_results/tfi_subparams_*.csv',
        'size_col':      'size',
        'gate_col':      'passed_size_gate',
        'subparam_cols': ['radial_std', 'angular_uniformity', 'tube_segment_ratio',
                          'asphericity', 'eigenvalue_ratio'],
        'bool_cols':     ['hollow', 'is_tube'],
        'adi_special':   False,
    },
    'VFI': {
        'pattern':       'vfi_results/vfi_subparams_*.csv',
        'size_col':      'size',
        'gate_col':      'passed_size_gate',
        'subparam_cols': ['sphericity', 'hollowness', 'asphericity', 'acylindricity'],
        'bool_cols':     ['is_vesicle'],
        'adi_special':   False,
    },
    'FFI': {
        'pattern':       'ffi_results/ffi_subparams_*.csv',
        'size_col':      'size',
        'gate_col':      'passed_size_gate',
        'subparam_cols': ['shape_ratio1', 'shape_ratio2', 'mean_angle', 'std_angle', 'fop'],
        'bool_cols':     ['is_fiber'],
        'adi_special':   False,
    },
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -100.0, 100.0)))


def _soft_occupancy(sizes, vals, op, thr, total_beads):
    """
    Fraction of total_beads that softly passes the criterion.
    Uses a sigmoid centred on the threshold; scale=1 (Å or dimensionless).
    """
    if total_beads == 0 or len(vals) == 0 or op is None or thr is None:
        return float('nan')
    sign = +1.0 if op in ('<', '<=') else -1.0
    sig = _sigmoid(sign * (thr - vals))
    return float(np.sum(sizes * sig) / total_beads)


def _gate_mask(grp, gate_col):
    """Return boolean array: True where aggregate passed the official size gate."""
    if gate_col is None or gate_col not in grp.columns:
        return np.ones(len(grp), dtype=bool)
    return grp[gate_col].astype(str).str.lower().isin(['true', '1']).values


def _per_frame_reductions(df, size_col, subparam_col, op, thr, gate_col):
    """
    Compute per-frame reductions for one subparam column.
    Gated aggregates (passed_size_gate=True) are used for the headline metrics.
    All aggregates contribute to dominant_fraction and total beads for soft_occ.
    Returns a DataFrame with columns matching the CSV spec in plan.md §7.3.
    """
    rows = []
    for frame, grp in df.groupby('Frame', sort=True):
        sizes_all = grp[size_col].values.astype(float)
        vals_all  = grp[subparam_col].values.astype(float)

        gate  = _gate_mask(grp, gate_col)
        vals  = vals_all[gate & ~np.isnan(vals_all)]
        sizes = sizes_all[gate & ~np.isnan(vals_all)]

        n = len(vals)
        total_all = float(sizes_all.sum())

        sw_mean     = float(np.average(vals, weights=sizes)) if n > 0 and sizes.sum() > 0 else float('nan')
        largest_val = float(vals[np.argmax(sizes)]) if n > 0 else float('nan')

        rows.append({
            'Frame':                   int(frame),
            'size_weighted_mean':      sw_mean,
            'largest_value':           largest_val,
            'p10':                     float(np.percentile(vals, 10)) if n > 0 else float('nan'),
            'p90':                     float(np.percentile(vals, 90)) if n > 0 else float('nan'),
            'mean':                    float(np.nanmean(vals)) if n > 0 else float('nan'),
            'median':                  float(np.nanmedian(vals)) if n > 0 else float('nan'),
            'std':                     float(np.nanstd(vals)) if n > 0 else float('nan'),
            'min':                     float(np.nanmin(vals)) if n > 0 else float('nan'),
            'max':                     float(np.nanmax(vals)) if n > 0 else float('nan'),
            'n_aggregates':            int(n),
            'dominant_fraction':       float(sizes_all.max() / total_all) if total_all > 0 else float('nan'),
            'soft_occupancy_fraction': _soft_occupancy(sizes, vals, op, thr, total_all),
        })
    return pd.DataFrame(rows)


def _plot_subparam(red_df, subparam_col, desc, thr_spec, sim_label, out_path):
    """
    Per-subparam time-series: single y-axis.
    Shows p10-p90 band (faint), size-weighted-mean line (bold), thin largest
    line, and threshold with a very faint pass-region shade. No twin axis,
    no all-aggregate scatter. Legend ≤4 entries.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    all_data = np.array([])   # for pass-region range

    if not red_df.empty:
        frames  = red_df['Frame'].values
        sw_mean = red_df['size_weighted_mean'].values
        largest = red_df['largest_value'].values
        p10     = red_df['p10'].values
        p90     = red_df['p90'].values

        # Faint p10-p90 band
        valid_band = ~np.isnan(p10) & ~np.isnan(p90)
        if valid_band.any():
            ax.fill_between(frames[valid_band], p10[valid_band], p90[valid_band],
                            alpha=0.15, color='steelblue', label='p10–p90')

        # Size-weighted mean (bold headline)
        ax.plot(frames, sw_mean, color='navy', lw=2, label='size-weighted mean', zorder=5)

        # Largest aggregate (thin secondary)
        ax.plot(frames, largest, color='royalblue', lw=1, ls='--', label='largest aggregate', zorder=4)

        # Collect data range for pass-region computation
        pieces = [sw_mean[~np.isnan(sw_mean)], p10[~np.isnan(p10)], p90[~np.isnan(p90)]]
        pieces = [v for v in pieces if len(v) > 0]
        if pieces:
            all_data = np.concatenate(pieces)

    # Threshold line + very faint pass region
    if thr_spec is not None:
        op, thr, unit = thr_spec
        if op is not None and thr is not None:
            ax.axhline(thr, color='crimson', lw=1.5, ls=':',
                       label=f'threshold {thr}{(" " + unit) if unit else ""}', zorder=6)
            if len(all_data) > 0:
                lo = min(float(np.nanmin(all_data)) * 0.9, thr * 0.9)
                hi = max(float(np.nanmax(all_data)) * 1.1, thr * 1.1)
                if op in ('<', '<='):
                    ax.axhspan(lo, thr, alpha=0.04, color='limegreen', zorder=1)
                elif op in ('>', '>='):
                    ax.axhspan(thr, hi, alpha=0.04, color='limegreen', zorder=1)

    ax.set_xlabel('Frame')
    ylabel = subparam_col
    if thr_spec and thr_spec[2]:
        ylabel += f' ({thr_spec[2]})'
    ax.set_ylabel(ylabel)
    title = f'{desc} — {subparam_col}'
    if sim_label:
        title = f'{sim_label}  |  {title}'
    ax.set_title(title)
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)


# What each descriptor's own `size` column counts. SFI clusters PEPTIDES
# (`size_peptides`, one entry per molecule); ADI/TFI/VFI/FFI count BEADS
# (`n_atoms`). Every axis label that shows a size or a size-derived fraction
# must say which, because the two differ by the beads per molecule -- 8 for
# diphenylalanine -- and the descriptor CSVs do not make it obvious
# (important.md Q66.10, Q81).
SIZE_UNIT = {'ADI': 'beads', 'SFI': 'peptides', 'TFI': 'beads',
             'VFI': 'beads', 'FFI': 'beads'}


def _plot_diagnostics(red_df, desc, sim_label, out_dir):
    """
    Emit <ABBR>_frame_diagnostics.csv + <ABBR>_n_aggregates.png +
    <ABBR>_dominant_fraction.png. Called once per descriptor.

    `dominant_fraction` is largest/total in whatever unit this descriptor's own
    size column uses, so the y-axis label is built from SIZE_UNIT rather than
    hardcoded -- it used to read "beads" for SFI too, where it is peptides.
    """
    unit = SIZE_UNIT.get(desc, 'beads')
    diag_df = red_df[['Frame', 'n_aggregates', 'dominant_fraction']].copy()
    diag_df.to_csv(os.path.join(out_dir, f'{desc}_frame_diagnostics.csv'), index=False)

    for col, ylabel, color in [
        ('n_aggregates',    'Number of gated aggregates',               'darkorange'),
        ('dominant_fraction', f'Dominant fraction (largest/total {unit})', 'goldenrod'),
    ]:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(diag_df['Frame'], diag_df[col], color=color, lw=1.5)
        ax.set_xlabel('Frame')
        ax.set_ylabel(ylabel)
        title = f'{desc} — {col.replace("_", " ")}'
        if sim_label:
            title = f'{sim_label}  |  {title}'
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'{desc}_{col}.png'), dpi=120)
        plt.close(fig)

    print(f'  {desc}: frame_diagnostics.csv + n_aggregates.png + dominant_fraction.png')


def _plot_size_distribution(frames, largest, mean_vals, p10, p90,
                             ylabel, title_core, largest_label, mean_label,
                             sim_label, out_path):
    """Shared helper: largest/mean lines + faint p10-p90 band. Used by ADI and SFI."""
    fig, ax = plt.subplots(figsize=(10, 5))
    valid = ~np.isnan(p10) & ~np.isnan(p90)
    if valid.any():
        ax.fill_between(frames[valid], p10[valid], p90[valid],
                        alpha=0.15, color='steelblue', label='p10–p90')
    ax.plot(frames, largest,   color='navy',      lw=2, label=largest_label)
    ax.plot(frames, mean_vals, color='royalblue', lw=1, ls='--', label=mean_label)
    ax.set_xlabel('Frame')
    ax.set_ylabel(ylabel)
    title = title_core
    if sim_label:
        title = f'{sim_label}  |  {title}'
    ax.set_title(title)
    ax.legend(fontsize=8, loc='upper left')
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)


def _adi_plots(df, out_dir, sim_label, n_system_beads=None):
    """ADI special case: cluster sizes per frame are the subparam."""
    size_col = 'size_beads'
    rows = []
    for frame, grp in df.groupby('Frame', sort=True):
        sizes = grp[size_col].values.astype(float)
        total = sizes.sum()
        n = len(sizes)
        rows.append({
            'Frame':             int(frame),
            'n_aggregates':      n,
            'largest_size':      float(sizes.max()),
            'mean_size':         float(sizes.mean()),
            'p10_size':          float(np.percentile(sizes, 10)) if n > 0 else float('nan'),
            'p90_size':          float(np.percentile(sizes, 90)) if n > 0 else float('nan'),
            'std_size':          float(sizes.std()) if n > 1 else 0.0,
            'dominant_fraction': float(sizes.max() / total) if total > 0 else float('nan'),
            'total_beads':       float(total),
        })
    red_df = pd.DataFrame(rows)
    red_df.to_csv(os.path.join(out_dir, 'ADI_cluster_summary.csv'), index=False)

    # Cluster sizes (via shared helper)
    if not red_df.empty:
        _plot_size_distribution(
            frames=red_df['Frame'].values,
            largest=red_df['largest_size'].values,
            mean_vals=red_df['mean_size'].values,
            p10=red_df['p10_size'].values,
            p90=red_df['p90_size'].values,
            ylabel='Cluster size (beads)',
            title_core='ADI — cluster size distribution',
            largest_label='largest cluster (beads)',
            mean_label='mean cluster size',
            sim_label=sim_label,
            out_path=os.path.join(out_dir, 'ADI_cluster_sizes.png'),
        )

    # Diagnostic: n_aggregates + dominant_fraction (separate clean plots)
    for col, ylabel, color in [
        ('n_aggregates',      'Number of clusters',                        'darkorange'),
        ('dominant_fraction', 'Dominant fraction (largest/total beads)',   'goldenrod'),
    ]:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(red_df['Frame'], red_df[col], color=color, lw=1.5)
        ax.set_xlabel('Frame')
        ax.set_ylabel(ylabel)
        title = f'ADI — {col.replace("_", " ")}'
        if sim_label:
            title = f'{sim_label}  |  {title}'
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f'ADI_{col}.png'), dpi=120)
        plt.close(fig)

    # Total aggregated beads
    if not red_df.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(red_df['Frame'], red_df['total_beads'], color='navy', lw=1.5)
        ax.set_xlabel('Frame')
        ax.set_ylabel('Total aggregated beads')
        title = 'ADI — total aggregated beads'
        if sim_label:
            title = f'{sim_label}  |  {title}'
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'ADI_total_aggregated_beads.png'), dpi=120)
        plt.close(fig)

        # Optional aggregated fraction (only when --n-system-beads is given)
        if n_system_beads is not None and n_system_beads > 0:
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.plot(red_df['Frame'], red_df['total_beads'] / n_system_beads,
                    color='steelblue', lw=1.5)
            ax.set_xlabel('Frame')
            ax.set_ylabel('Aggregated bead fraction')
            ax.set_ylim(0, 1)
            title = 'ADI — aggregated bead fraction'
            if sim_label:
                title = f'{sim_label}  |  {title}'
            ax.set_title(title)
            ax.grid(True, alpha=0.25)
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, 'ADI_aggregated_fraction.png'), dpi=120)
            plt.close(fig)

    extra = ' + ADI_aggregated_fraction.png' if (n_system_beads is not None and not red_df.empty) else ''
    print(f'  ADI: cluster_summary.csv + cluster_sizes.png + n_aggregates.png + dominant_fraction.png + ADI_total_aggregated_beads.png{extra}  ({len(red_df)} frames)')
    return red_df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description='Plot descriptor subparameter CSVs')
    p.add_argument('--descriptor-root', required=True,
                   help='Folder containing adi_results/, sfi_results/, etc.')
    p.add_argument('--sim-label', default='',
                   help='Label prepended to plot titles')
    p.add_argument('--out-subdir', default='descriptor_subparameter_analysis',
                   help='Output subdirectory created inside --descriptor-root')
    p.add_argument('--overview', action='store_true', default=False,
                   help='Generate descriptor_overview.png (off by default)')
    p.add_argument('--n-system-beads', type=int, default=None,
                   help='Total beads in the system; enables ADI_aggregated_fraction.png')
    return p.parse_args()


def find_latest_csv(root, pattern):
    """Return the latest CSV matching glob pattern (sorted alphabetically on timestamp suffix)."""
    candidates = sorted(glob.glob(os.path.join(root, pattern)))
    return candidates[-1] if candidates else None


def main():
    args = parse_args()
    root = os.path.abspath(args.descriptor_root)
    if not os.path.isdir(root):
        sys.exit(f'ERROR: --descriptor-root does not exist: {root}')

    out_root = os.path.join(root, args.out_subdir)
    os.makedirs(out_root, exist_ok=True)

    sim_label = args.sim_label
    all_descs = ['ADI', 'SFI', 'TFI', 'VFI', 'FFI']
    loaded = {}

    # Load subparam CSVs
    for desc in all_descs:
        spec = DESCRIPTOR_SPECS[desc]
        csv_path = find_latest_csv(root, spec['pattern'])
        if csv_path is None:
            print(f'{desc}: no subparam CSV found at {os.path.join(root, spec["pattern"])} — skipping')
            continue
        df = pd.read_csv(csv_path, dtype=str)
        # Skip boolean columns so 'True'/'False' strings survive for _gate_mask / bool plots
        bool_like = set()
        if spec['gate_col']:
            bool_like.add(spec['gate_col'])
        bool_like.update(spec['bool_cols'])
        # Coerce numeric columns
        for col in df.columns:
            if col not in ('Frame', 'cluster_index', 'aggregate_index') and col not in bool_like:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        if df.empty or df.dropna(how='all').empty:
            reason = 'no aggregates met the size gate' if desc == 'FFI' else 'empty CSV'
            print(f'{desc}: subparam CSV is empty ({reason}) — skipping plots')
            continue
        df['Frame'] = df['Frame'].astype(int)
        loaded[desc] = df
        print(f'{desc}: loaded {len(df)} rows from {os.path.basename(csv_path)}')

    if not loaded:
        print('No subparam CSVs found — nothing to plot.')
        return

    # Per-descriptor processing
    ov_data = {}   # descriptor → red_df (ADI) or ov_cols dict (others) for overview

    for desc in all_descs:
        if desc not in loaded:
            continue
        df   = loaded[desc]
        spec = DESCRIPTOR_SPECS[desc]
        out_dir = os.path.join(out_root, desc)
        os.makedirs(out_dir, exist_ok=True)

        if spec['adi_special']:
            red_df = _adi_plots(df, out_dir, sim_label, n_system_beads=args.n_system_beads)
            ov_data[desc] = red_df
            continue

        size_col   = spec['size_col']
        gate_col   = spec['gate_col']
        thresholds = THRESHOLDS.get(desc, {})
        ov_cols    = {}
        first_red_df = None

        # Numeric subparameters — one clean figure each
        for col in spec['subparam_cols']:
            if col not in df.columns:
                print(f'  {desc}: column {col!r} missing in CSV — skipping')
                continue
            thr_spec = thresholds.get(col)
            op  = thr_spec[0] if thr_spec else None
            thr = thr_spec[1] if thr_spec else None

            red_df = _per_frame_reductions(df, size_col, col, op, thr, gate_col)
            red_df.to_csv(os.path.join(out_dir, f'{desc}_{col}.csv'), index=False)

            png = os.path.join(out_dir, f'{desc}_{col}.png')
            _plot_subparam(red_df, col, desc, thr_spec, sim_label, png)
            print(f'  {desc}/{col}: {len(red_df)} frames → {desc}_{col}.png')
            ov_cols[col] = red_df
            if first_red_df is None:
                first_red_df = red_df

        # Per-descriptor diagnostics (n_aggregates, dominant_fraction) — once per descriptor
        if first_red_df is not None:
            _plot_diagnostics(first_red_df, desc, sim_label, out_dir)

        # SFI: sheet-size distribution (analogous to ADI cluster sizes)
        if desc == 'SFI' and 'size_peptides' in df.columns:
            size_rows = []
            for frame, grp in df.groupby('Frame', sort=True):
                sizes = grp['size_peptides'].values.astype(float)
                sizes = sizes[~np.isnan(sizes)]
                n = len(sizes)
                if n == 0:
                    continue
                size_rows.append({
                    'Frame':                    int(frame),
                    'largest':                  float(sizes.max()),
                    'mean':                     float(sizes.mean()),
                    'p10':                      float(np.percentile(sizes, 10)),
                    'p90':                      float(np.percentile(sizes, 90)),
                    'n_sheets':                 n,
                    'total_peptides_in_sheets': float(sizes.sum()),
                })
            if size_rows:
                sfi_sz_df = pd.DataFrame(size_rows)
                sfi_sz_df.to_csv(os.path.join(out_dir, 'SFI_sheet_sizes.csv'), index=False)
                _plot_size_distribution(
                    frames=sfi_sz_df['Frame'].values,
                    largest=sfi_sz_df['largest'].values,
                    mean_vals=sfi_sz_df['mean'].values,
                    p10=sfi_sz_df['p10'].values,
                    p90=sfi_sz_df['p90'].values,
                    ylabel='Sheet size (peptides)',
                    title_core='SFI — sheet size (peptides)',
                    largest_label='largest sheet (peptides)',
                    mean_label='mean sheet size',
                    sim_label=sim_label,
                    out_path=os.path.join(out_dir, 'SFI_sheet_sizes.png'),
                )
                print(f'  SFI: sheet_sizes.csv + SFI_sheet_sizes.png  ({len(sfi_sz_df)} frames)')

        ov_data[desc] = ov_cols

        # Boolean flags (unchanged — already clean separate figures)
        for bool_col in spec['bool_cols']:
            if bool_col not in df.columns:
                continue
            rows = []
            for frame, grp in df.groupby('Frame', sort=True):
                sizes = grp[size_col].values.astype(float)
                flags = grp[bool_col].astype(str).str.lower().isin(['true', '1']).values
                n      = len(flags)
                n_pass = int(flags.sum())
                total  = float(sizes.sum())
                rows.append({
                    'Frame':         int(frame),
                    'n_total':       n,
                    'n_pass':        n_pass,
                    'pass_fraction': n_pass / n if n > 0 else float('nan'),
                    'bead_fraction': float(sizes[flags].sum() / total) if total > 0 else float('nan'),
                })
            bool_df = pd.DataFrame(rows)
            bool_df.to_csv(os.path.join(out_dir, f'{desc}_{bool_col}.csv'), index=False)

            if not bool_df.empty:
                fig, ax = plt.subplots(figsize=(9, 4))
                ax.plot(bool_df['Frame'], bool_df['pass_fraction'],
                        color='navy', lw=2, label='count fraction passing')
                ax.plot(bool_df['Frame'], bool_df['bead_fraction'],
                        color='royalblue', lw=1, ls='--', label='bead fraction passing')
                ax.set_ylim(-0.05, 1.15)
                ax.axhline(0.5, color='gray', lw=0.7, ls=':')
                ax.set_xlabel('Frame')
                ax.set_ylabel('Fraction passing')
                title = f'{desc} — {bool_col}'
                if sim_label:
                    title = f'{sim_label}  |  {title}'
                ax.set_title(title)
                ax.legend(fontsize=8)
                ax.grid(True, alpha=0.25)
                plt.tight_layout()
                plt.savefig(os.path.join(out_dir, f'{desc}_{bool_col}.png'), dpi=120)
                plt.close(fig)
                print(f'  {desc}/{bool_col}: → {desc}_{bool_col}.png')

    # Overview panel — only if --overview flag is set
    if args.overview:
        n_desc = len([d for d in all_descs if d in loaded])
        fig_ov, axes_ov = plt.subplots(n_desc, 1, figsize=(12, 4 * n_desc), squeeze=False)
        title_ov = 'Descriptor subparameter overview'
        if sim_label:
            title_ov += f' — {sim_label}'
        fig_ov.suptitle(title_ov, fontsize=12)

        row = 0
        for desc in all_descs:
            if desc not in loaded:
                continue
            ax = axes_ov[row, 0]
            spec = DESCRIPTOR_SPECS[desc]
            entry = ov_data.get(desc, {})

            if spec['adi_special']:
                if isinstance(entry, pd.DataFrame) and not entry.empty:
                    ax.plot(entry['Frame'], entry['largest_size'],
                            color='navy', lw=1.5, label='largest cluster (beads)')
                ax.set_title('ADI — largest cluster size')
            else:
                thresholds = THRESHOLDS.get(desc, {})
                for col, red_df in entry.items():
                    if not isinstance(red_df, pd.DataFrame) or red_df.empty:
                        continue
                    ax.plot(red_df['Frame'], red_df['size_weighted_mean'], lw=1.2, label=col)
                    thr_spec = thresholds.get(col)
                    if thr_spec and thr_spec[0] is not None and thr_spec[1] is not None:
                        ax.axhline(thr_spec[1], ls=':', lw=0.7, color='gray')
                ax.set_title(f'{desc} — size-weighted mean per subparam')

            ax.set_xlabel('Frame')
            ax.legend(fontsize=7, loc='best')
            ax.grid(True, alpha=0.25)
            row += 1

        plt.tight_layout()
        ov_path = os.path.join(out_root, 'descriptor_overview.png')
        plt.savefig(ov_path, dpi=120)
        plt.close(fig_ov)
        print(f'Overview panel → {ov_path}')


if __name__ == '__main__':
    main()

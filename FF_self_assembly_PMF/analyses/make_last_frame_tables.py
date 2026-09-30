#!/usr/bin/env python3
"""
make_last_frame_tables.py

For each descriptor, reads the latest *_subparams_*.csv, picks the max-size
aggregate per frame over a trailing --last-frames window, reduces each
subparameter to mean ± std, and renders one dark-card PNG per descriptor.

Output (inside --descriptor-root/<out-subdir>/last_frame_tables/):
  <DESC>_last_frame.png    dark-card value table
  <DESC>_last_frame.csv    machine-readable reductions
  last_frame_summary.csv   all descriptors combined

No title line is drawn above a table (user, 2026-09-13). The card opens with its one-line summary
(largest size, gate, verdict fraction, frame count); --sim-label no longer appears on it.

CLI:
    make_last_frame_tables.py
        --descriptor-root <folder with adi_results/ sfi_results/ ...>
        [--sim-label STR]
        [--last-frames N]       default 10
        [--out-subdir descriptor_subparameter_analysis]
"""

import argparse
import glob
import os
import sys
import warnings
from datetime import date

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# Import shared constants (sibling script in the same analyses/ directory)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_descriptor_subparams import THRESHOLDS, DESCRIPTOR_SPECS, find_latest_csv

# ── colour palette (from generate_descriptor_parameters_reference.py) ─────────
BG       = "#191926"
C_TITLE  = "#f0f0f5"
C_SUB    = "#8a8aa0"
C_HEADER = "#6fb6c9"
C_VAR    = "#5bbfc4"
C_VAL    = "#e8b84b"
C_CTRL   = "#bcbccb"
C_FOOT   = "#7a7a90"
C_SEP    = "#33334a"
C_PASS   = "#7fc7a8"   # green  ✓
C_FAIL   = "#e06c75"   # red    ✗
C_SKIP   = "#8a8aa0"   # grey  —

# ── column x-positions (normalised figure coords, left-aligned) ───────────────
_CX = [0.010, 0.250, 0.445, 0.590, 0.645]
_CH = ["Subparameter", "Value  (last N frames)", "Threshold", "Pass?", "Meaning"]

# ── descriptor metadata ───────────────────────────────────────────────────────
GATE_SIZE = {'ADI': 50,   'SFI': 5,   'TFI': 50,  'VFI': 30,  'FFI': 1000}
GATE_UNIT = {'ADI': 'beads', 'SFI': 'peptides',
             'TFI': 'beads', 'VFI': 'beads', 'FFI': 'beads'}

DESC_NAMES = {
    'ADI': 'Aggregation Degree Index',
    'SFI': 'Sheet Formation Index',
    'TFI': 'Tube Formation Index',
    'VFI': 'Vesicle Formation Index',
    'FFI': 'Fibre Formation Index',
}

# verdict col shown only in subtitle, not as a card row
VERDICT_COL = {'TFI': 'is_tube', 'VFI': 'is_vesicle', 'FFI': 'is_fiber'}

MEANINGS = {
    'TFI': {
        'radial_std':         'Radial position spread (→0 = cylindrical shell)',
        'angular_uniformity': 'Bead coverage around axis (→1 = uniform)',
        'tube_segment_ratio': 'Fraction of beads in tube-like segments',
        'asphericity':        'Elongation (>0.5 = rod-like)',
        'eigenvalue_ratio':   'I_major/I_minor ratio (< 0.3 = thin tube)',
        'hollow':             'Interior void — must be True for is_tube',
    },
    'VFI': {
        'sphericity':         'Isoperimetric ratio (→1 = sphere)',
        'hollowness':         'Interior void fraction',
        'asphericity':        'Gyration elongation (≤1.1 = near-spherical)',
        'acylindricity':      'Gyration anisotropy (≤2.5)',
    },
    'FFI': {
        'shape_ratio1':       'l3/l2 eigenvalue ratio (≥1.5 = elongated)',
        'shape_ratio2':       'l2/l1 ratio (≥1.5 = rod-like)',
        'mean_angle':         'Mean peptide orientation vs axis (°)',
        'std_angle':          'Std of orientation angles (aligned < 50°)',
        'fop':                'Fiber order parameter (|fop| > 0.1 = ordered)',
    },
    'SFI': {
        'sheet_size':         'Sheet size in peptides (gate ≥5)',
        'planarity_rmsd':     'Plane-fit RMSD — paper threshold, UNUSED',
        'curvature_rmsd':     'Quadratic RMSD — paper threshold, UNUSED',
    },
    'ADI': {
        'largest_cluster_size': 'Largest connected component (beads)',
        'adaptive_cutoff':      'Adaptive RDF cutoff distance (Å)',
    },
}


# ── data helpers ──────────────────────────────────────────────────────────────

def _load_window(root, spec, n_frames):
    """Load latest subparam CSV, keep last n_frames distinct frames.

    Returns (df_window, None) or (None, reason_str).
    """
    csv_path = find_latest_csv(root, spec['pattern'])
    if csv_path is None:
        return None, f"no CSV at {spec['pattern']}"
    df = pd.read_csv(csv_path, dtype=str)
    if df.empty:
        return None, "empty CSV"

    # Keep boolean columns as strings so gate/flag parsing works
    bool_like = set()
    if spec['gate_col']:
        bool_like.add(spec['gate_col'])
    bool_like.update(spec['bool_cols'])
    for col in df.columns:
        if col not in ('Frame', 'cluster_index', 'aggregate_index') and col not in bool_like:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    df['Frame'] = pd.to_numeric(df['Frame'], errors='coerce')
    df = df.dropna(subset=['Frame'])
    if df.empty:
        return None, "no valid frame numbers"
    df['Frame'] = df['Frame'].astype(int)

    all_frames = sorted(df['Frame'].unique())
    window_frames = all_frames[-n_frames:]
    return df[df['Frame'].isin(window_frames)].copy(), None


def _pick_largest_per_frame(df_window, spec):
    """Per frame, pick the max-size aggregate (gate-passers first if gate exists).

    Returns a DataFrame with one row per frame and a '_size' helper column.
    """
    size_col = spec['size_col']
    gate_col = spec['gate_col']
    rows = []
    for frame, grp in df_window.groupby('Frame', sort=True):
        if gate_col and gate_col in grp.columns:
            passed = grp[grp[gate_col].astype(str).str.lower().isin(['true', '1'])]
            below_gate = len(passed) == 0
            pool = grp if below_gate else passed
        else:
            pool = grp
            below_gate = False

        sizes = pool[size_col].values.astype(float)
        valid = ~np.isnan(sizes)
        if not valid.any():
            continue
        idx = int(np.argmax(sizes[valid]))
        src = pool.iloc[np.where(valid)[0][idx]]
        rd = {'Frame': int(frame), '_below_gate': below_gate,
              '_size': float(sizes[valid][idx])}
        for col in pool.columns:
            if col not in ('cluster_index', 'aggregate_index', 'Frame'):
                rd[col] = src[col]
        rows.append(rd)
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def _fmt(mean, std=None, decimals=3, unit=''):
    """Format mean ± std with optional unit; returns 'n/a' for NaN."""
    if mean is None or (isinstance(mean, float) and np.isnan(mean)):
        return 'n/a'
    s = f"{mean:.{decimals}f}"
    if std is not None and not np.isnan(std) and std > 1e-9:
        s += f" ± {std:.{decimals}f}"
    if unit:
        s += f" {unit}"
    return s


def _pass_check(desc, subparam, value):
    """Return (pass_str, pass_color, threshold_str) for a numeric mean value."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return 'n/a', C_SKIP, '—'

    # fop uses |value| > 0.1 (special asymmetric threshold)
    if subparam == 'fop':
        passes = abs(value) > 0.1
        return ('✓', C_PASS, '|fop| > 0.1') if passes else ('✗', C_FAIL, '|fop| > 0.1')

    # SFI planarity/curvature: thresholds exist in literature but are UNUSED
    if desc == 'SFI' and subparam in ('planarity_rmsd', 'curvature_rmsd'):
        ts = THRESHOLDS.get('SFI', {}).get(subparam)
        if ts:
            op, thr, unit = ts
            u = f' {unit}' if unit else ''
            thr_str = f'{op} {thr}{u}  (UNUSED)'
        else:
            thr_str = '—  (UNUSED)'
        return '—', C_SKIP, thr_str

    ts = THRESHOLDS.get(desc, {}).get(subparam)
    if ts is None:
        return '—', C_SKIP, '—'
    op, thr, unit = ts
    if op is None or thr is None:
        u = f' ({unit})' if unit else ''
        return '—', C_SKIP, f'—{u}'

    u = f' {unit}' if unit else ''
    thr_str = f'{op} {thr}{u}'
    if   op == '<':    passes = value < thr
    elif op == '<=':   passes = value <= thr
    elif op == '>':    passes = value > thr
    elif op == '>=':   passes = value >= thr
    else:              return '—', C_SKIP, thr_str

    return ('✓', C_PASS, thr_str) if passes else ('✗', C_FAIL, thr_str)


# ── card renderer ─────────────────────────────────────────────────────────────

def render_value_card(out_path, title, subtitle, rows, footer):
    """Render a dark-card PNG.

    rows: list of (subparam, value_str, threshold_str, pass_str, pass_color, meaning)
    subtitle: may contain \\n for a second line.
    title: accepted for the existing callers and not drawn (user, 2026-09-13).
    """
    n = len(rows)
    row_h, top_pad, bot_pad = 0.34, 1.36, 0.85
    fig_h = max(top_pad + n * row_h + bot_pad, 3.0)

    fig = plt.figure(figsize=(16.0, fig_h), dpi=110)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')

    def yf(inch_from_top):
        return 1.0 - inch_from_top / fig_h

    # Summary line (one or two lines); there is no title above it.
    for i, line in enumerate(subtitle.split('\n')):
        ax.text(0.5, yf(0.38 + i * 0.34), line, color=C_SUB, fontsize=9.5,
                style='italic', ha='center', va='center', family='monospace')

    # Column headers
    yhead = yf(1.01)
    for hdr, x in zip(_CH, _CX):
        ax.text(x, yhead, hdr, color=C_HEADER, fontsize=10.0, fontweight='bold',
                ha='left', va='center', family='monospace')
    ax.plot([0.008, 0.992], [yf(1.19)] * 2, color=C_SEP, lw=1.2)

    # Data rows
    for i, (subparam, value_str, threshold_str, pass_str, pass_color, meaning) in enumerate(rows):
        yc = yf(top_pad + (i + 0.5) * row_h)
        ax.text(_CX[0], yc, subparam,       color=C_VAR,      fontsize=9.4, ha='left', va='center', family='monospace', fontweight='bold')
        ax.text(_CX[1], yc, value_str,      color=C_VAL,      fontsize=9.2, ha='left', va='center', family='monospace', fontweight='bold')
        ax.text(_CX[2], yc, threshold_str,  color=C_HEADER,   fontsize=9.0, ha='left', va='center', family='monospace')
        ax.text(_CX[3], yc, pass_str,       color=pass_color, fontsize=10.0, ha='left', va='center', family='monospace', fontweight='bold')
        ax.text(_CX[4], yc, meaning,        color=C_CTRL,     fontsize=8.8, ha='left', va='center', family='monospace')
        ax.plot([0.008, 0.992], [yf(top_pad + (i + 1) * row_h)] * 2, color=C_SEP, lw=0.5, alpha=0.55)

    # Footer
    ax.plot([0.008, 0.992], [yf(fig_h - bot_pad + 0.10)] * 2, color=C_SEP, lw=1.0)
    ax.text(0.5, yf(fig_h - bot_pad + 0.45), footer, color=C_FOOT, fontsize=8.2,
            style='italic', ha='center', va='center', family='monospace')

    fig.savefig(out_path, facecolor=BG, bbox_inches=None)
    plt.close(fig)


# ── per-descriptor table generation ──────────────────────────────────────────

def _empty_card(png_path, desc, sim_label, n_frames, reason):
    """Render a minimal card when no data is available."""
    if desc == 'FFI':
        msg = f'FFI inactive at this scale  (no aggregates ≥ {GATE_SIZE["FFI"]} beads)'
        note = f'FFI active only at ≥125-FF scale ({GATE_SIZE["FFI"]}-bead gate)'
    else:
        msg = f'{desc}: {reason}'
        note = 'no subparam CSV found or CSV empty'
    rows = [('(inactive)', msg, '—', '—', C_SKIP, note)]
    title = f"{sim_label}  ·  {desc} — {DESC_NAMES[desc]}"
    subtitle = f"largest-shape values (last {n_frames} frames)  |  {msg}"
    footer = f"no data available  |  {date.today().isoformat()}"
    render_value_card(png_path, title, subtitle, rows, footer)


def make_desc_table(root, desc, spec, sim_label, n_frames, png_path, csv_path):
    """Process one descriptor; write PNG + CSV; return list of csv-row dicts."""
    footer = (
        "Q30: identity of largest shape may swap frame-to-frame — ±std reflects "
        f"both noise and identity swaps  |  {date.today().isoformat()}"
    )

    # ── ADI (special: only cluster sizes + optional cutoff txt) ────────────
    if spec['adi_special']:
        df_win, reason = _load_window(root, spec, n_frames)
        if df_win is None or df_win.empty:
            _empty_card(png_path, desc, sim_label, n_frames, reason or 'empty')
            return []

        sizes = []
        for _, grp in df_win.groupby('Frame', sort=True):
            vals = grp['size_beads'].values.astype(float)
            valid = ~np.isnan(vals)
            if valid.any():
                sizes.append(float(np.max(vals[valid])))
        if not sizes:
            _empty_card(png_path, desc, sim_label, n_frames, 'no valid size rows')
            return []

        n = len(sizes)
        sm = float(np.nanmean(sizes))
        ss = float(np.nanstd(sizes)) if n > 1 else 0.0
        gate, unit = GATE_SIZE['ADI'], GATE_UNIT['ADI']
        passes = sm >= gate
        ps_str = '✓' if passes else '✗'
        ps_col = C_PASS if passes else C_FAIL

        card_rows = [('largest_cluster_size',
                      _fmt(sm, ss, 1, unit),
                      f'>= {gate} {unit}',
                      ps_str, ps_col,
                      MEANINGS['ADI']['largest_cluster_size'])]
        csv_rows = [{'descriptor': 'ADI', 'subparameter': 'largest_cluster_size',
                     'value_mean': sm, 'value_std': ss, 'threshold_op': '>=',
                     'threshold_value': gate, 'unit': unit, 'pass': ps_str,
                     'n_frames': n, 'largest_size_mean': sm, 'largest_size_std': ss}]

        # Optional adaptive cutoff from txt file
        cutoff_files = sorted(
            glob.glob(os.path.join(root, 'adi_results', 'adi_adaptive_cutoff_*.txt')))
        if cutoff_files:
            try:
                cutoff = float(open(cutoff_files[-1]).read().strip())
                card_rows.append(('adaptive_cutoff', f'{cutoff:.3f} Å',
                                  '—', '—', C_SKIP, MEANINGS['ADI']['adaptive_cutoff']))
                csv_rows.append({'descriptor': 'ADI', 'subparameter': 'adaptive_cutoff',
                                 'value_mean': cutoff, 'value_std': 0.0,
                                 'threshold_op': '', 'threshold_value': '', 'unit': 'Å',
                                 'pass': '—', 'n_frames': n,
                                 'largest_size_mean': sm, 'largest_size_std': ss})
            except Exception:
                pass

        title = f"{sim_label}  ·  ADI — {DESC_NAMES['ADI']}"
        subtitle = (f"mean largest cluster: {_fmt(sm, ss, 1, unit)}"
                    f"  |  gate ≥{gate} {unit}  |  {n} frames")
        render_value_card(png_path, title, subtitle, card_rows, footer)
        pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
        return csv_rows

    # ── Standard descriptors (SFI, TFI, VFI, FFI) ─────────────────────────
    df_win, reason = _load_window(root, spec, n_frames)
    if df_win is None or df_win.empty:
        _empty_card(png_path, desc, sim_label, n_frames, reason or 'empty')
        return []

    picked = _pick_largest_per_frame(df_win, spec)
    if picked.empty:
        _empty_card(png_path, desc, sim_label, n_frames, 'no rows after frame reduction')
        return []

    n = len(picked)
    size_mean = float(np.nanmean(picked['_size']))
    size_std  = float(np.nanstd(picked['_size'])) if n > 1 else 0.0
    unit_s, gate_s = GATE_UNIT[desc], GATE_SIZE[desc]

    card_rows = []
    csv_rows = []

    # SFI: add sheet_size row (the size is the primary gate subparam)
    if desc == 'SFI':
        passes_sz = size_mean >= gate_s
        ps_str = '✓' if passes_sz else '✗'
        ps_col = C_PASS if passes_sz else C_FAIL
        card_rows.append(('sheet_size',
                          _fmt(size_mean, size_std, 1, unit_s),
                          f'>= {gate_s} {unit_s}',
                          ps_str, ps_col,
                          MEANINGS['SFI']['sheet_size']))
        csv_rows.append({'descriptor': 'SFI', 'subparameter': 'sheet_size',
                         'value_mean': size_mean, 'value_std': size_std,
                         'threshold_op': '>=', 'threshold_value': gate_s,
                         'unit': unit_s, 'pass': ps_str, 'n_frames': n,
                         'largest_size_mean': size_mean, 'largest_size_std': size_std})

    # Numeric subparameters
    for col in spec['subparam_cols']:
        if col not in picked.columns:
            continue
        vals = picked[col].values.astype(float)
        vm = float(np.nanmean(vals)) if np.any(~np.isnan(vals)) else float('nan')
        vs = float(np.nanstd(vals)) if np.sum(~np.isnan(vals)) > 1 else 0.0

        ps_str, ps_col, thr_str = _pass_check(desc, col, vm)
        ts = THRESHOLDS.get(desc, {}).get(col)
        unit_c = ts[2] if ts else ''
        card_rows.append((col, _fmt(vm, vs, 3, unit_c), thr_str,
                          ps_str, ps_col, MEANINGS.get(desc, {}).get(col, '')))
        csv_rows.append({'descriptor': desc, 'subparameter': col,
                         'value_mean': vm, 'value_std': vs,
                         'threshold_op': ts[0] if ts else '',
                         'threshold_value': ts[1] if ts else '',
                         'unit': unit_c, 'pass': ps_str, 'n_frames': n,
                         'largest_size_mean': size_mean, 'largest_size_std': size_std})

    # Boolean flags (hollow etc.) — skip verdict columns (used in subtitle)
    verdict_col = VERDICT_COL.get(desc)
    for bool_col in spec['bool_cols']:
        if bool_col == verdict_col:
            continue
        if bool_col not in picked.columns:
            continue
        flags = picked[bool_col].astype(str).str.lower().isin(['true', '1']).values
        frac = float(flags.mean()) if len(flags) > 0 else float('nan')
        n_true = int(flags.sum())
        val_str = f'{frac * 100:.0f}% True  ({n_true}/{len(flags)} frames)' if not np.isnan(frac) else 'n/a'
        passes_bool = (frac > 0.5) if not np.isnan(frac) else False
        ps_str = '✓' if passes_bool else '✗'
        ps_col = C_PASS if passes_bool else C_FAIL
        card_rows.append((bool_col, val_str, 'True required',
                          ps_str, ps_col, MEANINGS.get(desc, {}).get(bool_col, '')))
        csv_rows.append({'descriptor': desc, 'subparameter': bool_col,
                         'value_mean': frac, 'value_std': 0.0,
                         'threshold_op': '>', 'threshold_value': 0.5,
                         'unit': 'fraction', 'pass': ps_str, 'n_frames': n,
                         'largest_size_mean': size_mean, 'largest_size_std': size_std})

    # Verdict fraction → subtitle only
    verdict_str = ''
    if verdict_col and verdict_col in picked.columns:
        v_flags = picked[verdict_col].astype(str).str.lower().isin(['true', '1']).values
        v_pct = float(v_flags.mean()) * 100
        verdict_str = f'  |  {verdict_col}: {v_pct:.0f}% of {n} frames'

    title = f"{sim_label}  ·  {desc} — {DESC_NAMES[desc]}"
    subtitle = (f"mean largest size: {_fmt(size_mean, size_std, 1, unit_s)}"
                f"  |  gate ≥{gate_s} {unit_s}{verdict_str}  |  {n} frames")
    render_value_card(png_path, title, subtitle, card_rows, footer)
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False)
    return csv_rows


# ── entry point ───────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='Render last-frame largest-shape value tables per descriptor.')
    p.add_argument('--descriptor-root', required=True,
                   help='Folder containing adi_results/, sfi_results/, …')
    p.add_argument('--sim-label', default='',
                   help='Human label for the simulation (no longer drawn; kept so existing callers work)')
    p.add_argument('--last-frames', type=int, default=10, metavar='N',
                   help='Number of trailing frames to include in the window (default 10)')
    p.add_argument('--out-subdir', default='descriptor_subparameter_analysis',
                   help='Sub-directory inside --descriptor-root for output')
    return p.parse_args()


def main():
    args = parse_args()
    root = os.path.abspath(args.descriptor_root)
    if not os.path.isdir(root):
        sys.exit(f'ERROR: --descriptor-root does not exist: {root}')

    out_root = os.path.join(root, args.out_subdir, 'last_frame_tables')
    os.makedirs(out_root, exist_ok=True)

    sim_label = args.sim_label or os.path.basename(root)
    n_frames  = args.last_frames
    all_rows  = []

    print(f'[make_last_frame_tables] root={root}  last_frames={n_frames}')
    for desc in ['ADI', 'SFI', 'TFI', 'VFI', 'FFI']:
        spec     = DESCRIPTOR_SPECS[desc]
        png_path = os.path.join(out_root, f'{desc}_last_frame.png')
        csv_path = os.path.join(out_root, f'{desc}_last_frame.csv')
        rows = make_desc_table(root, desc, spec, sim_label, n_frames, png_path, csv_path)
        all_rows.extend(rows)
        status = f'{len(rows)} rows' if rows else 'inactive/empty'
        print(f'  {desc}: {status} → {os.path.relpath(png_path, root)}')

    if all_rows:
        summary_path = os.path.join(out_root, 'last_frame_summary.csv')
        pd.DataFrame(all_rows).to_csv(summary_path, index=False)
        print(f'Summary: {os.path.relpath(summary_path, root)}')

    print('[make_last_frame_tables] done.')


if __name__ == '__main__':
    main()

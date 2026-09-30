#!/usr/bin/env python3
"""relabel_descriptor_size_plots.py -- put the unit back on descriptor size axes.

WHY (important.md Q81). The five descriptor scripts each draw a "largest object
size per frame" figure, and until 2026-08-21 every one of those y-axes was a bare
word with no unit: 'Cluster Size', 'Largest Sheet Size', 'Largest Tube Size',
'Largest Vesicle Size', 'Largest Fiber Size', 'Fiber Size'. They are not in the
same unit. SFI clusters PEPTIDES (`size_peptides`, one entry per molecule); ADI,
TFI, VFI and FFI count BEADS (`n_atoms`). For diphenylalanine that is a factor of
8, so a reader comparing a sheet size against a tube size off the axes alone is
wrong by 8x in one direction. The scripts themselves are fixed, so new runs are
correct; this script repairs the figures that were already written.

WHAT IT DOES. For each affected PNG it finds the sibling CSV the original plot was
drawn from -- same directory, same timestamp suffix -- and re-renders the figure
with the identical data, figure size, marker, title and grid, changing only the
y-axis label. Nothing else in the directory is touched, and no CSV is rewritten.

SECOND PASS: `SFI_dominant_fraction.png`. That figure comes from
`plot_descriptor_subparams.py::_plot_diagnostics`, whose y-axis label used to be
hardcoded "Dominant fraction (largest/total beads)" for every descriptor. For
ADI, TFI, VFI and FFI that is right. For SFI it is peptides, because SFI's
`dominant_fraction` is largest/total over `size_peptides`. The plotter is fixed;
`--sfi-map` repairs the 67 figures already written.

Those titles carry a per-run label (`phase8b-800FF`, `ff21E_1200`, ...) that is
passed in at plot time as `--sim-label` and is recorded nowhere on disk, so it
cannot be recovered from the data. `analyses/sfi_dominant_fraction_titles.tsv`
holds the labels as read back off the original figures on 2026-08-21, one
`path<TAB>label` per line, so the titles survive the repair unchanged. That file
is a one-off record of this repair, not a thing to maintain: any future run gets
its label from `--sim-label` as it always did.

USAGE
    python analyses/relabel_descriptor_size_plots.py --root <dir> [--dry-run]
    python analyses/relabel_descriptor_size_plots.py --root . --dry-run   # survey first
    python analyses/relabel_descriptor_size_plots.py \
        --sfi-map analyses/sfi_dominant_fraction_titles.tsv --root .
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# The frame_results CSVs carry a `Peptides` column holding the full sorted list of
# peptide indices in the frame, which at 800-1600 molecules is far past csv's own
# 131072-character default field limit. Nothing here reads that column, but
# DictReader still has to tokenise it.
csv.field_size_limit(sys.maxsize)

# descriptor -> (png prefix, csv prefix, csv column, new y label, old y labels it replaces)
#
# The unit in each new label is the unit that descriptor's own size column is in:
# SFI counts peptides, the rest count beads. See SIZE_UNIT in
# analyses/plot_descriptor_subparams.py for the same table.
PLOTS = {
    "SFI": dict(png="largest_sheet_size_per_frame", csv="sfi_frame_results",
                col="largest_sheet_size", ylabel="Largest sheet size (peptides)",
                title="Largest Sheet Size per Frame", style="marker"),
    "TFI": dict(png="largest_tube_size_per_frame", csv="tfi_frame_results",
                col="largest_tube_size", ylabel="Largest tube size (beads)",
                title="Largest Tube Size per Frame", style="marker"),
    "VFI": dict(png="largest_vesicle_size_per_frame", csv="vfi_frame_results",
                col="largest_vesicle_size", ylabel="Largest vesicle size (beads)",
                title="Largest Vesicle Size per Frame", style="marker"),
    "FFI": dict(png="largest_fiber_size_per_frame", csv="ffi_frame_results",
                col="largest_fiber_size", ylabel="Largest fiber size (beads)",
                title="Largest Fiber Size per Frame", style="marker"),
    "ADI": dict(png="cluster_size_distribution", csv="cluster_size_distribution",
                col=None, ylabel="Largest cluster size (beads)",
                title="Cluster Size Distribution Over Time", style="adi"),
}

STAMP = re.compile(r"_(\d{4}_\d{4})\.png$")


def read_column(csv_path, column):
    """Frames and one numeric column from a *_frame_results_*.csv."""
    frames, values = [], []
    with open(csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                frames.append(int(row["Frame"]))
                values.append(float(row[column]))
            except (KeyError, TypeError, ValueError):
                return None, None
    return frames, values


def read_adi(csv_path):
    """Frames and max cluster size from a cluster_size_distribution_*.csv.

    Reproduces adi_analysis.py::plot_cluster_size_distribution, which plots
    `max(entry['cluster_sizes'])`, with 0 for a frame that has no cluster.
    """
    frames, values = [], []
    with open(csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                frames.append(int(row["Frame"]))
            except (KeyError, TypeError, ValueError):
                return None, None
            raw = (row.get("ClusterSizes") or "").strip()
            sizes = [int(x) for x in raw.split(";") if x.strip()]
            values.append(max(sizes) if sizes else 0)
    return frames, values


def render(frames, values, spec, out_png):
    """Re-render byte-for-byte the same figure as the original, new label only."""
    if spec["style"] == "adi":
        # adi_analysis.py: bare plt.figure(), a legend, no grid, default dpi.
        plt.figure()
        plt.plot(frames, values, label="Max Cluster Size")
        plt.xlabel("Frame")
        plt.ylabel(spec["ylabel"])
        plt.title(spec["title"])
        plt.legend()
        plt.savefig(out_png)
        plt.close()
    else:
        # sfi/tfi/vfi/ffi: figsize (10, 6), circle markers, grid, tight_layout.
        plt.figure(figsize=(10, 6))
        plt.plot(frames, values, marker="o", linestyle="-")
        plt.xlabel("Frame")
        plt.ylabel(spec["ylabel"])
        plt.title(spec["title"])
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(out_png)
        plt.close()


def relabel_sfi_dominant_fraction(map_path, root, dry_run):
    """Redraw SFI_dominant_fraction.png with the unit it is actually in.

    Reproduces plot_descriptor_subparams.py::_plot_diagnostics exactly -- figsize
    (9, 4), goldenrod at lw 1.5, grid alpha 0.25, dpi 120 -- reading the same
    SFI_frame_diagnostics.csv it wrote, and restoring the original title from the
    map file.
    """
    done, failed = 0, []
    with open(map_path) as handle:
        entries = [ln.rstrip("\n").split("\t") for ln in handle if ln.strip()]

    for rel, label in entries:
        png = os.path.join(root, rel)
        source = os.path.join(os.path.dirname(png), "SFI_frame_diagnostics.csv")
        if not os.path.exists(png):
            failed.append((png, "figure not found"))
            continue
        if not os.path.exists(source):
            failed.append((png, "no SFI_frame_diagnostics.csv beside it"))
            continue
        frames, values = read_column(source, "dominant_fraction")
        if not frames:
            failed.append((png, "could not read SFI_frame_diagnostics.csv"))
            continue
        title = f"{label}  |  SFI — dominant fraction" if label else "SFI — dominant fraction"
        if dry_run:
            print(f"  would relabel  {png}\n"
                  f"      -> y-axis 'Dominant fraction (largest/total peptides)', "
                  f"no title (2026-09-13)")
            done += 1
            continue
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(frames, values, color="goldenrod", lw=1.5)
        ax.set_xlabel("Frame")
        ax.set_ylabel("Dominant fraction (largest/total peptides)")
        # No title since 2026-09-13 (user), matching plot_descriptor_subparams.py.
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(png, dpi=120)
        plt.close(fig)
        done += 1
    return done, failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=".", help="directory to walk (default: cwd)")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would change and touch nothing")
    parser.add_argument("--sfi-map", default="",
                        help="path<TAB>label file; runs the SFI_dominant_fraction "
                             "pass instead of the size-plot pass")
    args = parser.parse_args(argv)

    if args.sfi_map:
        done, failed = relabel_sfi_dominant_fraction(args.sfi_map, args.root, args.dry_run)
        verb = "would relabel" if args.dry_run else "relabelled"
        print(f"\n{verb}: {done} SFI_dominant_fraction figures")
        if failed:
            print(f"could not process {len(failed)}:")
            for png, why in failed:
                print(f"  {png}  --  {why}")
        return 1 if failed else 0

    by_prefix = {spec["png"]: (desc, spec) for desc, spec in PLOTS.items()}
    done, skipped, failed = 0, 0, []

    for dirpath, _dirnames, filenames in os.walk(args.root):
        for fname in sorted(filenames):
            if not fname.endswith(".png"):
                continue
            match = STAMP.search(fname)
            if not match:
                continue
            prefix = fname[: match.start()]
            if prefix not in by_prefix:
                continue
            desc, spec = by_prefix[prefix]
            stamp = match.group(1)
            png = os.path.join(dirpath, fname)
            source = os.path.join(dirpath, f"{spec['csv']}_{stamp}.csv")

            # The figure is written a moment after its CSV, so the two stamps can
            # differ by a minute (e.g. ..._0742.png against ..._0741.csv). Fall
            # back to the directory's own CSV when there is exactly one, which is
            # unambiguous; refuse if there are several.
            if not os.path.exists(source):
                candidates = sorted(
                    os.path.join(dirpath, f) for f in filenames
                    if f.startswith(spec["csv"] + "_") and f.endswith(".csv")
                )
                if len(candidates) == 1:
                    source = candidates[0]
                elif not candidates:
                    failed.append((png, f"no {spec['csv']}_*.csv in this directory"))
                    continue
                else:
                    failed.append((png, f"{len(candidates)} candidate CSVs, none matching "
                                        f"the figure's own timestamp {stamp}"))
                    continue

            frames, values = (read_adi(source) if spec["style"] == "adi"
                              else read_column(source, spec["col"]))
            if frames is None:
                failed.append((png, f"could not parse {os.path.basename(source)}"))
                continue
            # A header-only CSV is legitimate: the descriptor found nothing in any
            # frame, and the original figure is empty too. Re-render it empty, so
            # the corrected label is still applied.

            if args.dry_run:
                print(f"  would relabel  {png}\n"
                      f"      -> y-axis '{spec['ylabel']}'  ({len(frames)} frames from "
                      f"{os.path.basename(source)})")
                skipped += 1
                continue
            try:
                render(frames, values, spec, png)
                done += 1
            except Exception as exc:                      # noqa: BLE001
                failed.append((png, f"{type(exc).__name__}: {exc}"))

    verb = "would relabel" if args.dry_run else "relabelled"
    print(f"\n{verb}: {skipped if args.dry_run else done} figures")
    if failed:
        print(f"could not process {len(failed)}:")
        for png, why in failed:
            print(f"  {png}  --  {why}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

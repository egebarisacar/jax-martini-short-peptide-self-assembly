#!/usr/bin/env python3
"""m21e_frame_values.py -- gather one frame's values from a finished run's own analysis folder.

WHY. The M2.1-E pre-formed-shape campaign (plan_FF_PMF.md section 35) starts Martini 3 tests
from single frames of the Martini 2.1-E reference runs under martini_simulations/. Each test
carries the values that run's existing analysis already holds for its frame, so the Martini 3
result can be read against the frame it started from. This tool reads them; it computes
nothing. What the original analysis never computed for the frame is listed, not guessed.

WHAT EXISTS FOR A GIVEN FRAME, and this tool reports each kind as such (important.md Q149.1):
  every frame        contact_share/contact_share_by_frame.csv (6.5 A cut-off); the five
                     descriptor indices' *_frame_results_*.csv, their per-aggregate
                     *_subparams_*.csv rows, and descriptor_subparameter_analysis/<index>/*.csv.
                     ⚑ A descriptor table writes a row only when an aggregate passes its size
                     gate, so a missing row means "nothing passed", not "not analysed".
  every 25 ns        sasa_ap/ (gmx sasa at SASA_DT_PS = 25 000 ps): the exact frame when its
                     time is a multiple of the interval, otherwise the two nearest samples,
                     labelled as NOT this frame
  last 10 frames     pbc_aware_shape.json, aggregate_architecture.json (its per-frame rows),
                     ring_stacking.json and contact_share_gr_cutoffs.csv (window values only)
  whole trajectory   rdf/rdf_by_pair.csv, sasa_ap/ap_summary.txt, and last_frame_tables/,
                     which describe the run's final frame

USAGE
  m21e_frame_values.py --analysis-dir <run>/analysis --index 691 --time-ps 863750 \\
      --label "step0_1.25/FF1200, PyMOL state 692" --out <case>/M2.1E_analysis/from_original_analysis
Writes frame_values.json (everything, by source), frame_values_long.csv (one value per row)
and README.md (the main numbers and the list of what does not exist for this frame).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)
INDICES = ["ADI", "SFI", "TFI", "VFI", "FFI"]


def read_rows(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    return int(f) if f.is_integer() and "." not in str(v) and "e" not in str(v).lower() else f


def clean(row):
    """Drop the per-frame molecule-name lists (a descriptor's 'Peptides' column), keep its length."""
    out = {}
    for k, v in row.items():
        if k == "Peptides":
            listed = v.strip("[]").split(",") if v and v != "[]" else []
            out["n_listed_in_Peptides_column"] = len([x for x in listed if x.strip()])
        else:
            out[k] = num(v)
    return out


def rows_for_frame(path, index, key):
    rows = [clean(r) for r in read_rows(path) if str(r.get(key, "")).strip() != ""
            and int(float(r[key])) == index]
    return rows


def xvg(path):
    data = []
    for line in Path(path).read_text().splitlines():
        if line and line[0] not in "#@":
            data.append([float(v) for v in line.split()])
    return data


def sampled(times, t):
    """(exact row index or None, [nearest-below, nearest-above] row indices)."""
    exact = [k for k, x in enumerate(times) if abs(x - t) < 1e-3]
    if exact:
        return exact[0], []
    below = [k for k, x in enumerate(times) if x < t]
    above = [k for k, x in enumerate(times) if x > t]
    near = ([below[-1]] if below else []) + ([above[0]] if above else [])
    return None, near


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis-dir", required=True)
    ap.add_argument("--index", type=int, required=True, help="0-based trajectory frame index")
    ap.add_argument("--time-ps", type=float, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    A, i, t = Path(args.analysis_dir), args.index, args.time_ps
    out = {"label": args.label, "analysis_dir": str(A.resolve()), "frame_index_0_based": i,
           "time_ps": t, "time_ns": t / 1000.0, "sources": {}}
    missing = []

    def put(source, status, values, note=""):
        out["sources"][source] = {"status": status, "note": note, "values": values}

    # ---- every frame --------------------------------------------------------------------
    f = A / "contact_share/contact_share_by_frame.csv"
    rows = rows_for_frame(f, i, "frame")
    put("contact_share_by_frame", "this frame" if rows else "no row", rows[0] if rows else {},
        "intermolecular bead-pair contacts within 6.5 A, peptide-peptide only")
    for idx in INDICES:
        low = idx.lower()
        for kind, pattern in (("frame_results", f"{low}_results/{low}_frame_results_*.csv"),
                              ("subparams_per_aggregate", f"{low}_results/{low}_subparams_*.csv")):
            hits = sorted(glob.glob(str(A / "descriptor_results" / pattern)))
            if not hits:
                continue
            rows = rows_for_frame(hits[-1], i, "Frame")
            put(f"{idx}_{kind}", "this frame" if rows else "no row", rows,
                f"{Path(hits[-1]).name}; a missing row means no aggregate passed the size gate"
                if not rows else Path(hits[-1]).name)
        for path in sorted((A / "descriptor_results/descriptor_subparameter_analysis" / idx).glob("*.csv")):
            rows = rows_for_frame(path, i, "Frame")
            put(f"{idx}/{path.stem}", "this frame" if rows else "no row", rows[0] if rows else {},
                "" if rows else "no row for this frame: nothing passed this descriptor's size gate")

    # ---- every 25 ns (SASA) -------------------------------------------------------------------
    sasa_dir = A / "sasa_ap"
    if (sasa_dir / "sasa_fractions.csv").exists():
        rows = read_rows(sasa_dir / "sasa_fractions.csv")
        times = [float(r["time_ps"]) for r in rows]
        exact, near = sampled(times, t)
        interval = times[1] - times[0] if len(times) > 1 else None
        if exact is not None:
            put("sasa_fractions", "this frame", clean(rows[exact]))
        else:
            put("sasa_fractions", "nearest samples, NOT this frame", [clean(rows[k]) for k in near],
                f"gmx sasa was sampled every {interval:g} ps; this frame's {t:g} ps is not a sample")
            missing.append(f"SASA at this exact frame (sampled every {interval / 1000:g} ns; the nearest "
                           f"samples are given, labelled)")
        for name, cols in (("V-d.xvg", ["time_ps", "volume_nm3", "density_g_per_l"]),
                           ("dG.xvg", ["time_ps", "dG_solv_total", "dG_solv_col2", "dG_solv_col3"])):
            if not (sasa_dir / name).exists():
                continue
            data = xvg(sasa_dir / name)
            exact, near = sampled([r[0] for r in data], t)
            pick = [exact] if exact is not None else near
            put(name.replace(".xvg", ""), "this frame" if exact is not None else "nearest samples, NOT this frame",
                [dict(zip(cols, data[k])) for k in pick], "as written by gmx sasa / gmx energy; units as in the .xvg")

    # ---- last 10 frames --------------------------------------------------------------------------
    f = A / "pbc_aware_shape.json"
    if f.exists():
        d = json.loads(f.read_text())
        frames = [fr for fr in d.get("frames", []) if int(fr.get("frame", -1)) == i]
        cover = [fr.get("frame") for fr in d.get("frames", [])]
        put("pbc_aware_shape", "this frame" if frames else "not computed for this frame",
            frames[0] if frames else {}, f"the original analysis covered frames {min(cover)}-{max(cover)}")
        if not frames:
            missing.append(f"pbc_aware_shape (the original covered frames {min(cover)}-{max(cover)})")
    f = A / "aggregate_architecture.json"
    if f.exists():
        d = json.loads(f.read_text())
        per = d.get("per_frame", [])
        ver = d.get("verification", [])
        k = [n for n, fr in enumerate(per) if abs(float(fr.get("time_ps", -1)) - t) < 1e-3]
        span = [per[0]["time_ps"] / 1000, per[-1]["time_ps"] / 1000] if per else []
        vals = {"per_frame": per[k[0]], "verification": ver[k[0]] if k and k[0] < len(ver) else None} if k else {}
        put("aggregate_architecture", "this frame" if k else "not computed for this frame", vals,
            f"per-frame rows only; core_water_over_bulk and core_over_peak are 10-frame values over "
            f"{span[0]:g}-{span[1]:g} ns and are NOT this frame's" if span else "")
        if k:
            out["sources"]["aggregate_architecture_window"] = {
                "status": "10-frame window, includes this frame",
                "note": f"{span[0]:g}-{span[1]:g} ns",
                "values": {"core_water_over_bulk": d.get("core_water_over_bulk"),
                           "core_over_peak": d.get("core_over_peak"), "scalars": d.get("scalars")}}
        else:
            missing.append(f"aggregate_architecture incl. core water (the original covered {span[0]:g}-{span[1]:g} ns)")
    for name, rel in (("ring_stacking", "ring_stacking/ring_stacking.json"),
                      ("contact_share_gr_cutoffs", "contact_share/contact_share_gr_cutoffs.csv")):
        if (A / rel).exists():
            missing.append(f"{name} (the original is a 10-frame window value only)")
            put(name, "window value only, not this frame", {}, "see the original file")

    # ---- whole trajectory -------------------------------------------------------------------------
    for name in ("rdf/rdf_by_pair.csv", "sasa_ap/ap_summary.txt"):
        if (A / name).exists():
            put(name, "whole-trajectory value, not this frame", {}, "see the original file")
    missing.append("radial distribution functions of this frame alone (the original averages the trajectory)")

    out["not_in_the_original_analysis_for_this_frame"] = missing
    dest = Path(args.out)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "frame_values.json").write_text(json.dumps(out, indent=2) + "\n")
    with open(dest / "frame_values_long.csv", "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["source", "status", "row", "quantity", "value"])
        for src, rec in out["sources"].items():
            vals = rec["values"]
            rows = vals if isinstance(vals, list) else [vals]
            for r_i, row in enumerate(rows):
                if isinstance(row, dict):
                    for q, v in row.items():
                        w.writerow([src, rec["status"], r_i, q, json.dumps(v) if isinstance(v, (dict, list)) else v])
    write_readme(dest / "README.md", out)
    print(f"{dest}: {sum(1 for r in out['sources'].values() if r['status'] == 'this frame')} sources with "
          f"values for this frame; {len(missing)} kinds of value absent from the original analysis")
    return 0


def write_readme(path, out):
    s = out["sources"]
    cs = s.get("contact_share_by_frame", {}).get("values", {})
    lines = [
        f"# Values of this frame in the original Martini 2.1-E analysis",
        "",
        f"Frame {out['frame_index_0_based']} of the trajectory, counted from 0, at "
        f"{out['time_ns']:g} ns ({out['label']}). Every number below was read from "
        f"`{out['analysis_dir']}`; nothing here was recomputed. The full record is "
        "`frame_values.json`, and `frame_values_long.csv` has one value per row.",
        "",
        "## Contact shares at 6.5 Å (peptide–peptide, between molecules)",
        "",
        "| pair | contacts | share |",
        "|---|---|---|",
    ]
    for p in ["SC1_SC1", "SC1_SC23", "SC23_SC23", "SC1_BB", "SC23_BB", "BB_BB"]:
        if p in cs:
            lines.append(f"| {p} | {cs[p]} | {cs[p + '_share_percent']} % |")
    lines += ["", "## The five descriptor indices at this frame", "",
              "Aggregate (ADI), sheet (SFI), tube (TFI), vesicle (VFI) and fibre (FFI) formation index. "
              "⚑ These tools use the coordinates as stored, with no periodic-image handling, so an aggregate "
              "cut by a box face counts as several (important.md Q79.1, Q149.2). ⚑ SFI counts molecules; "
              "the other four count beads.", "",
              "| index | count | size |", "|---|---|---|"]
    keys = {"ADI": ("aggregate_count", "total_peptides_in_aggregate", "beads in aggregates"),
            "SFI": ("sheet_count", "largest_sheet_size", "largest sheet, molecules"),
            "TFI": ("tube_count", "largest_tube_size", "largest tube, beads"),
            "VFI": ("vesicle_count", "largest_vesicle_size", "largest vesicle, beads"),
            "FFI": ("fiber_count", "largest_fiber_size", "largest fibre, beads")}
    for idx, (c, z, words) in keys.items():
        rows = s.get(f"{idx}_frame_results", {}).get("values", [])
        if rows:
            lines.append(f"| {idx} | {rows[0].get(c)} | {rows[0].get(z)} ({words}) |")
        else:
            lines.append(f"| {idx} | no row | nothing passed the size gate |")
    lines += ["", "## Not in the original analysis for this frame", ""]
    lines += [f"- {m}" for m in out["not_in_the_original_analysis_for_this_frame"]]
    lines += ["", "These are computed on this frame alone, with the same scripts, in "
              "`../computed_on_this_frame/`.", ""]
    Path(path).write_text("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())

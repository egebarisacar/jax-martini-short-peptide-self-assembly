#!/usr/bin/env python3
"""build_run_registry.py -- one machine-readable row per training run.

WHY (reports/architecture_review/ T10, important.md Q104.14). Answering "does this
campaign already exist?" currently means opening several logs by hand, and getting it
wrong cost 15 h 50 m once (phase15 duplicated phase13d, important.md Q83). This writes
one CSV holding what defines a run and what came out of it, so the question is a single
grep.

Reads only each run's own log/ and analysis/ files. No simulation, nothing modified.

    python analyses/build_run_registry.py            # -> output/run_registry.csv
    python analyses/build_run_registry.py --print    # also print it
"""
from __future__ import annotations
import argparse, ast, csv, json, re
from pathlib import Path

FORK = Path(__file__).resolve().parent.parent
OUTPUT = FORK / "output"
FIELDS = ["run", "folder", "optimizer", "lr", "n_iters_logged", "group_scheme",
          "include_water_water", "targets_dir", "freeze_groups", "trained_groups",
          "min_neff_factor", "max_approx_iters", "n_steps_per_sim",
          "final_loss", "dimer_depth_kJ", "mer80_depth_kJ", "resamples",
          "test_done", "test_AP_raw", "test_core_water", "test_asphericity_pbc",
          "test_ring_distance_A", "test_ring_parallel_frac",
          "test_percolation_rank", "final_scales"]

def read_params(run: Path) -> dict:
    p = run / "log/params.txt"
    if not p.exists():
        return {}
    out = {}
    for line in p.read_text().splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            out[k.strip()] = v.strip()
    return out

def last_scales(run: Path):
    p = run / "log/group_scales.txt"
    if not p.exists():
        return None
    blocks = re.findall(r"Iteration\s+(\d+):\s*\n(\{[^}]*\})", p.read_text())
    if not blocks:
        return None
    try:
        return ast.literal_eval(blocks[-1][1])
    except (ValueError, SyntaxError):
        return None

def last_depths(run: Path) -> dict:
    p = run / "log/pmf_depth.txt"
    if not p.exists():
        return {}
    text = p.read_text().strip().split("Iteration")
    if not text:
        return {}
    out = {}
    for line in text[-1].splitlines():
        m = re.match(r"\s*-\s*(\S+),\s*\d+K:\s*([-\d.]+)", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out

def count_lines(path: Path) -> int:
    return len(path.read_text().splitlines()) if path.exists() else 0

def test_numbers(run: Path) -> dict:
    t = run / "test"
    out = {"test_done": (t / "DONE_MARKER").exists()}
    ap = t / "analysis/sasa_ap/ap_summary.txt"
    if ap.exists():
        m = re.search(r"AP raw\s*=.*?=\s*([\d.]+)", ap.read_text())
        if m:
            out["test_AP_raw"] = float(m.group(1))
    arch = t / "analysis/aggregate_architecture.json"
    if arch.exists():
        try:
            d = json.loads(arch.read_text())
            out["test_core_water"] = round(d.get("core_water_over_bulk", float("nan")), 3)
        except json.JSONDecodeError:
            pass
    # Ring packing (2026-08-28). ⚑ This column is a BEAD SIZE readout, not a score of
    # training. Rings SC4/TC5/TC5 sit at 5.68-5.73 A and all-S-size rings at 6.04-6.07 A
    # over 30 systems; untrained stock Martini 3 sits at 5.73 A, inside the first band.
    # The earlier "separates trained from untrained" reading is retracted (Q112).
    ring = t / "analysis/ring_stacking/ring_stacking.json"
    if ring.exists():
        try:
            d = json.loads(ring.read_text())
            out["test_ring_distance_A"] = round(d.get("mean_centroid_distance_A", float("nan")), 3)
            out["test_ring_parallel_frac"] = round(d.get("parallel_lt30_frac", float("nan")), 3)
        except json.JSONDecodeError:
            pass
    shp = t / "analysis/pbc_aware_shape.json"
    if shp.exists():
        try:
            frames = json.loads(shp.read_text()).get("frames", [])
            if frames:
                out["test_asphericity_pbc"] = round(
                    sum(f["pbc"]["asphericity"] for f in frames) / len(frames), 3)
                out["test_percolation_rank"] = max(f["percolation_rank"] for f in frames)
        except (json.JSONDecodeError, KeyError):
            pass
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--print", dest="show", action="store_true")
    ap.add_argument("--out", default=str(OUTPUT / "run_registry.csv"))
    cli = ap.parse_args()

    rows = []
    # ⚑ TWO DIFFERENT DEPTHS, since 2026-09-11. The two training families now hold one
    # subfolder per 80-molecule target shape, with the runs inside those;
    # prework_and_smoke_test/ is still flat. The walk below accepts either, and a
    # directory counts as a run only when it carries log/params.txt. The `folder`
    # column records the path relative to output/, so a shape is readable off the row.
    for family in ("dimer_only", "dimer_80mer", "prework_and_smoke_test"):
        base = OUTPUT / family
        if not base.is_dir():
            continue
        candidates = []
        for entry in sorted(p for p in base.iterdir() if p.is_dir()):
            if (entry / "log/params.txt").exists():
                candidates.append(entry)
            else:
                candidates.extend(sorted(p for p in entry.iterdir()
                                         if p.is_dir() and (p / "log/params.txt").exists()))
        for run in candidates:
            folder = str(run.parent.relative_to(OUTPUT))
            prm = read_params(run)
            scales = last_scales(run) or {}
            trained = sorted(k for k, v in scales.items() if abs(float(v) - 1.0) > 1e-9)
            depths = last_depths(run)
            row = {
                "run": run.name, "folder": folder,
                "optimizer": prm.get("optimizer_type", ""), "lr": prm.get("lr", ""),
                "n_iters_logged": count_lines(run / "log/loss.txt"),
                "group_scheme": prm.get("group_scheme", ""),
                "include_water_water": prm.get("include_water_water", ""),
                "targets_dir": prm.get("targets_dir", ""),
                "freeze_groups": prm.get("freeze_groups", "") or "(none)",
                "trained_groups": ";".join(trained),
                "min_neff_factor": prm.get("min_neff_factor", ""),
                "max_approx_iters": prm.get("max_approx_iters", ""),
                "n_steps_per_sim": prm.get("n_steps_per_sim", ""),
                "final_loss": (run / "log/loss.txt").read_text().split()[-1]
                              if (run / "log/loss.txt").exists()
                              and (run / "log/loss.txt").read_text().split() else "",
                "dimer_depth_kJ": depths.get("FFdimer", ""),
                "mer80_depth_kJ": depths.get("FF80mer", ""),
                "resamples": count_lines(run / "log/resample_times.txt"),
                "final_scales": json.dumps({k: round(float(v), 4) for k, v in sorted(scales.items())}),
            }
            row.update({k: "" for k in ("test_AP_raw", "test_core_water",
                                        "test_asphericity_pbc", "test_percolation_rank",
                                        "test_ring_distance_A", "test_ring_parallel_frac")})
            row.update(test_numbers(run))
            rows.append(row)

    out_path = Path(cli.out)
    with open(out_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out_path}  ({len(rows)} runs)")
    if cli.show:
        for r in rows:
            print(f"  {r['run']:<38}{r['optimizer']:>9}{str(r['n_iters_logged']):>5} it"
                  f"  frozen={r['freeze_groups']:<28} test={r['test_done']}")

if __name__ == "__main__":
    main()

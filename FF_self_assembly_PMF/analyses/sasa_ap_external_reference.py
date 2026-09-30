#!/usr/bin/env python3
"""sasa_ap_external_reference.py -- aggregation propensity against a DISPERSED reference that is
not the simulation's own first frame.

WHY. run_sasa_ap.sh and plot_sasa_ap.py define AP(t) = SASA(first frame) / SASA(t). That is right
only when the first frame is dispersed. A test of the M2.1-E pre-formed-shape campaign starts from
an aggregate taken out of a Martini 2.1-E run, so its first frame is already assembled and its AP
would start at 1 (user, 2026-09-25). The reference must be the surface area of a dispersed start
of the same molecules: the Martini 2.1-E run's own SASA at t = 0. The test's first frame then has
the AP the frame had in the Martini 2.1-E run, up to the surface the Martini 3 rebuild adds.

run_sasa_ap.sh and plot_sasa_ap.py are NOT changed (user, 2026-09-23: do not change the main SASA
code; make a version for this campaign). This tool reads their sasa.xvg and rewrites only the two
outputs that divide by a starting SASA:
    ap_summary.txt                 the chain's own copy is kept once as ap_summary_first_frame_reference.txt
    plots/ap_running_vs_time.png   redrawn with the external reference
and writes ap_reference.json with every number and its source. sasa_vs_time.png, dG, volume and
density draw measured quantities and need no reference, so they are left as they are.

USAGE
  sasa_ap_external_reference.py --sasa-ap-dir <test>/analysis/sasa_ap \\
      --reference-xvg <M2.1-E run>/analysis/sasa_ap/sasa.xvg \\
      [--frame-sasa-xvg <test>/M2.1E_analysis/computed_on_this_frame/pbc_fixed/analysis/sasa_ap/sasa.xvg]
The reference is the first row of --reference-xvg, which must be at t = 0.
Running it twice gives the same files: the chain's original summary is preserved only once.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MARKER = "AP reference: an external dispersed start"   # first line of a summary this tool wrote


def load_xvg(path: Path):
    ts, ys = [], []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line[0] in "#@":
            continue
        v = line.split()
        ts.append(float(v[0]))
        ys.append(float(v[1]))
    if not ts:
        raise SystemExit(f"no data rows in {path}")
    return ts, ys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sasa-ap-dir", required=True, type=Path)
    ap.add_argument("--reference-xvg", required=True, type=Path)
    ap.add_argument("--frame-sasa-xvg", type=Path, default=None)
    args = ap.parse_args(argv)

    d = args.sasa_ap_dir
    t_ref, s_ref = load_xvg(args.reference_xvg)
    if abs(t_ref[0]) > 1e-6:
        raise SystemExit(f"the reference's first row is at t = {t_ref[0]} ps, not 0: {args.reference_xvg}")
    ref = s_ref[0]
    t, s = load_xvg(d / "sasa.xvg")
    ap_t = [ref / x if x else math.nan for x in s]
    n = len(s)
    n_tail = max(int(round(n * 0.1)), min(5, n))            # run_sasa_ap.sh's own tail convention
    tail_mean = sum(s[-n_tail:]) / n_tail

    frame = None
    if args.frame_sasa_xvg is not None:
        _, s_frame = load_xvg(args.frame_sasa_xvg)
        # relative to --sasa-ap-dir, so the eight copies of one frame's folder stay byte-identical
        frame = {"sasa_nm2": s_frame[0], "ap": ref / s_frame[0],
                 "source": os.path.relpath(args.frame_sasa_xvg.resolve(), d.resolve())}

    out = {
        "definition": "AP(t) = SASA_reference / SASA(t); SASA_reference = the reference run's SASA at t = 0",
        "reference_sasa_nm2": ref,
        "reference_source": str(args.reference_xvg.resolve()),
        "m21e_frame": frame,
        "n_frames": n,
        "time_span_ps": [t[0], t[-1]],
        "first_frame": {"time_ps": t[0], "sasa_nm2": s[0], "ap": ap_t[0]},
        "last_frame": {"time_ps": t[-1], "sasa_nm2": s[-1], "ap": ap_t[-1]},
        "tail": {"n_frames": n_tail, "mean_sasa_nm2": tail_mean, "ap": ref / tail_mean},
    }
    (d / "ap_reference.json").write_text(json.dumps(out, indent=2) + "\n")

    summary = d / "ap_summary.txt"
    keep = d / "ap_summary_first_frame_reference.txt"
    if summary.is_file() and not summary.read_text().startswith(MARKER) and not keep.exists():
        summary.rename(keep)
    lines = [
        MARKER,
        "=" * 60,
        "AP(t) = SASA_reference / SASA(t). This test starts from an assembled frame, so its own first",
        "frame is not a dispersed reference; the reference is the Martini 2.1-E run's SASA at t = 0,",
        "a dispersed start of the same molecules.",
        "",
        f"SASA_reference            : {ref:.4f} nm^2   ({args.reference_xvg.resolve()}, t = 0 ps)",
    ]
    if frame:
        lines.append(f"Martini 2.1-E frame       : SASA {frame['sasa_nm2']:.4f} nm^2 -> AP {frame['ap']:.4f}")
    lines += [
        f"sampled frames            : {n} ({t[0]:.1f} - {t[-1]:.1f} ps)",
        "",
        f"SASA(first frame)         : {s[0]:.4f} nm^2 -> AP {ap_t[0]:.4f}",
        f"SASA(last frame)          : {s[-1]:.4f} nm^2 -> AP {ap_t[-1]:.4f}",
        f"SASA(last {n_tail} frames, mean): {tail_mean:.4f} nm^2 -> AP tail {ref / tail_mean:.4f}",
        "",
        "The chain's own first-frame-referenced summary is kept as ap_summary_first_frame_reference.txt.",
        "Written by analyses/sasa_ap_external_reference.py.",
    ]
    summary.write_text("\n".join(lines) + "\n")

    plots = d / "plots"
    plots.mkdir(exist_ok=True)
    t_ns = [x / 1000.0 for x in t]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t_ns, ap_t, marker="o", markersize=3, linewidth=1.2, color="tab:red", label="this test")
    if frame:
        ax.scatter([t_ns[0]], [frame["ap"]], marker="*", s=110, color="black", zorder=6,
                   label=f"Martini 2.1-E frame: AP {frame['ap']:.3f}")
    ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="AP = 1.0 (no aggregation)")
    ax.axhspan(3.3, 3.8, color="tab:green", alpha=0.12, label="Sasselli & Coluzza tube band [3.3, 3.8]")
    ax.annotate(f"{ap_t[0]:.3f}", (t_ns[0], ap_t[0]), textcoords="offset points", xytext=(6, -12),
                fontsize=8, color="tab:red")
    ax.annotate(f"{ap_t[-1]:.3f}", (t_ns[-1], ap_t[-1]), textcoords="offset points", xytext=(5, 8),
                fontsize=8, color="tab:red")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel(f"AP = {ref:.0f} nm$^2$ / SASA(t)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(plots / "ap_running_vs_time.png", dpi=150)
    plt.close(fig)
    print(f"AP against {ref:.3f} nm^2: first {ap_t[0]:.4f}, last {ap_t[-1]:.4f}, tail {ref / tail_mean:.4f}"
          + (f"; Martini 2.1-E frame {frame['ap']:.4f}" if frame else "") + f" -> {d}")


if __name__ == "__main__":
    main()

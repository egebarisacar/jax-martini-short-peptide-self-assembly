#!/usr/bin/env python3
"""Compare the REAL SC3/TC3-Q3 bead-type set against the epsilon-multiplier emulation
of the same set, both under protocol P*, and write the LaTeX snippet for the report."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_pstar import analyse, PSTAR

OUT = Path(__file__).resolve().parent.parent / "reports" / "dimer_pmf_fork"
D = json.load(open(PSTAR / "pstar_results.json"))
bs = analyse(PSTAR / "beadswap")
if bs is None or bs["n_windows"] < 31:
    print("beadswap not finished yet"); sys.exit(1)
D["beadswap"] = bs
(PSTAR / "pstar_results.json").write_text(json.dumps(D, indent=2))

e, b = D["routeA"], bs
diff = abs(e["depth"] - b["depth"])
rows = [
    ("real \\texttt{SC3/TC3-Q3} bead types, stock $\\varepsilon$ table",
     f"${b['depth']:.2f} \\pm {b['depth_err']:.2f}$", f"{b['pos']:.3f}"),
    ("stock bead types, $\\varepsilon$-multiplier emulation \\emph{(what the optimiser can reach)}",
     f"${e['depth']:.2f} \\pm {e['depth_err']:.2f}$", f"{e['pos']:.3f}"),
    ("stock Martini 3, for scale",
     f"${D['stock']['depth']:.2f} \\pm {D['stock']['depth_err']:.2f}$", f"{D['stock']['pos']:.3f}"),
]
tab = ("\\begin{table}[htbp]\\centering\\small\n\\begin{tabular}{lcc}\n\\toprule\n"
       "Under protocol P$^*$, 31 windows & depth (kJ/mol) & position (nm) \\\\\n\\midrule\n"
       + "\n".join(f"{a} & {c} & {d} \\\\" for a, c, d in rows)
       + "\n\\bottomrule\n\\end{tabular}\n"
       + "\\caption{The real bead swap against the interaction-strength substitute for it. "
       + f"They differ by {diff:.2f}~kJ/mol, "
       + ("inside" if diff < 1.0 else "outside")
       + " the 1~kJ/mol protocol uncertainty, while both sit far above stock Martini~3. "
       + ("\\textbf{The substitute is faithful.}" if diff < 1.0
          else "\\textbf{The substitute is close but not exact -- see the text.}")
       + "}\n\\end{table}\n")
(OUT / "beadswap.tex").write_text(tab)
print(f"real bead swap {b['depth']:.2f} +- {b['depth_err']:.2f} at {b['pos']:.3f} nm "
      f"| emulation {e['depth']:.2f} | difference {diff:.2f} kJ/mol")

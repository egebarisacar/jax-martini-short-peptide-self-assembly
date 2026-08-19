import json, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.load(open("preflight_pmf_sensitivity.json"))
R = json.load(open("preflight_routeA.json"))
grid = np.array(S["grid"]); tgt = np.array(S["w_target_m21E"])
lookup = {r["label"]: r for r in R}

import sys
sys.path.insert(0, ".")
from preflight_pmf_sensitivity import load_all_windows, profile_for, DISCARD_FRAMES
names, Rr, Ee, centres = load_all_windows()
Rr = Rr[:, DISCARD_FRAMES:]; Ee = Ee[:, DISCARD_FRAMES:, :]

curves = {}
for lab, s in [("stock Martini 3", (1,1,1,1)),
               ("Route A  SC3/TC3-Q3 (tube-forming S/T set)", (1.0,1.39,0.90,0.897)),
               ("AP-fork optimum (iter 7, 1200-FF)", (1.060,1.000,0.943,0.942))]:
    w,_,_,_ = profile_for(np.log(np.array(s)), Rr, Ee, centres, grid)
    curves[lab] = w

fig, ax = plt.subplots(figsize=(8.2, 5.2))
ax.axhspan(-8.5, -4.5, color="0.92", zorder=0)
ax.text(1.52, -6.3, "band where FF\ntubes are observed", fontsize=8, color="0.35", va="center")
ax.plot(grid, tgt, lw=2.6, color="#1b6ca8",
        label="TARGET  Martini 2.1-E (forms tubes)   depth 7.77")
ax.plot(grid, curves["Route A  SC3/TC3-Q3 (tube-forming S/T set)"], lw=2.2, color="#2a9d5c",
        label="Martini 3  SC3/TC3-Q3 (published S/T set, forms tubes)   depth 4.79")
ax.plot(grid, curves["AP-fork optimum (iter 7, 1200-FF)"], lw=1.8, color="#e08b2a", ls="--",
        label="Martini 3 after the AP-only optimisation   depth 2.24")
ax.plot(grid, curves["stock Martini 3"], lw=2.2, color="#c1443c",
        label="START  stock Martini 3 (no aggregation)   depth 0.71")
ax.axhline(0, color="0.7", lw=0.8)
ax.axvspan(0.45, 1.45, color="#1b6ca8", alpha=0.05, zorder=0)
ax.set_xlim(0.38, 1.7); ax.set_ylim(-9, 8)
ax.set_xlabel("distance between the centres of the two FF molecules,  r  (nm)")
ax.set_ylabel("free energy of association  w(r)   (kJ/mol)")
ax.set_title("What the dimer PMF sees: a tube-forming Martini 3 set is separated\n"
             "from stock Martini 3, and the epsilon groups get it most of the way there",
             fontsize=11)
ax.legend(fontsize=8.5, loc="lower right", framealpha=0.95)
ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig("phase0_preflight.png", dpi=160)
print("wrote phase0_preflight.png")

"""Schematic of the staged optimisation route (report Part XXIII).

Colours are slots 1 and 2 of the dataviz reference palette, used unmodified.
The palette validator needs node, which is not installed here, so the reference
instance is used as-is rather than a substituted one.
"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#9a9892"

# Valley axes, stated explicitly so the drawing cannot drift from the maths.
SOFT = np.array([0.60, 0.80]); SOFT /= np.linalg.norm(SOFT)   # along  the valley
STIFF = np.array([SOFT[1], -SOFT[0]])                         # across the valley
CX, CY = 1.22, 1.20                                           # valley centre
SIG_STIFF, SIG_SOFT = 84.3, 4.6            # measured singular values

g = np.linspace(0.80, 1.66, 500)
gx, gy = np.meshgrid(g, g)
dx, dy = gx - CX, gy - CY
across = dx * STIFF[0] + dy * STIFF[1]
along = dx * SOFT[0] + dy * SOFT[1]
R = np.sqrt((SIG_STIFF * across) ** 2 + (SIG_SOFT * along) ** 2)   # residual

def valley(ax):
    ax.contourf(gx, gy, R, levels=np.linspace(0, 12, 25), cmap="Greys",
                alpha=0.55, extend="max")
    ax.contour(gx, gy, R, levels=[1.0], colors=[MUTED],
               linewidths=2.0, linestyles="dashed")
    ax.set_xlim(0.80, 1.66); ax.set_ylim(0.80, 1.66)
    ax.set_aspect("equal")
    ax.set_xlabel("ring$\\leftrightarrow$backbone scale   (multiplier on $\\varepsilon$)",
                  fontsize=10.5, color=INK2)
    ax.set_ylabel("ring$\\leftrightarrow$ring scale   (multiplier on $\\varepsilon$)",
                  fontsize=10.5, color=INK2)
    ax.tick_params(labelsize=9, colors=INK2)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color(MUTED)

BOX = dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="none", alpha=0.92)
fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8))

# ---------------------------------------------------------------- panel A
ax = axes[0]; valley(ax)
T1 = np.array([CX, CY]) + 0.10 * SOFT                 # where Stage 1 lands
t = np.linspace(0, 1, 80)
start = np.array([1.00, 1.00])
ctrl = np.array([1.16, 1.02])
path = ((1 - t) ** 2)[:, None] * start + (2 * (1 - t) * t)[:, None] * ctrl + (t ** 2)[:, None] * T1
ax.plot(path[:, 0], path[:, 1], "-", color=BLUE, lw=2.2, zorder=4)
ax.plot(path[::20, 0], path[::20, 1], "o", color=BLUE, ms=5, zorder=5,
        markeredgecolor="white", markeredgewidth=1.0)
ax.plot(*start, "o", color=INK, ms=9, zorder=6, markeredgecolor="white", markeredgewidth=1.2)
ax.text(0.985, 0.945, "start\n(stock Martini 3)", fontsize=9.5, color=INK,
        ha="left", va="top", bbox=BOX, zorder=9)
ax.plot(*T1, "*", color=BLUE, ms=19, zorder=7, markeredgecolor="white", markeredgewidth=1.1)
ax.text(T1[0] + 0.05, T1[1] - 0.045, r"$\theta_1$", fontsize=13, color=BLUE, fontweight="bold")

a0 = np.array([CX, CY]) - 0.30 * SOFT
ax.add_patch(FancyArrowPatch(a0 - 0.13 * STIFF, a0 + 0.13 * STIFF, arrowstyle="<->",
                             mutation_scale=13, color=INK2, lw=1.4, zorder=8))
ax.text(1.63, 0.83, "stiff direction\nfree energy changes fast\n(closed to Stage 2)",
        fontsize=9, color=INK2, ha="right", va="bottom", bbox=BOX, zorder=9)
b0 = np.array([CX, CY]) + 0.26 * SOFT
ax.add_patch(FancyArrowPatch(b0 - 0.15 * SOFT, b0 + 0.15 * SOFT, arrowstyle="<->",
                             mutation_scale=13, color=INK2, lw=1.4, zorder=8))
ax.text(0.825, 1.635, "soft direction\nfree energy barely changes\n(open to Stage 2)",
        fontsize=9, color=INK2, ha="left", va="top", bbox=BOX, zorder=9)
ax.set_title("Stage 1 — free-energy curves fix the interaction scale",
             fontsize=11, color=INK, pad=10, loc="left")

# ---------------------------------------------------------------- panel B
ax = axes[1]; valley(ax)
T2 = np.array([CX, CY]) + 0.42 * SOFT                 # Stage 2 stays inside the band
seg = T1[None, :] + np.linspace(0, 1, 60)[:, None] * (T2 - T1)[None, :]
ax.plot(seg[:, 0], seg[:, 1], "-", color=ORANGE, lw=2.6, zorder=5)
ax.plot(seg[::15, 0], seg[::15, 1], "o", color=ORANGE, ms=5, zorder=6,
        markeredgecolor="white", markeredgewidth=1.0)
ax.plot(*T1, "*", color=BLUE, ms=19, zorder=7, markeredgecolor="white", markeredgewidth=1.1)
ax.text(T1[0] + 0.05, T1[1] - 0.045, r"$\theta_1$", fontsize=13, color=BLUE, fontweight="bold")
ax.plot(*T2, "*", color=ORANGE, ms=19, zorder=8, markeredgecolor="white", markeredgewidth=1.1)
ax.text(T2[0] - 0.115, T2[1] + 0.015, r"$\theta_2$", fontsize=13, color=ORANGE, fontweight="bold")
ax.annotate("morphology score moves the parameters\nonly along the soft direction,\n"
            "so it can never undo Stage 1",
            xy=(seg[42, 0], seg[42, 1]), xytext=(1.635, 0.835),
            fontsize=9.5, color=ORANGE, ha="right", va="bottom", fontweight="bold",
            bbox=BOX, zorder=9,
            arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.3,
                            connectionstyle="arc3,rad=-0.25"))
ax.text(0.825, 1.635, "dashed outline:\nfree-energy residual = tolerance",
        fontsize=8.8, color=INK2, ha="left", va="top", bbox=BOX, zorder=9)
ax.set_title("Stage 2 — descriptors choose within what Stage 1 left free",
             fontsize=11, color=INK, pad=10, loc="left")

fig.suptitle("The staged route: two objectives, neither allowed to undo the other",
             fontsize=13.5, color=INK, y=0.985, x=0.008, ha="left")
fig.text(0.008, 0.012,
         "Grey shading is the Stage-1 free-energy residual; the dashed outline is where it "
         "equals the fitting tolerance. The valley's shape is taken from the measured\nsensitivity "
         "spectrum of this project's own dimer curve (singular values 84.3 / 4.6 / 2.7 / 0.61), so "
         "it is about 18 times longer than it is wide.",
         fontsize=8.6, color=MUTED, ha="left")
fig.tight_layout(rect=[0, 0.055, 1, 0.945])
fig.savefig("figures/S1_staged_route.png", dpi=200, facecolor="white")
print("wrote figures/S1_staged_route.png")

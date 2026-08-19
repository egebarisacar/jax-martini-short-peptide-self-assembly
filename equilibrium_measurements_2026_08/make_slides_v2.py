#!/usr/bin/env python3
"""
make_slides_v2.py -- the follow-up seminar deck and its speaker notes.

Same deck design as make_slides.py (which built the 04.08 talk): white
background, dark-red titles, black body text, the figure given as much of the
slide as it can take, and every explanation living in the speaker notes rather
than on the slide.

This one covers what happened after that talk: the objection was accepted, the
optimisation target was replaced, and the new fork was built, checked and run.

Both the .pptx and SPEAKER_NOTES_V2.md are written by this one script so they
can never drift apart.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
PPTX = HERE / "FF_martini_seminar_v2_dimer_PMF.pptx"
NOTES = HERE / "SPEAKER_NOTES_V2.md"

W, H = Inches(13.333), Inches(7.5)
BLACK, GREY, DARKRED = RGBColor(0, 0, 0), RGBColor(0x66, 0x66, 0x66), RGBColor(0x8B, 0, 0)

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]

DECK: list[dict] = []

PRE = "../phase0_preflight/figures/"
RUN = ("../FF_self_assembly_PMF/output/"
       "phase6-dimer-2p-200iter/analysis/overview/")

# What was actually run to produce each figure. Small grey line under the title,
# repeated in the speaker note, so the provenance travels with the plot.
PROV = {
PRE + "F1_old_loop.png":
  "No simulation | schematic of FF_self_assembly / FF_self_assembly_AP_TFI as they stand, with the "
  "three measured failure points annotated",
PRE + "F2_new_loop.png":
  "No simulation | schematic of FF_self_assembly_PMF | same DiffTRe engine, same epsilon-group "
  "mechanism, same run-directory layout -- only boxes 1-4 and 6 change",
PRE + "F3_umbrella_concept.png":
  "Right panel is real data: Martini 2.1-E, 39 windows, 0.30-2.20 nm, 150 ns each (equilibrium_measurements_2026_08 "
  "Task A) | red segments are the measured slope at each window centre",
PRE + "F10_cost.png":
  "Measured both ways | old: one 1200-FF box, 1.25 us, 50e6 x 25 fs | new: 31 windows x 22 ns, "
  "~1000 beads each, 31 windows x 1 thread on 31 CPU cores",

PRE + "S1_equilibration_answer.png":
  "(a,c,d,e) FF_self_assembly_PMF Phase 5/5c, stock Martini 3, 31 windows x 20 ns, 303 K | "
  "(b) 28 archived reference trajectories of output/phase8-ff50-prescreen, 50 FF, 75 ns each",
PRE + "F14_windows.png":
  "Protocol P* | 31 windows, 0.30-1.80 nm at 0.05 nm, k = 1000 kJ/mol/nm2 | 5.2 nm box relaxed by "
  "NPT | 2 ns discarded + 20 ns production per window | 303 K",

PRE + "F5_estimator_check.png":
  "Same 39 Martini 3 windows analysed twice | gmx wham + 200-sample Bayesian bootstrap + "
  "refine_pmf.py, versus differentiable umbrella integration from two moments per window",
"../phase0_preflight/preflight_dimer_pmf.png":
  "Reweighting of the existing Martini 3 windows | equilibrium_measurements_2026_08 Task A frames, 39 windows x 261 "
  "frames after discarding 20 ns | epsilon multipliers only, stock Martini 3 bead types",
PRE + "F13_pstar.png":
  "Direct simulation, protocol P* | 31 windows x 3 force fields = 93 windows, 2 + 20 ns each | "
  "5.2 nm box, 303 K, dt 20 fs, C-rescale | ~11 min per force field on CPU",
PRE + "F6_sensitivity.png":
  "Reweighting of the same 39-window Martini 3 frames | one epsilon group scaled at a time by "
  "+-10 % and +-30 % | curve movement over the 0.45-1.45 nm fit range",
PRE + "F7_identifiability.png":
  "Same frames | sensitivity matrix by central differences at +-2 % in log-scale, scaled by the "
  "per-point tolerance s(r) | singular values of that matrix",
PRE + "F8_subsets.png":
  "Same sensitivity matrix | every 2-, 3- and 4-group subset scored by its condition number",
PRE + "F15_contact_share.png":
  "Protocol P* runs | intermolecular bead pairs within 0.65 nm, classified SC-SC / SC-BB / BB-BB | "
  "13 bound windows (centre <= 0.90 nm), 2 ns discarded",

PRE + "F4_molecule_groups.png":
  "No simulation | bead types, sizes and interaction strengths read directly from "
  "martini_v3.0.0.itp and FF_cg.itp",
PRE + "F16_physical_meaning.png":
  "No simulation | schematic",
PRE + "F18_landscape.png":
  "Reweighting scan, no new simulation | 25 x 25 grid over ring-ring [0.85, 1.55] x ring-backbone "
  "[0.85, 1.60] | loss evaluated on the Phase 5 stock-Martini-3 reference set",

RUN + "pmf_evolution_FFdimer.png":
  "Phase 6 | 2 trainable groups, Adagrad lr 0.02, 200 iterations, 25 resamples | 31 windows x 20 ns "
  "per resample | target = Martini 2.1-E under the identical protocol",
RUN + "pmf_depth_band_FFdimer.png":
  "Same run | depth from the differentiable umbrella-integration curve at each iteration | band "
  "[5.50, 7.24] kJ/mol -- both endpoints measured under P*, both with tube fraction 0.58",
RUN + "nb_params.png":
  "Same run | the four epsilon-group multipliers against iteration | two are frozen at 1.0 by "
  "--freeze-groups",
RUN + "neff_per_window_FFdimer.png":
  "Same run | effective sample size per window per iteration, as a fraction of the 1000 frames",
PRE + "S2_reproducibility.png":
  "Phase 6 and Phase 6b | four runs, identical except trainable-group set and starting point | "
  "200 iterations each, ~2 h 36 min per run on 31 CPU cores",
PRE + "S3_roadmap.png":
  "No simulation | the plan",
}


def tbox(slide, x, y, w, h):
    tf = slide.shapes.add_textbox(x, y, w, h).text_frame
    tf.word_wrap = True
    return tf


def para(tf, text, size=20, color=BLACK, first=False, space_before=10,
         align=PP_ALIGN.LEFT, bold=False):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.alignment = align
    p.space_before = Pt(space_before)
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.color.rgb = color
    r.font.bold = bold
    r.font.name = "Arial"


def slide(title_text, note, kind="plain"):
    s = prs.slides.add_slide(BLANK)
    DECK.append({"title": title_text or "(cover)", "note": note, "kind": kind})
    if title_text:
        tf = tbox(s, Inches(0.55), Inches(0.30), Inches(12.2), Inches(1.0))
        size = 32 if len(title_text) <= 55 else (28 if len(title_text) <= 74 else 24)
        para(tf, title_text, size=size, color=DARKRED, first=True, space_before=0)
    return s


def bullets(s, items, y=Inches(1.9), size=21):
    tf = tbox(s, Inches(0.9), y, Inches(11.7), Inches(5.0))
    first = True
    for text, kind in items:
        if kind == "sub":
            para(tf, "        " + text, size=size - 4, first=first, space_before=6)
        else:
            para(tf, "●   " + text, size=size, first=first, space_before=16)
        first = False


def figure(s, png, top=Inches(1.60), height=Inches(5.55)):
    prov = PROV.get(png)
    if prov:
        tf = tbox(s, Inches(0.55), Inches(1.14), Inches(12.2), Inches(0.45))
        para(tf, prov, size=11.5, color=GREY, first=True, space_before=0)
        DECK[-1]["prov"] = prov
    p = HERE / png
    if not p.exists():
        para(tbox(s, Inches(1), Inches(3), Inches(9), Inches(1)),
             f"[missing: {png}]", size=16, color=DARKRED, first=True)
        DECK[-1]["missing"] = png
        return
    pic = s.shapes.add_picture(str(p), Inches(0), top, height=height)
    if pic.width > W - Inches(0.5):
        pic.height = int(pic.height * (W - Inches(0.5)) / pic.width)
        pic.width = int(W - Inches(0.5))
        pic.top = int(top + (Inches(5.55) - pic.height) / 2)
    pic.left = int((W - pic.width) / 2)
    DECK[-1]["figure"] = png


def fig_slide(title_text, png, note, height=Inches(5.55)):
    s = slide(title_text, note, kind="figure")
    figure(s, png, height=height)
    return s


# ============================================================ cover
s = slide("", "Title slide. Same series as the 04.08 talk. Say the date, then go straight to "
             "the one-line summary of what changed since then.", kind="cover")
tf = tbox(s, Inches(1.0), Inches(1.45), Inches(11.3), Inches(2.6))
para(tf, "Master's Thesis", size=62, first=True, space_before=0, align=PP_ALIGN.CENTER)
para(tf, "Seminar", size=62, space_before=0, align=PP_ALIGN.CENTER)
tf = tbox(s, Inches(1.0), Inches(4.05), Inches(11.3), Inches(1.6))
para(tf, "A new optimisation target for Martini 3", size=27, color=DARKRED, first=True,
     space_before=0, align=PP_ALIGN.CENTER)
para(tf, "10.08.2026", size=24, color=GREY, space_before=16, align=PP_ALIGN.CENTER)
para(tf, "Ege Baris Acar", size=24, color=GREY, space_before=2, align=PP_ALIGN.CENTER)

# ============================================================ 1. where we left off
s = slide("Where the last talk left off", """Two minutes, no more. Most of the room saw this.

Last time I measured, rather than argued, that the optimisation was standing on something that
was not there. Read the four bullets and move on -- the whole point of today is what was done
about it.

If someone asks for the evidence again, it is all in the previous deck and in RESULTS.md.""")
bullets(s, [
    ("The optimiser tunes Martini 3 by running 1200 FF molecules and measuring how much "
     "they clumped together", ""),
    ("Measured: that clumping never finishes. The exposed surface fell 190 to 77 nm2 over "
     "2.1 us and was still falling", ""),
    ("Both safety checks are blind to it. The local one passed 24 times out of 28; the "
     "N_eff one never fired at all", ""),
    ("Measured: Martini 3's failure is thermodynamic, not slow. A preformed 80-molecule "
     "clump falls apart in 5 ns", ""),
    ("So every top-down target was computed from wherever the run happened to be when the "
     "step budget ran out", ""),
], y=Inches(1.85), size=21)

s = slide("The decision that follows", """This is the pivot slide. Say it plainly.

The old target asks the simulation to DO something -- to assemble -- and then measures how far
it got. That is what could not be made to work.

The new target asks the simulation to HOLD something. Two molecules are held apart at a chosen
distance by a spring, and we measure how hard the spring has to pull. Nothing has to happen.

Everything else about the optimiser is unchanged. That is deliberate: if the results change, we
know exactly which single thing caused it.

The last bullet is the honest caveat and I come back to it at the end, twice. Do not oversell.""")
bullets(s, [
    ("Stop measuring \"did they clump?\"  Start measuring \"how strongly do two molecules "
     "stick?\"", ""),
    ("Two FF molecules, a spring holding them at a fixed distance, 31 distances", ""),
    ("Nothing has to happen during the simulation, so the answer is an equilibrium "
     "property by construction", ""),
    ("Same optimiser, same reweighting maths, same parameter mechanism, same file layout "
     "-- only the measurement changes", ""),
    ("Honest up front: this cannot make nanotubes by itself. It is step one of four", ""),
], y=Inches(2.0), size=22)

fig_slide("The old loop, and where it breaks", PRE + "F1_old_loop.png", """Thirty seconds.
Blue boxes are the machinery that works and is being kept. Red boxes are where the measurements
found problems.

Box 5 -- the actual optimisation mathematics -- is blue. That is the point of showing this: the
method was never the problem, the measurement was.""")

fig_slide("The new loop", PRE + "F2_new_loop.png", """Same shape, same numbering, so people can
put the two side by side.

Box 5 is identical code. Boxes 1, 2, 3, 4 and 6 change.

Point at box 6 and give the number: a full round of simulation went from twelve to eighty-six
hours down to about eleven minutes. That is what makes everything else in this talk affordable
-- the checks, the repeats, the four-run comparison at the end.""")

fig_slide("What one window is", PRE + "F3_umbrella_concept.png", """This is the one slide where
I explain the technique, so do not rush it.

Left: two molecules and a spring. One short simulation per chosen distance. The spring forces
the molecules to visit distances they would essentially never visit on their own -- which is
exactly the region that needs fixing.

Right, and this is real data, not a cartoon: in each window you measure how hard the spring had
to pull. That is the slope of the free-energy curve at that distance. Thirty-one slopes, stitched
together, give the whole curve.

The phrase to land: we are not waiting for anything. We are forcing the system to every
separation and measuring the cost.""")

fig_slide("What it costs", PRE + "F10_cost.png", """Ten seconds, but say the consequence.

The vertical axis is logarithmic. It is a factor of fifty to three hundred.

The consequence is not "we save time". It is that repeats, error bars from run-to-run scatter,
and starting-condition checks all become affordable. The previous campaign's honest limitation
was "everything is a single run". That stops being a limitation.""")

# ============================================================ 2. the equilibration answer
s = slide("Does this actually fix the equilibration problem?", """Slow down here. This is the
question the objection was about, and it deserves a precise answer rather than a reassuring one.

Read the four bullets as a chain. The key insight is the third one: equilibration is not
absolute, it is relative to what you are measuring.

In the old setup the thing being measured -- clumping -- was itself the slow process. You cannot
wait for it and measure it at the same time.

In the new setup the slow process has been removed from the measurement. The spring holds the
one slow coordinate fixed, so all that is left to equilibrate is the water and the local
arrangement, which takes nanoseconds.

Then say: but that is an argument, and I promised measurements. Next slide.""")
bullets(s, [
    ("\"Equilibrated\" is not absolute -- it is relative to the quantity you are measuring", ""),
    ("OLD: the slow process (molecules finding each other) WAS the measurement. "
     "You cannot wait for it and measure it at the same time", ""),
    ("NEW: the spring holds that slow coordinate fixed. What is left to settle is the "
     "water and the local geometry -- nanoseconds, not microseconds", ""),
    ("So it is not \"we ran longer\". The slow degree of freedom was taken out of the "
     "measurement entirely", ""),
    ("That is the argument. Four measurements test it, and one of them does not fully "
     "pass", ""),
], y=Inches(1.95), size=21)

fig_slide("The equilibration question, measured four ways",
          PRE + "S1_equilibration_answer.png", """This is the most important slide in the talk.
Take a full two minutes.

Panel (a), the headline number. How many times over does the simulation forget where it started
during one run? New setup: 891 times over, measured per window with pymbar. Old setup: less than
one.

Be precise if pressed on that "less than one": it is an inference, not a measurement. Each old
resample was 75 ns, and the drift it would have had to average over was still going after 2.1
microseconds. So the ratio is at most about 0.04. Nobody ever measured the old correlation time
directly, because the drift never turned over -- and that is the finding, not a gap.

The difference to land: "we hope it settled" versus "it settled hundreds of times".

Panel (b) is the old evidence, real data, not a sketch: the surface area falling 190 to 77 nm2
and still going down at the last point.

Panel (c): does any individual window drift during its own 20 ns? Split each window into four
blocks and fit a trend. Worst case is 2.15 standard errors, under the 3 line. All 31 pass.

Panel (d) is the check I care about, because it is the only one that CAN fail. Build the
starting structures twice -- once by squeezing the molecules together and pulling them apart,
once from far away pushing them together -- and run the identical measurement. An equilibrated
system has forgotten where it started, so the two must agree.

They almost do. One point out of 21 misses the tolerance, by six per cent.

Panel (e) says where: the disagreement is entirely in the steep repulsive wall, at short
distance, and it falls to nothing through the well and the plateau -- the part we actually fit.

Be straight about this: it is one forward run against one reverse run, no repeats, so I cannot
separate a real path-dependence from a fluctuation without doing it again. It is recorded as
not-fully-passing rather than waved through.""")

s = slide("So: is the problem solved?", """This is the slide people will quote back at you, so
be exact. Three columns of honesty.

Solved: the drift that made the old target meaningless is gone, and it is gone by construction,
not by running longer.

Also solved, and worth naming because it was a separate flaw: the old setup started each new
round from wherever the last one ended, so clumps formed under earlier, stickier parameters
survived into later ones. Now every round starts every window from the same frozen set of
structures. Every round asks the same question.

Not solved: the wall region has a six per cent hysteresis and no repeats yet. And -- the big one
-- this is two molecules. Nothing here says anything about whether eight hundred of them build a
tube. That is step three.

Do not let this slide sound triumphant. The honest sentence is: the specific objection about
equilibration is answered for this measurement, and a new, smaller, measurable version of it has
taken its place.""")
bullets(s, [
    ("SOLVED -- the measured quantity settles hundreds of times within one run, instead of "
     "never", ""),
    ("SOLVED -- every round now starts from the same frozen structures, so no memory of "
     "earlier parameters survives", ""),
    ("SOLVED -- there is now a check that CAN fail, and it is run. The old setup had two "
     "checks and neither could fail", ""),
    ("NOT SOLVED -- forward vs reverse disagree by 6 % in the repulsive wall; one run each, "
     "no repeats yet", ""),
    ("NOT ADDRESSED -- this is two molecules. Whether 800 of them form a tube is a "
     "different question, and it is step three", ""),
], y=Inches(1.9), size=20)

fig_slide("Sampling quality, checked rather than assumed", PRE + "F14_windows.png", """Quick, but
it pre-empts an obvious question.

Left: how far each spring was stretched. That number times the spring stiffness IS the slope of
the curve. Where the force fields differ, the curves separate.

Right: how wide each window is. Every one sits at about 0.050 nm, which is exactly what the
chosen spring stiffness predicts, and exactly the spacing between neighbouring window centres.
So neighbours overlap properly and none are wasted. That was designed, and then verified.""")

# ============================================================ 3. checks before code
s = slide("Five checks before writing any code", """Short setup slide.

Building the fork was about a week of work and running it about a day of computer time. These
five checks cost roughly one hour and used data that already existed.

Say why this matters as a way of working: if a check had failed, that is a week saved. And two
of them did produce answers I did not expect -- one of which cancelled a design decision I had
already written down.""")
bullets(s, [
    ("Does the new mathematics reproduce the standard tool?", ""),
    ("Can the measurement tell a force field that builds tubes from one that does not?", ""),
    ("Do the parameters move the measurement enough to be useful?", ""),
    ("How many parameters can this measurement actually determine?", ""),
    ("Does the cheap 31-window protocol give the same answer as the expensive one?", ""),
], y=Inches(2.1), size=22)

fig_slide("Check 1 -- the new mathematics works", PRE + "F5_estimator_check.png", """Thirty
seconds.

The standard tool for turning spring-held windows into a curve cannot be differentiated, so the
fork uses a different method that can. Before trusting it, I ran both on the same data.

Average difference 0.22 kJ/mol, worst case 0.52. The grey band is the roughly 1 kJ/mol
uncertainty that this quantity has anyway.

This was the biggest technical risk in the plan, and it was closed before a line of code was
written.""")

fig_slide("Check 2 -- does the measurement tell good from bad?",
          "../phase0_preflight/preflight_dimer_pmf.png", """This was the real worry, so give it a minute.

The previous campaign listed the dimer free energy as "validation, not a target", on the
grounds that a well only three times thermal energy cannot build a nanotube by itself. That is
a fair objection.

The test: take the published Martini 3 parameter set that IS known to build FF nanotubes,
express it as interaction-strength multipliers, and see what it does to this curve.

Blue and green both build nanotubes and both have a deep valley near 0.6 nm. Red and orange do
not, and barely have a valley at all.

So deepening this valley is not merely correlated with building nanotubes -- it is what the
published hand-tuned fix actually did.

One useful by-product: the orange curve is the old optimisation's own best answer. It got about
a third of the way.""")

s = slide("A fair objection: they changed the beads, we did not", """Somebody in this room will
ask this, so I put it on a slide rather than waiting.

The published set replaces every bead type in the molecule. I kept the default bead types and
only scaled interaction strengths. Is that the same thing?

For this particular set, almost exactly. A bead type fixes three things -- mass, size, and
interaction strength. Masses identical, charges identical, five of the eight sizes identical,
biggest size change 2.9 per cent. So the swap is very nearly a pure interaction-strength move,
which is precisely what the optimiser can do.

And I did not leave it as an argument: I built the real bead-swapped molecule and ran it. Bottom
bullet.

Then say why this matters beyond the check itself, and be precise about WHICH set this is,
because it is easy to overclaim. The paper ranks eleven Martini 3 sets by tube fraction. Only
three clear 0.4: SC4/SC4-Q4 at 0.58 -- their best, and the one they carry forward to other
peptides -- then SC3/SC3-Q3 at 0.54 and SC4/SC5-Q4 at 0.42. All three are S-only: they make the
two smaller ring beads bigger, a 21 per cent size change. So all three are out of reach here.
The set I used, SC3/TC3-Q3, is the only COMBINED S/T set that forms tubes at all, and it is not
one of the three above 0.4. It is the only one whose sizes match stock Martini 3, which is
exactly why it is the one I can reach. Consequence, and say it plainly: the depth it defines,
3.8 kJ/mol, is a FLOOR on what tube formation costs -- not a target to aim at.""")
bullets(s, [
    ("Stock Martini 3 = SC4/TC5-Q5.  We keep those beads and scale epsilon only", ""),
    ("SC3/TC3-Q3 keeps every bead SIZE (S stays S, T stays T) -- only the chemistry number "
     "changes, which is pure epsilon", ""),
    ("Masses identical, charges identical, 5 of 8 sizes identical, largest size change 2.9 %", ""),
    ("Checked by simulation, not argued: real bead swap 3.70 +- 0.21 kJ/mol, "
     "epsilon substitute 3.77 +- 0.22", ""),
    ("The paper's 3 best sets (SC4/SC4-Q4 0.58, SC3/SC3-Q3 0.54, SC4/SC5-Q4 0.42) are all "
     "S-only: +21 % in size, all out of reach", ""),
], y=Inches(1.9), size=18)

fig_slide("Check 5 -- the cheap protocol gives the same answer",
          PRE + "F13_pstar.png", """Out of order deliberately -- it belongs with check 2.

Ninety-three windows, three force fields, about eleven minutes each. Everything gets identical
treatment.

The target force field comes out at 7.24, which sits between the two independent measurements
from the previous campaign -- 7.80 and 6.59 -- and inside the range I required in advance. So
the cheap protocol is sound.

The middle bar is the published tube-builder: 3.77. Stock Martini 3 is 0.58 and is correctly
reported as not a well at all.

Now the shaded band on the right, because it changed a decision: the tube-builder sits at 3.8,
not at the target's 7.2. So insisting on an exact match to Martini 2.1 asks for about twice
what tube formation demonstrably needs -- and Martini 2.1 is described in the literature as too
sticky. The success criterion became a band with both ends measured, rather than a single
number.""")

fig_slide("Check 3 -- do the parameters move the measurement?",
          PRE + "F6_sensitivity.png", """Two panels, two questions.

Left: if I change one interaction family by 10 or 30 per cent, how far does the curve move? The
dashed line is the roughly 1 kJ/mol uncertainty.

Be accurate here, because an earlier version of my own report got this wrong and a reader caught
it: at 10 per cent, three of the four families clear the line and the fourth -- ring to backbone
-- gives 0.73 and does not. It clears it at the step size that is actually needed, which is 39
per cent.

Right: the price. Reusing frozen snapshots under new parameters only works while they are still
representative. Below one half, you re-simulate. At 10 per cent everything keeps at least 80 per
cent of its snapshots.

The practical read: there is a usable operating range, and we measured where it ends instead of
guessing.""")

fig_slide("Check 4 -- how many parameters can this determine?",
          PRE + "F7_identifiability.png", """This produced the most important result of the
pre-flight, and it was not the expected one. Ninety seconds.

The analogy first: four knobs, one dial. If turning knob A and knob B move the dial in exactly
the same way, then however carefully you read the dial you learn only their combination -- never
the two separately.

Panel (a): the four families look different -- two go up, two go down, different sizes.

Panel (b) is the point. Rescale each one and they lie on top of each other. Every pair agrees to
between 0.99 and 1.00. Size and sign do not matter, because the optimiser can turn a knob by any
amount in either direction; what matters is the pattern across distance, and that is the same.

Panel (c): how clearly the measurement sees each independent combination. 84, then 4.6, 2.7,
0.6. One clearly visible direction, then a cliff.

So the curve tells us HOW STICKY the molecules should be. It does not tell us THROUGH WHICH
CHANNEL.""")

fig_slide("Which sets of parameters are actually determined?",
          PRE + "F8_subsets.png", """Thirty seconds, and define the axis, because it is jargon.

The condition number is the ratio between the best-seen and the worst-seen direction inside a
given choice of knobs. One would be perfect. Large means at least one trained parameter is
effectively being set by the starting point rather than by the data. Ten is the usual cut-off.

Read the red bars -- those are the free-energy curve on its own. Every four-parameter choice is
hopeless. Even the best pair is marginal.

The grey bars are what a second measurement WOULD have bought. Next slide is why that second
measurement did not survive.""")

fig_slide("The rescue that was measured, and rejected",
          PRE + "F15_contact_share.png", """This is a slide about being wrong in public, and I
think it is worth the time.

The fix looked right: on the same snapshots, count what KIND of contacts the two molecules
make. The previous campaign identified exactly this as the discriminator, measuring 0.193
against 0.146 on a matched 80-molecule aggregate. And the mathematics works -- ring-to-ring and
ring-to-backbone push this number in opposite directions, which is exactly the missing
information.

Then the target force field's run finished and I could finally compute the target value.
Martini 2.1-E: 0.269. Stock Martini 3: 0.271. The same. There is nothing to fit -- and a loss
term aiming at 0.269 would have pushed AWAY from the tube-forming direction, which sits at 0.327.

Why it fails: that 24 per cent shortfall was measured on a restrained 80-molecule aggregate,
where the architecture dictates which contacts are even possible. Two free molecules just
rearrange. It is a many-molecule property, and it belongs to step two.

So the plan was cut from four trained parameters to two, and the remaining ambiguity is stated
rather than hidden. Had I not run that one simulation, the fork would have shipped with a loss
term pointing the wrong way.""")

# ============================================================ 4. what we train
fig_slide("What the parameters actually are", PRE + "F4_molecule_groups.png", """Reference
slide. Keep it short unless asked.

One FF molecule is eight beads: two charged backbone beads and six side-chain beads making the
two rings. Two molecules can touch in three ways.

The optimiser does not tune individual interaction strengths -- it multiplies whole families by
one number. Three families exist today. The family the published fix needs to change most has
no group at all.

Say the three numbers clearly because they are easy to confuse: three families exist in the old
forks, four are defined in the new one, and two are trained.""")

fig_slide("What the missing interaction means physically",
          PRE + "F16_physical_meaning.png", """Worth a minute, because the arithmetic reason is
easy and the physical reason is the one people remember.

The backbone bead is charged. The side-chain beads are not. So this is the attraction between an
aromatic ring and a charged group on a neighbouring molecule. In all-atom language that is a
cation-pi interaction, a real and well-known thing.

In a coarse-grained model there are no pi electrons and every bead is a sphere. That single
number is the only place that physics can live.

Left: in stock Martini 3 the charged backbone's attraction to water is 6.34 -- the largest number
in the whole table -- while its attraction to the rings is 1.74. The backbone stays wrapped in
water and acts as a collar holding the molecules apart.

Right: strengthen it and the backbone can tuck against the neighbour's rings instead.

The sharpest evidence, and it is measured: on the same 80-molecule aggregate Martini 3 makes the
SAME total number of contacts as Martini 2.1 but 24 per cent fewer of them are ring-to-backbone.
Martini 3's aggregate is not less sticky. It is stuck in the wrong pattern.""")

fig_slide("The shape of the problem being solved", PRE + "F18_landscape.png", """Thirty seconds,
but it sets up the result slides.

This is the loss over the two trained parameters, computed by reweighting on a 25 by 25 grid --
no new simulation.

Good news: one valley, no traps. Four points technically qualify as local minima but their
losses differ by 0.7 per cent of one tolerance unit and they all sit along the valley floor.

Bad news, and it is the honest framing for what comes next: the valley is long and narrow, about
seven to one. So the risk is not falling into the wrong valley. The risk is wandering along the
right one -- which is exactly the under-determination from check 4, seen as a picture.""")

# ============================================================ 5. the result
s = slide("The campaign", """Setup slide, fifteen seconds. Then three result slides.

Two hundred rounds. Each round reweights the frozen snapshots, takes a gradient step, and every
eighth round re-runs all 31 windows at the new parameters. Twenty-five re-simulations in total.

Two and a half hours on 31 processor cores. Compare that with the previous setup, where a single
re-simulation was twelve to eighty-six hours.""")
bullets(s, [
    ("2 trainable families: ring-to-ring and ring-to-backbone.  Water families frozen at "
     "stock Martini 3", ""),
    ("200 rounds, 25 re-simulations, 31 windows x 20 ns each time", ""),
    ("Target: Martini 2.1-E measured under the identical protocol", ""),
    ("Fit over 21 points from 0.45 to 1.45 nm, tolerance 1 kJ/mol per point", ""),
    ("Total: 2 h 36 min on 31 CPU cores", ""),
], y=Inches(2.1), size=22)

fig_slide("The curve moving onto the target", RUN + "pmf_evolution_FFdimer.png", """This is the result
slide. Let it sit for a moment before talking.

Dark green is the target -- Martini 2.1-E, measured with the identical protocol. The green band
around it is the tolerance.

Purple is where we started: stock Martini 3, barely a valley at all. Then round 33, 66, 100, and
so on. By about round 66 the curve is inside the band across the whole fit range -- not just at
the minimum, which is the part that matters. Matching only the depth would be easy and would
mean much less.

The yellow curve is the final round. It tracks the target from 0.45 all the way to 1.45 nm.""")

fig_slide("The depth, against the band", RUN + "pmf_depth_band_FFdimer.png", """Thirty seconds.

The band is the success criterion, and both of its ends were measured, not chosen: the lower end
is the published parameter set that demonstrably builds nanotubes, the upper end is the target
force field.

It starts below the band, climbs into it, and stays.

One caveat to say out loud: the trace oscillates by a couple of kJ/mol between re-simulations.
That is expected -- every point between re-simulations is an extrapolation from the last one,
and the extrapolation drifts as the parameters move away. The re-simulations are the honest
points.""")

fig_slide("Where the parameters went", RUN + "nb_params.png", """Twenty seconds on the plot,
then the important caveat.

Two lines move, two sit exactly at 1.0 because they are frozen.

Landing point: ring-to-ring 1.43, ring-to-backbone 1.38. The published tube-forming set asks for
1.00 and 1.39.

So ring-to-backbone landed almost exactly where the published fix wants it. Ring-to-ring went to
1.43 when it should have stayed at 1.00 -- and that is not a surprise, it was predicted before
the run. With the two water families frozen, ring-to-ring is the only place left to find the
remaining binding energy. That over-shoot is the measured price of freezing them, and it is a
result rather than a failure.

Also worth saying: neither parameter ever hit its allowed limits, and the trajectory was still
slowly moving at round 200 -- wandering along that narrow valley from the landscape slide.""")

# ============================================================ 6. reproducibility
s = slide("The question a supervisor should ask", """Ask it out loud, then pause, then answer it
over the next two slides. This is the experiment I would want to see if someone showed me this
work.

The optimiser returns numbers no matter what. The loss goes down no matter what. Nothing in the
output tells you whether the measurement determined those numbers or the starting guess did.

So test it directly: run the same optimisation twice from two different starting points. If they
land in the same place, the data decided. If they land far apart at the same loss, the starting
point decided.

And do it for both parameter spaces -- the new two-parameter one, and the old forks' exact
three-parameter one -- so the comparison is like for like.""")
bullets(s, [
    ("\"How do you know the measurement determined the answer, and not your starting "
     "guess?\"", ""),
    ("Run the same optimisation from two different starting points and compare where they "
     "land", ""),
    ("Do it for the new 2-parameter space AND for the old forks' exact 3-parameter space", ""),
    ("The criterion is NOT which fits better -- more parameters always fit better. It is "
     "whether the two runs agree", ""),
    ("Prediction written down before running: the 2-parameter pair agrees, the wider "
     "spaces agree less", ""),
], y=Inches(1.95), size=21)

fig_slide("Two starting points, one answer", PRE + "S2_reproducibility.png", """The answer, and
it is clean.

Left: the two paths are all 200 rounds of both runs. They start at the two black stars -- one at
1.0/1.0, one at 1.15/1.15 -- and end on top of each other. The distance between the landing
points is 0.030, which is three per cent of the allowed range. The depths agree to 0.12 kJ/mol.

That is the direct evidence that the dimer measurement, not the starting guess, fixes these two
parameters. It was the prediction written down in advance, and it held.

Right: where all the runs ended up, including the old three-parameter space in orange. Two things
to notice. First, ring-to-backbone in the two-parameter runs lands almost exactly on the blue
cross -- the published tube-forming value -- which nobody told it to do. Second, the
three-parameter run spreads the same job over more families: ring-to-ring only reaches 1.24
instead of 1.43, and the two water families drop to 0.84.

Whether that extra freedom is used the SAME way from a different start is what the fourth run
tests. It was still running when I made this slide, and I will report it either way.""")

# ============================================================ 7. limits and roadmap
s = slide("What this does not do", """Do not skip this and do not soften it. Read all five.

The first one is the big one and the room should hear it from me rather than ask it.""")
bullets(s, [
    ("It does not make nanotubes. Two molecules cannot describe a many-molecule structure", ""),
    ("Martini 2.1's own dimer well is only ~3x thermal energy -- its aggregation must be "
     "cooperative, and cooperativity differs between the force fields", ""),
    ("Everything is collapsed onto one number, the distance. How the rings are oriented "
     "-- what makes a tube rather than a blob -- is invisible", ""),
    ("Bead sizes are frozen, so the best published parameter set stays out of reach", ""),
    ("Forward vs reverse still disagree by 6 % in the repulsive wall, one run each", ""),
], y=Inches(1.95), size=20)

s = slide("But the necessary condition was badly broken", """Balance the previous slide, briefly,
then move to the roadmap.

The second virial coefficient is the exact second-order term in the osmotic pressure expansion --
not a proxy, an actual thermodynamic quantity. For Martini 3 it is POSITIVE.

In plain terms: in Martini 3, two FF molecules in water repel each other on balance. No amount
of many-body physics rescues a model that gets that sign wrong.

So this is a necessary condition that was badly violated, and it is the cheapest well-posed
thing to fix. That is the honest case for step one being step one.""")
bullets(s, [
    ("Second virial coefficient, Martini 2.1-E:  -16.9 nm3   (net attraction)", ""),
    ("Second virial coefficient, Martini 3:  +0.4 nm3   (net REPULSION)", ""),
    ("Two FF molecules in Martini 3 water push each other apart, on balance", ""),
    ("That is a necessary condition for assembly, and it was badly violated", ""),
    ("Necessary, not sufficient -- but the cheapest well-posed thing to fix first", ""),
], y=Inches(2.1), size=22)

fig_slide("Where this sits", PRE + "S3_roadmap.png", """Closing structure slide.

Step one is done and it is what this talk was about.

Step two is designed to need no new code: the cost of pulling one molecule off an
eighty-molecule clump is the same kind of object -- a free-energy profile from spring-held
windows -- and it was already measured in the previous campaign. That is where the contact
composition becomes informative again, and where the second and third parameters can be pinned.

Step three is the real test, and it is genuinely held out: the shape descriptors are never part
of what is being fitted, so asking whether tubes appear is a prediction, not a circular check.
Eight hundred molecules in a 17 nm box, which the source paper's own screening says is the
smallest system where Martini 3 sets have ever produced tubes.""")

# ============================================================ 8. questions
s = slide("Questions that shaped the design (1 of 3)", """This section exists because the
decisions in this talk came out of being questioned, and I would rather show that than pretend
the plan arrived fully formed. Go at a fair pace; people will stop you on the ones they care
about.

The Martini 2.1 question first, because it looks like a coin flip and is not.""")
bullets(s, [
    ("\"Martini 2.1-C or 2.1-E as the target?\"", ""),
    ("They differ in ONE number: a bond stiffness INSIDE the molecule, 400 vs 1250. "
     "A dimer binding free energy is between molecules, so it cannot see it", "sub"),
    ("Measured 4 ways: 7.80 vs 7.41, 6.59 vs 6.51, B22, saturation -- all indistinguishable", "sub"),
    ("Chose E: the source paper's own reference curve, higher tube fraction, and this "
     "thesis's positive reference elsewhere", "sub"),
    ("\"Keep the same 3 interaction families as before?\"", ""),
    ("No. The published fix needs a 4th family -- ring-to-backbone -- that has no group "
     "at all, and it is the one that must change most (x1.39)", "sub"),
    ("But only 2 are TRAINED, because that is all this measurement can determine", "sub"),
], y=Inches(1.85), size=21)

s = slide("Questions that shaped the design (2 of 3)", """Keep going. The tolerance one is worth
dwelling on because it is a principle, not a number.""")
bullets(s, [
    ("\"How tightly should the curve be fitted?\"", ""),
    ("The same quantity measured twice by two honest protocols gave 7.80 and 6.59 -- so "
     "the method itself contributes about 1 kJ/mol. Do not fit better than you can define", "sub"),
    ("A residual far BELOW 1 kJ/mol would be a bug to investigate, not a better force field", "sub"),
    ("\"Why re-simulate at half the sample, when the old forks used 0.97?\"", ""),
    ("0.97 means never trusting the reweighting -- and it never fired once in 100 rounds, "
     "so a counter did all the re-simulating. 0.5 is the reference implementation's value", "sub"),
    ("\"Why change the simulation settings from the source papers?\"", ""),
    ("Three settings, only inside the small windows; every self-assembly run keeps the "
     "papers' file exactly. Then measured it: the change moves the answer by 0.24 kJ/mol", "sub"),
], y=Inches(1.85), size=21)

s = slide("Questions that shaped the design (3 of 3)", """Last one. The GPU question is a nice
one to end on because the answer is counter-intuitive and took ten minutes to settle.""")
bullets(s, [
    ("\"Why not use the graphics cards?\"", ""),
    ("Measured: one window is 1.7x faster on a card. But the job is 31 INDEPENDENT "
     "windows -- 31 on processor cores beats 4 on cards by 4.6x in total throughput", "sub"),
    ("The systems are ~1000 beads; most of a card sits idle. This flips at step two's "
     "larger systems", "sub"),
    ("\"Why start with 2 parameters and add more later?\"", ""),
    ("Because a fit cannot tell you it was under-determined. It returns numbers and the "
     "loss goes down either way -- exactly what happened before, when two of three "
     "parameters locked together at 0.885 and 0.887", "sub"),
    ("\"Does the new fork solve the equilibration problem?\"", ""),
    ("For this measurement, yes, and by construction rather than by running longer -- "
     "891 correlation times per run instead of less than one. With one check still open", "sub"),
], y=Inches(1.85), size=21)

s = slide("Summary", """Closing slide. Five sentences, then stop and take questions.

If you only remember one thing: the target changed from something the simulation had to achieve
to something it merely has to hold, and that is what made it measurable.""")
bullets(s, [
    ("The optimisation target changed from \"did they clump?\" to \"how strongly do two "
     "molecules stick?\"", ""),
    ("The equilibration objection is answered for this measurement -- by construction, not "
     "by running longer", ""),
    ("Five checks before any code; two of them changed the design, one cancelled a "
     "decision I had already made", ""),
    ("200 rounds landed inside the success band, and two different starting points agree "
     "to 3 % -- the measurement decided, not the guess", ""),
    ("It does not make nanotubes. That is step three, and it is a genuinely held-out test", ""),
], y=Inches(2.0), size=22)


# ============================================================ background sections
TASKS = [
("Q -- Does the new fork solve the equilibration problem? (the long answer)", """
This is the question the whole pivot was about, so here it is in full.

**What the objection was.** DiffTRe computes an average by reweighting frames from an earlier
simulation. That is an estimate of something only if those frames are a fair sample of the force
field's equilibrium distribution. The old resampling runs were stopped after a fixed number of
steps, long before that. So every target was computed from wherever the trajectory happened to
be.

**Why "just run longer" was not the answer.** Two measurements from the previous campaign
settle this. First, the exposed surface fell 190 to 77 nm2 across 2.1 us of accumulated
simulation and was *still falling* at the last point -- there was no sign of a plateau to run to.
Second, Martini 3's failure is thermodynamic, not kinetic: a preformed 80-molecule aggregate
falls apart in 5 ns. Dissolving a clump crosses no barrier, so patience was never going to help.

**The insight.** "Equilibrated" is not an absolute property of a simulation. It is relative to
the quantity being measured. In the old setup the slow process -- molecules finding each other --
*was* the measurement. You cannot wait for a process and measure it at the same time.

**What the new setup does.** A spring holds the two molecules at a fixed separation. The slow
coordinate is now constrained, not measured. What is left to equilibrate is the water around the
pair and the local arrangement of the two molecules, and that takes nanoseconds.

**Four measurements, not an argument.**

1. *Correlation time.* Measured with pymbar on the fork's own output: the statistical
   inefficiency per window is 1.00-1.33, and run length divided by correlation time is 750-1000
   per window, mean 891.

   ⚠️ *Be precise about the comparison number.* The "< 1" for the old runs is an inference, not a
   pymbar measurement: each resample was 75 ns, while the slow mode it would have to average over
   was still drifting after 2.1 us of accumulated simulation. So the ratio is at most about 0.04.
   The old runs' correlation time was never measured directly, because the drift never turned over
   -- which is itself the finding.

   The headline still stands: the new measurement forgets its starting point about 900 times during
   one run; the old one never did once.
2. *Within-window drift.* Each 20 ns window split into four 5 ns blocks, weighted least-squares
   trend, z-score per window. Worst case 2.15 standard errors across all 31 windows -- passes a
   3-sigma criterion.
3. *Length doubling.* Five windows re-run at 40 ns. The mean force agrees with the 20 ns value
   everywhere, worst z = 1.10.
4. *Forward versus reverse starting bank.* **The only one that can fail for the right reason.**
   Build the starting structures twice -- once by compressing the pair and pulling it apart, once
   from far away pushing it together -- and run the identical protocol from each. An equilibrated
   result has forgotten its starting state, so the two curves must agree.

**Result of check 4, stated honestly.** Forward depth 0.675 kJ/mol, reverse 0.615. Comparing the
full curves point by point against the 1 kJ/mol tolerance: **1 point of 21 fails**, at r = 0.45
nm, by 6 %. The pattern matters more than the single point: the disagreement uses 75-106 % of the
tolerance budget in the repulsive wall (0.45-0.75 nm) and 0-29 % through the well and plateau
(0.80-1.45 nm) -- structured, not noise, and consistent with genuine path-dependence in the
steeply repulsive close-contact region. One forward run against one reverse run, no repeats, so a
one-off fluctuation cannot be fully excluded.

**A second, separate flaw that is also fixed.** The old setup warm-started every round from the
previous round's last frame, so aggregates formed under earlier, stickier parameters survived
into later parameters where they would never have formed. The new fork starts every window of
every round from the *same frozen bank* of structures. Every round asks an identical question.

**What is NOT solved.**
- The 6 % wall hysteresis, with no repeats yet.
- Nothing here says whether 800 molecules build a tube. That is a different measurement and it
  is step three.
- The optimiser is still free to wander along the flat valley of the loss landscape; that is an
  identifiability limit, not an equilibration one, and it is handled separately.

**The honest one-sentence version.** The specific objection about equilibration is answered for
this measurement, by construction rather than by running longer -- and a new, smaller, and
directly measurable version of it has taken its place.
"""),

("Q -- Martini 2.1-C or 2.1-E, and does it matter?", """
**Answer: 2.1-E, and it barely matters.**

C and E are not two force fields. They are the two secondary-structure assignments that
`martinize` accepts for Martini 2. For FF the *only* difference in the entire topology file is
the backbone bond force constant: 400 for coil, 1250 for extended. The source paper says so
explicitly.

That bond is *inside* a molecule. A dimer binding free energy is *between* molecules, so it
cannot see it. Measured four independent ways: dimer depth 7.80 vs 7.41 (in-house protocol),
6.59 vs 6.51 (replicated protocol), second virial coefficient -16.9 vs -15.8, saturation
concentration both at the box's counting floor. Indistinguishable every time.

Tie-breakers, all pointing at E: it is the reference curve the source paper itself plots; it has
the higher average tube fraction (0.58 vs 0.46); it is the positive reference in this thesis's own
shape-descriptor library, where C is the *negative* reference; and every other measurement in the
previous campaign has an E number.

C is kept as a consistency check. It was also tested as a component of the fitting tolerance and
dropped -- over the 21 fit points the E-vs-C difference averages 0.22 kJ/mol and is never the
binding constraint.
"""),

("Q -- Which interaction parameters, and why only two?", """
**What exists today.** The old forks tune three families: ring-to-ring, ring-to-water,
backbone-to-water. An FF molecule is eight beads -- two charged backbone beads and six side-chain
beads -- and two molecules can touch in three ways: ring-ring, ring-backbone, backbone-backbone.
**Two of those three channels are not tunable at all.**

**Why ring-to-backbone is the missing one -- four independent lines.**
1. *Arithmetic on the shipped parameter file.* Turning stock Martini 3 into the published
   tube-forming set needs ring-ring x1.000 (unchanged), ring-water x1.000/0.824, backbone-water
   x0.897, and **ring-backbone x1.393**. The largest required change is the one family with no
   group.
2. *The paper, in words.* Sasselli and Coluzza, p. 231: the alterations to "the balance of
   interactions of charged beads with the apolar side chains and water" are what breaks it.
3. *Direct measurement on our own trajectories.* Same 80-molecule aggregate, same restraints,
   essentially the same total contacts per molecule (38.3 vs 40.7) -- but Martini 3 makes **24 %
   fewer ring-to-backbone contacts**, 0.146 against 0.193.
4. *This work.* Applied one at a time, no single family reproduces the published set's curve;
   together they do, slightly super-additively.

**What it means physically.** The backbone bead is charged and the side-chain beads are not, so
this number is the attraction between an aromatic ring and a charged group on a neighbour. In
all-atom language that is a cation-pi interaction. Coarse-grained beads are spheres with no pi
electrons, so this single interaction strength is the only place that physics can live. In stock
Martini 3 the charged backbone's attraction to water is 6.34 -- the largest number in the table --
against 1.74 to the rings, so the backbone stays solvated and acts as a collar holding the
molecules apart.

**Why only two are trained.** The measurement determines about one independent direction (four
sensitivity profiles that agree to 0.99-1.00 after rescaling; singular values 84.3, 4.6, 2.7,
0.6). Training four would return four numbers of which three were set by the starting point, and
nothing in the output would say so. So Stage 1 trains ring-to-backbone (primary, the family the
evidence names) and ring-to-ring (secondary, because ring-to-backbone alone cannot reach the band
inside sensible limits), with a ten-to-one penalty against moving ring-to-ring. The curve fixes
the total; the penalty fixes the split; step two tests the split.

**The water families are frozen at stock** because Martini's interactions *with water* were fitted
to experimentally measured partitioning free energies -- they are the part of the model anchored
to experiment.
"""),

("Q -- How is a free-energy curve turned into a loss?", """
**The reweighting is unchanged, and the spring cancels.** Inside one window every snapshot's
energy is "molecule energy plus spring energy". The spring energy does not depend on the
interaction strengths being tuned, so when the importance weight is formed as a ratio it appears
identically above and below and divides out exactly. The existing reweighting code is reused
verbatim, one window at a time. No new approximation enters anywhere.

**From weights to a curve.** In each window take the weighted average position of the two
molecules and the weighted spread around it. The slope of the free-energy curve is then
`k_spring x (where the spring wanted them - where they actually sat)`. Because the spring is
stiff, a shift of 0.001 nm in the average corresponds to 1 kJ/mol/nm of slope -- the spring
amplifies small changes into measurable ones. Adding the slopes up going outwards gives the
curve; a `+2kT ln r` term converts it to the physical interaction free energy; referencing to the
flat far region sets the zero.

This is umbrella integration. It was chosen over the standard estimator because it is closed-form
and therefore differentiable, and because it needs no window overlap. It was checked against the
standard tool on the same data first: 0.22 kJ/mol average difference.

**The loss.** At each of 21 grid points from 0.45 to 1.45 nm, take the difference from the target
curve, divide by the tolerance at that point, apply a Huber penalty, and sum. Add a small penalty
for drifting away from stock Martini 3, weighted ten times more heavily on ring-to-ring than on
ring-to-backbone.

**Where the tolerance comes from.** The same physical quantity measured by two honest protocols
gave 7.80 and 6.59 kJ/mol, with statistical error bars of only 0.28-0.45. So the *method*
contributes about 1 kJ/mol. We must not ask the optimiser to fit better than the quantity can be
defined -- that would spend real interaction strength compensating for our own analysis choices.

**Where the design came from.** The supervisor pointed at the `chemtrain` package: its
`custom_quantity.py` builds vector-valued structural observables in a differentiable way (a
smoothed histogram rather than a hard-binned one), and its DiffTRe example supplies targets as a
*curve with a weight per point* and re-simulates when the usable sample drops below one half.
Both ideas were adopted. The one thing that could not be copied is the observable itself: that
library assumes an unbiased simulation, and ours is spring-biased, so a raw histogram would
measure the spring rather than the molecules.
"""),

("Q -- Which windows, which values, and why re-measure the target?", """
**The protocol.** 31 windows from 0.30 to 1.80 nm every 0.05 nm; spring stiffness
1000 kJ/mol/nm2; a 5.2 nm box relaxed by NPT to about 4.9 nm, roughly 1000 beads; 2 ns discarded
plus 20 ns measured per window; 303 K.

The 0.05 nm spacing is not arbitrary: with that stiffness thermal motion lets the pair wobble by
exactly 0.05 nm, so neighbouring windows overlap perfectly with none wasted. Verified afterwards
-- every window measured 0.047-0.053 nm wide.

**The coordinate.** The distance between the *geometric* centres, imposed with 1/mass pull
weights. This matters: Martini 3 assigns per-residue masses 72/54/36/36 and Martini 2.1 assigns
72/45/45/45, so a plain mass-weighted centre would sit at a different point inside the molecule in
each model, and the two curves would not be measured along the same coordinate.

**Which values enter the loss.** The whole curve from 0.45 to 1.45 nm, 21 points -- not just the
depth. One number cannot pin down several parameters; that is exactly what went wrong before.
Below 0.45 nm the curve is set by bead size, which is frozen, so it is computed and plotted at
zero weight. Above 1.45 nm it is flat and carries no information; it only sets the zero. The
*position* of the valley is never penalised -- the bottom is flat over about 175 pm, and adding
four windows once moved the reported minimum from 0.631 to 0.717 nm with no change in depth.

**Why the target is re-measured rather than copied.** The same quantity measured two honest ways
gave 7.80 and 6.59 kJ/mol. If the target comes from one protocol and the prediction from another,
a 1 kJ/mol error is built into every comparison and the optimiser will spend real interaction
strength chasing it. Re-measuring under the identical protocol makes that error cancel exactly. It
cost about eleven minutes. The re-measured value, 7.24, landed between the two older numbers and
inside the range required in advance.
"""),

("Q -- Why change the simulation settings from the source papers?", """
Three settings change, and only inside the small spring-held windows. Everything defining the
physics -- reaction-field electrostatics, relative permittivity 15, both cutoffs at 1.1 nm,
potential-shift, 303 K -- is kept exactly as the source papers have it.

| setting | papers | fork | why |
|---|---|---|---|
| time step | 25 fs | 20 fs | the measured quantity is a *force*, a derivative, more sensitive to integration error than an average; 20 fs is Martini 3's own recommended step; and it matches every dimer measurement this project already has |
| pressure coupling | Berendsen | C-rescale | Berendsen gives the right average density but the wrong volume fluctuations -- it does not sample the correct constant-pressure ensemble and is deprecated in current GROMACS. Tolerable for a structural number, a standing criticism for a free energy |
| constraint accuracy | order 4 | order 8 | tighter ring geometry, negligible cost |

Three reasons this is the right call here: the papers never ran this simulation, so there is no
published number to become incomparable with; every dimer measurement this project owns used the
new settings, so reverting would invalidate the sanity range; and the target and the prediction
share the setting, so any effect cancels in the difference.

**And it was checked rather than assumed.** The stock Martini 3 dimer curve was measured under
both settings: 1.24 +- 0.94 kJ/mol with the papers' settings against 1.00 +- 0.80 with the fork's,
at the same separation -- a difference of 0.24 kJ/mol, well inside the 1 kJ/mol protocol
systematic. The deviation is closed empirically.

Every *self-assembly* run keeps the papers' file byte for byte: the held-out validation, the
aggregation-propensity comparison, the descriptor comparison, the concentration scan.
"""),

("Q -- Processors or graphics cards?", """
Measured, not argued. One window, 200 000 steps, stock Martini 3, about 1000 beads:

| configuration | ns/day |
|---|---|
| 2 CPU threads | 13 981 |
| 8 CPU threads | 17 408 |
| 1 GPU + 2 CPU threads | **23 723** |
| 1 GPU + 8 CPU threads | 19 073 |

A graphics card is 1.7x faster *per window*. But the workload is 31 *independent* windows, so
what matters is aggregate throughput: 31 windows on 31 cores gives about 433 000 ns/day against
about 95 000 for four windows on four cards. **The processors win by about 4.6x.**

The reason is the shape of the work, not the hardware. A card accelerates *one* simulation; this
is 31 small independent ones, and the machine has 64 cores against 4 cards. The systems are also
tiny, so most of a card sits idle -- which is why the speed-up is 1.7x rather than the 10-50x a
large system would see. Note also that giving the card run *more* CPU threads makes it *slower*,
the signature of a system too small to keep either device busy.

A separate measurement settled the thread count: 31 windows at 1 thread each finishes a round in
81 s, beating 16 windows at 2 threads (86 s) and 8 at 4 threads (124 s) -- and beating 31 windows
at 2 threads, which oversubscribes a shared machine. Spending cores on *more windows* beats
spending them on *faster windows*.

This flips at step two's larger systems and at the 800-molecule validation, where cards become
clearly worthwhile.

⚠️ One infrastructure note worth recording: the fork initially inherited an `mpirun -n 1` wrapper
from the older forks, where there was one simulation per round. Open MPI binds each such
invocation to core 0, so all 31 windows fought over one core -- a ~1000x slowdown, measured as
277 s for a window that takes 0.26 s when launched directly. Fixed by calling the binary directly.
Until that was fixed, no timing measured inside the optimiser meant anything.
"""),

("Q -- Why start with two parameters and add more later?", """
Four reasons, and the first is the important one.

1. **A fit cannot tell you that it was under-determined.** Train four parameters against a
   measurement that sees one direction and the optimiser still returns four numbers, the loss
   still goes down, and nothing in the output says "three of these were decided by where you
   started". The failure is silent. This is not hypothetical: in the old fork two of the three
   trained parameters ended at 0.885 and 0.887, moving together because a single target number
   could not tell them apart.
2. **The physics names one family.** Three independent lines point at ring-to-backbone. Nothing
   asks the water families for a large move -- the published fix wants x0.897 and x0.824-1.000
   from them, small corrections.
3. **The water interactions are anchored to experiment.** Martini's strengths with water were
   fitted to measured partitioning free energies. When two answers fit equally well, prefer the
   one that leaves the experimentally anchored part alone.
4. **Each stage is a checkpoint that can fail informatively.** If Stage 1 converges only by
   pushing ring-to-ring well past the x1.000 the published fix wants, that is a *result*: it says
   the two-molecule level alone cannot get there. Train everything at once and that signal is
   buried. This is exactly what happened -- ring-to-ring landed at 1.43 -- and it was predicted in
   writing before the run.

**And it was turned into an experiment.** Four runs, identical except the trainable set and the
starting point: the 2-parameter space from two starts, and the old forks' exact 3-parameter space
from two starts. The criterion is *not* which fits better -- more parameters always fit at least
as well. It is whether two runs from different starts agree.

Result for the 2-parameter pair: landing points 0.030 apart, which is 3 % of the allowed range,
with depths agreeing to 0.12 kJ/mol. The prediction, written down in advance, was "a few per
cent". The 3- and 4-parameter comparisons follow the same design and are reported the same way,
whatever they show.
"""),

("What was run, in one place", """
**The previous campaign (equilibrium_measurements_2026_08)** -- 266 umbrella windows, 48 unbiased runs, three
1.25 us trajectories analysed, 28 archived reference trajectories re-analysed. That work supplied
the objection, the dimer free energies for all three force fields, the monomer-detachment profile
that step two will use, and the contact-composition measurement on a matched aggregate.

**The pre-flight (phase0_preflight)** -- five checks, about one hour of computer time plus
files that already existed. Estimator agreement, discrimination between tube-formers and
non-formers, sensitivity and safe step size, identifiability, and a direct 93-window verification
of the cheap protocol. Two later additions: the real bead-swap comparison (0.07 kJ/mol) and the
processor-versus-card benchmark.

**The fork (FF_self_assembly_PMF)** -- built from the plan, then:
- Phase 5: estimator agreement at full length, all three checks pass.
- Phase 5b: the published tube-forming point evaluated directly; the simulation-settings deviation
  measured and closed at 0.24 kJ/mol.
- Phase 5c: the four-part equilibration evidence package, including the forward-versus-reverse
  audit that does not fully pass.
- Phase 6: 200 rounds, 25 re-simulations, 2 h 36 min, landed inside the success band.
- Phase 6b: three of four comparison runs complete; the headline 2-parameter pair agrees to 3 %.

**What is not solid.**
- Forward versus reverse disagree by 6 % in the repulsive wall; one run each, no repeats.
- The Phase 6 trajectory was still slowly moving at round 200 rather than settled.
- Ring-to-ring landed at 1.43 where the published fix wants 1.00 -- predicted, but it means the
  dimer level alone cannot reach the target curve without over-strengthening that family.
- Every free-energy number is a single run; the error bars are within-run, not run-to-run.
- Nothing here is evidence about nanotubes. That is step three.
"""),
]

# ============================================================ write both files
prs.save(PPTX)

lines = ["# Speaker notes -- Master's Thesis Seminar, 10.08.2026",
         "## A new optimisation target for Martini 3", "",
         f"{len(DECK)} slides. Follow-up to the 04.08 talk (`SPEAKER_NOTES.md`), same deck design:",
         "the slides are almost all figure, so everything below is meant to be said rather than",
         "read. Each entry names the figure and the run behind it, so you can check you are on the",
         "right slide.", "",
         "Generated by `make_slides_v2.py` together with the .pptx, so the two cannot drift apart.",
         "", "---", ""]
for i, d in enumerate(DECK, 1):
    lines.append(f"## Slide {i} -- {d['title']}")
    lines.append("")
    if d.get("figure"):
        lines.append(f"*Figure:* `{d['figure']}`")
        lines.append("")
    if d.get("prov"):
        lines.append(f"**Run:** {d['prov']}")
        lines.append("")
    if d.get("missing"):
        lines.append(f"> **MISSING FIGURE:** `{d['missing']}`")
        lines.append("")
    lines.append(d["note"].strip())
    lines.append("")
    lines.append("---")
    lines.append("")
lines += ["", "# Background, for the questions afterwards", "",
          "The section above is what to say while each slide is up. This section is the reasoning",
          "behind each decision, written as the question that prompted it -- because that is how",
          "these decisions actually arrived.",
          "", "---", ""]
for title, body in TASKS:
    lines.append(f"## {title}")
    lines.append("")
    lines.append(body.strip())
    lines.append("")
    lines.append("---")
    lines.append("")

NOTES.write_text("\n".join(lines))

n_missing = sum(1 for d in DECK if d.get("missing"))
print(f"wrote {PPTX.name}  ({len(DECK)} slides, {n_missing} missing figures)")
if n_missing:
    for d in DECK:
        if d.get("missing"):
            print("   MISSING:", d["missing"])
print(f"wrote {NOTES.name}")

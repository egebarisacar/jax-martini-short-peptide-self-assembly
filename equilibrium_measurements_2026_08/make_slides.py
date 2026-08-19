#!/usr/bin/env python3
"""
make_slides.py -- build the seminar deck and its speaker notes.

The deck is deliberately plain and almost wordless: white background, dark-red
titles, black body text, and the figure given as much of the slide as it can
take. It matches the earlier Master's Thesis Seminar decks.

Every explanation lives in SPEAKER_NOTES.md, numbered slide by slide, because
the talk is spoken rather than read off the screen. Both files are written by
this one script so they can never drift apart.
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
PPTX = HERE / "FF_martini_seminar_04082026.pptx"
NOTES = HERE / "SPEAKER_NOTES.md"

W, H = Inches(13.333), Inches(7.5)
BLACK, GREY, DARKRED = RGBColor(0, 0, 0), RGBColor(0x66, 0x66, 0x66), RGBColor(0x8B, 0, 0)

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]

DECK: list[dict] = []          # one entry per slide, for SPEAKER_NOTES.md


# What was actually run to produce each figure. Shown as a small grey line under
# the slide title and repeated at the top of that slide's speaker note, so the
# provenance travels with the plot instead of living only in the report.
PROV = {
"01_optimizer_diagnostics/figures/T0-4_gradient_support.png":
  "Optimiser run phase8-ff50-prescreen | 50 FF, 100 iterations, 28 resamples | 75 ns per resample "
  "(3e6 x 25 fs) | 31 frames per reference ensemble | 303 K | 3 trainable epsilon groups",

"04_concentration_scan/figures/B-1_largest_cluster_fraction.png":
  "48 unbiased runs | box fixed at 14.0 nm | N = 15-660 FF, 9.6-448 mM | dispersed AND seeded start "
  "| 200 ns each (1e7 x 20 fs) | 303 K, 1 bar | Martini 2.1-E, 2.1-C, 3 | cluster cutoff 0.60 nm",
"04_concentration_scan/figures/B-2_hysteresis_gap.png":
  "Same 48 runs | gap = |dispersed start - seeded start| in largest-cluster fraction | mean over the "
  "last 100 ns of each 200 ns run",
"04_concentration_scan/figures/B-3_free_monomer.png":
  "Same 48 runs | free monomer = molecules in no cluster at the 0.60 nm cutoff | mean over the last "
  "100 ns | one-molecule floor of the 14.0 nm box = 0.65 mM",
"04_concentration_scan/figures/B-4_time_series_120FF.png":
  "N = 120 FF, 77.5 mM, box 13.70 nm | 200 ns, frames every 0.4 ns | both starting states | "
  "Martini 2.1-E and 3",

"06_atomistic_replication/figures/R-1_replicated_dimer_pmf.png":
  "2 FF + water, box NPT-relaxed to 4.90 nm (28 mM) | 300 K, 1 bar | 25 umbrella windows, "
  "0.30-1.50 nm at 0.05 nm | k = 1000 kJ/mol/nm2 | 2 ns eq + 20 ns production per window | MBAR",
"06_atomistic_replication/figures/R-2_replicated_well_depth.png":
  "Same 75 windows (25 x 3 force fields) | depth from the MBAR profile, error from 40 bootstrap "
  "replicates of the whole estimator",

"03_dimer_free_energy/figures/A-5_dimer_reference_comparison.png":
  "This work: 2 FF, box 7.77 nm, 39 windows 0.30-2.20 nm, k = 1000, 150 ns each, gmx wham + 200 "
  "bootstraps, 303 K | grey points quoted from outside, not run here",

"09_rg_umbrella_plumed/figures/PL-1_rg_is_ill_defined.png":
  "120 FF, box 13.69 nm, 77.5 mM | PLUMED 2.10.1 GYRATION with WHOLEMOLECULES | measured on real "
  "frames, no bias applied",
"09_rg_umbrella_plumed/figures/PL-3_coordination_window_overlap.png":
  "120 FF, box 13.69 nm | 13 umbrella windows on the intermolecular coordination number "
  "(R_0 = 0.6 nm) | k = 0.004 kJ/mol per unit2 | 2 ns eq + 20 ns production | PLUMED-patched "
  "GROMACS 2025.0",
"09_rg_umbrella_plumed/figures/PL-2_coordination_assembly_free_energy.png":
  "Same 13 windows | mean-force integration, not MBAR | started from a seeded 120-FF aggregate | "
  "303 K, 1 bar | Martini 2.1-E",

"09_rg_umbrella_plumed/figures/PL-2_solvation_assembly_free_energy.png":
  "Same 120-FF system and protocol as PL-2 above, but the biased coordinate is the peptide-water "
  "contact count (R_0 = 0.6 nm), the CG analogue of SASA | 13 windows spanning 2200-7200 contacts | "
  "k = 0.004 | 2 ns eq + 20 ns production | mean-force integration",
"09_rg_umbrella_plumed/figures/PL-3_solvation_window_overlap.png":
  "Same 13 solvation windows | window s.d. 24 against a spacing of 417 -- no overlap, same as the "
  "coordination run",

"05_assembly_free_energy/figures/C2-1_pmf_corrected.png":
  "One FF pulled off an 80-FF aggregate carved from a real trajectory | backbone restrained at "
  "1000 kJ/mol/nm2 | 24 windows 2.70-5.00 nm, k = 1000 | 50 ns each, 10 ns discarded | 303 K",
"05_assembly_free_energy/figures/C1_seed_stability.png":
  "The SAME carved 80-FF aggregate given to both force fields | unrestrained | 5 ns | 303 K | "
  "cluster cutoff 0.60 nm",

"08_assembly_alternatives/figures/AL-1_second_virial_coefficient.png":
  "No new simulation: integral over the replicated dimer PMFs above | 0.48-1.52 nm, hard core below "
  "| error from 200 resamples of w(r) inside its bootstrap band | 300 K",
"08_assembly_alternatives/figures/AL-2_unbiased_dimerisation_free_energy.png":
  "No bias: cluster-size histograms of the unbiased runs at N = 15, 30, 60 FF | box 14.0 nm | last "
  "100 ns of 200 ns | 0.60 nm contact cutoff | standard state 1 mol/L | 303 K",

"02_unbiased_comparison/figures/D-1_rdf_sidechain.png":
  "Three unbiased 1200-FF runs | box 24.5 nm | 1.25 us each | 20 frames from the last 125 ns | "
  "303 K | intermolecular pairs only | each curve normalised to its own peak",
"05_assembly_free_energy/figures/M-1_matched_contact_composition.png":
  "Both force fields on the SAME restrained 80-FF aggregate | matched at 38.3 vs 40.7 total contacts "
  "per molecule | 0.60 nm cutoff | intermolecular only",
"07_summary/figures/S-1_free_energy_summary.png":
  "Three independent calculations: dimer PMF (2 FF, 39 windows), monomer detachment (80-FF "
  "restrained aggregate, 24 windows), coexistence (48 unbiased runs, 14.0 nm box)",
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
    pic.left = int((W - pic.width) / 2)
    DECK[-1]["figure"] = png


def three_fig_slide(title_text, pngs, prov, note):
    """One row of three panels, one per force field.

    Used where a single combined plot carried six series and stopped being
    readable from the back of a room.
    """
    s = slide(title_text, note, kind="figure")
    if prov:
        tf = tbox(s, Inches(0.55), Inches(1.14), Inches(12.2), Inches(0.45))
        para(tf, prov, size=11.5, color=GREY, first=True, space_before=0)
        DECK[-1]["prov"] = prov
    width = Inches(4.32)
    gap = Inches(0.09)
    left0 = (W - 3 * width - 2 * gap) / 2
    used = []
    for k, png in enumerate(pngs):
        f = HERE / png
        if not f.exists():
            DECK[-1].setdefault("missing", png)
            continue
        pic = s.shapes.add_picture(str(f), int(left0 + k * (width + gap)), Inches(2.15),
                                   width=int(width))
        used.append(png)
    DECK[-1]["figure"] = ", ".join(used)
    return s


def fig_slide(title_text, png, note):
    s = slide(title_text, note, kind="figure")
    figure(s, png)
    return s


# ============================================================ cover
s = slide("", "Title slide. Give the date and your name, then go straight to the task list.",
          kind="cover")
tf = tbox(s, Inches(1.0), Inches(1.55), Inches(11.3), Inches(2.6))
para(tf, "Master's Thesis", size=66, first=True, space_before=0, align=PP_ALIGN.CENTER)
para(tf, "Seminar", size=66, space_before=0, align=PP_ALIGN.CENTER)
tf = tbox(s, Inches(1.0), Inches(4.30), Inches(11.3), Inches(1.3))
para(tf, "04.08.2026", size=26, color=GREY, first=True, space_before=0, align=PP_ALIGN.CENTER)
para(tf, "Ege Baris Acar", size=26, color=GREY, space_before=2, align=PP_ALIGN.CENTER)

# ============================================================ tasks
s = slide("Tasks:", """Read the five items out quickly.

The first one is the objection about the optimisation setup. I will show it measured rather
than just argued.

One thing to flag now so it is not a surprise later: item 3 asks to bias the radius of
gyration or the SASA. GROMACS cannot do that on its own, so I built a PLUMED version of it.
Then it turned out the radius of gyration does not work on this system, for a reason worth
showing. I come back to that.""")
bullets(s, [
    ("What is the issue with the current setup?", ""),
    ("Concentration vs largest cluster fraction", ""),
    ("different concentrations, same box size, Martini 2.1", "sub"),
    ("Free energy profile of FF dimerisation", ""),
    ("umbrella sampling on the COM distance, MBAR, Martini 2.1 and 3", "sub"),
    ("Free energy profile of FF sphere assembly", ""),
    ("more FF, bias the Rg or the SASA, Martini 2.1", "sub"),
    ("Analyse Martini 2.1 vs 3 unbiased", ""),
    ("the 1.25 us runs: bond lengths, dihedrals, bead types", "sub"),
], y=Inches(1.65))

# ============================================================ 1 issue
s = slide("What is the issue with the current setup?", """This is the objection. Go slowly, the rest of
the talk rests on it.

The second bullet is the important one. DiffTRe is not simply "run a simulation and measure
something". The maths only works if the frames you reweight came from the force field's
equilibrium distribution. If the run is stopped early, the frames are just a snapshot of a
system still changing, and the average you compute is not the average of anything.

The distinction that matters: this is a coverage problem, not a noise problem. Averaging over
more frames does not help. If the simulation never visited a region, no amount of reweighting
can tell you what happens there.

The next slide is the measurement.""")
bullets(s, [
    ("DiffTRe estimates  <O> = integral O(x) pi(x) dx  by reweighting frames from a "
     "reference ensemble", ""),
    ("That is an estimate of something only if those frames are a sample of the force "
     "field's Boltzmann distribution", ""),
    ("The resampling simulations are stopped after a fixed number of steps, long before "
     "that", ""),
    ("So every top-down target is computed from whatever state the trajectory was in when "
     "the step budget ran out", ""),
], y=Inches(2.0), size=22)

fig_slide("How long equilibration actually takes",
          "04_concentration_scan/figures/B-2_hysteresis_gap.png",
          """The optimiser's own output cannot settle this, so I
ran new simulations long enough to show what equilibration actually costs.

What is on the plot: for each concentration, the difference between the answer you get starting
from randomly placed molecules and the answer starting from a preformed clump. At equilibrium
that difference is zero, because an equilibrated system has forgotten where it started.

The numbers: Martini 2.1 still differs by up to 0.57 after 200 ns. Martini 3 agrees to within
0.006.

The catch, and say it out loud: Martini 3 agrees only because nothing sticks together. There is
no slow process to get stuck in. That is agreement by having nothing to disagree about.

Then connect it back: the optimiser uses 75 ns on 50 molecules. These runs are 200 ns on up to
660 molecules and still have not converged.

The sharpest way to put it: the gap is worst exactly where the force field works. Optimising
Martini 3 pushes it towards Martini 2.1 behaviour, so it moves into the regime where the
sampling protocol stops being valid — and nothing in the loss function notices.""")

s = slide("Concentration vs largest cluster fraction", """Setup for task 1.

The box is fixed at 14 nm and only the number of molecules changes, so concentration is the
only thing that varies.

The important decision was running every concentration twice, from two different starting
points. If 200 ns were enough, both would give the same answer. That one choice turned this
from a nice-looking curve into a measurement of how far off equilibrium we are.""")
bullets(s, [
    ("Box held fixed at 14.0 nm, only the number of FF changes", ""),
    ("8 concentrations, 9.6 to 448 mM", ""),
    ("Every concentration run from TWO starting states: dispersed and seeded", ""),
    ("200 ns each, Martini 2.1-E, 2.1-C and Martini 3", ""),
], y=Inches(2.1), size=22)

three_fig_slide("Largest cluster fraction against concentration",
    ["04_concentration_scan/figures/B-1a_largest_cluster_m21E.png",
     "04_concentration_scan/figures/B-1b_largest_cluster_m21C.png",
     "04_concentration_scan/figures/B-1c_largest_cluster_m3.png"],
    "48 unbiased runs | box fixed at 14.0 nm | N = 15-660 FF, 9.6-448 mM | 200 ns each "
    "(1e7 x 20 fs) | 303 K, 1 bar | cluster cutoff 0.60 nm | filled = dispersed start, "
    "open = seeded start",
    """The plot the task asked for, one panel per
force field. In each panel the filled line starts from randomly placed molecules and the open
line starts from a preformed clump.

Left and middle, the two Martini 2.1 variants: they aggregate at every concentration tested,
even the lowest. Right, Martini 3: essentially nothing until 400 mM.

Now the real finding. In the Martini 2.1 panels the two lines never meet. In the Martini 3
panel they sit on top of each other. So for the force field that actually assembles, this is
not an equilibrium curve.

What that means for the plan: do not fit a sigmoid to this and use the midpoint as a target the
way melting temperature is used in the reference paper. The quantity has not converged where it
matters.""")

three_fig_slide("Free monomer concentration",
    ["04_concentration_scan/figures/B-3a_free_monomer_m21E.png",
     "04_concentration_scan/figures/B-3b_free_monomer_m21C.png",
     "04_concentration_scan/figures/B-3c_free_monomer_m3.png"],
    "Same 48 runs | free monomer = molecules in no cluster at the 0.60 nm cutoff | mean over the "
    "last 100 ns | log-log | dotted diagonal = every molecule free | one-molecule floor 0.65 mM",
    """This is the quantity that does converge, so it is the usable
target.

On the plot: how much monomer is left dissolved, against how much you put in. The dotted
diagonal is what you would see if nothing aggregated at all. Where the curve flattens is the
saturation concentration — past that point, extra material just makes the clump bigger instead
of raising the dissolved concentration.

Numbers: Martini 2.1-E is at or below 1.14 mM, Martini 2.1-C at or below 1.71 mM, Martini 3 at
or above 77 mM. That is a difference in transfer free energy of at least 10.6 kJ/mol.

Say "at or below" carefully. One single molecule in this box is already 0.65 mM, so for
Martini 2.1 we only know the value is small, not what it is. Being clear about that is more
useful than quoting a number that looks precise.

Worth adding: at 77 mM the two observables disagree — the cluster measure says 0.50, the free
monomer says 0.17 mM. That tells you the slow step is clumps merging with each other, not
single molecules attaching.""")

three_fig_slide("Did anything converge?",
    ["04_concentration_scan/figures/B-4a_time_series_m21E.png",
     "04_concentration_scan/figures/B-4b_time_series_m21C.png",
     "04_concentration_scan/figures/B-4c_time_series_m3.png"],
    "N = 120 FF, 77.5 mM, box 13.70 nm | 200 ns, frames every 0.4 ns | both starting states",
    """The same point as the hysteresis slide, but shown in time, at one
concentration (120 molecules, 77 mM).

Martini 3, right panel: the two starting points meet, and they meet early.

Martini 2.1, left and middle: they never meet in 200 ns.

Repeat the caveat once, because it is the thing people misread. Martini 3 converges because
nothing aggregates.""")

s = slide("Free energy profile of FF dimerisation", """Setup for task 2.

If the audience needs umbrella sampling explained, keep it to this: you cannot measure the free
energy of an arrangement the system never visits, and the interesting arrangements are rare. So
you add a spring that holds the two molecules at a chosen distance, sample there, and repeat at
a ladder of distances. Each one is a "window". Because you chose the spring, you know exactly
what it added, so you can subtract it afterwards and stitch the windows into one curve. MBAR is
the method that does the stitching.

Why I did it twice: a colleague ran the same calculation atomistically. Their setup and mine
differed in seven places at once, so if the answers disagreed I could not say why. So I copied
their protocol exactly in coarse grain — same box, temperature, spring constant, window
spacing, run length, estimator. Then anything left over is the resolution difference, not a
bookkeeping difference.""")
bullets(s, [
    ("Umbrella sampling on the FF-FF centre-of-mass distance", ""),
    ("Harmonic bias per window, k = 1000 kJ/mol/nm2, combined with MBAR", ""),
    ("In-house protocol: 39 windows, 0.30 to 2.20 nm, 150 ns each", ""),
    ("The atomistic protocol replicated exactly in CG, all three force fields", ""),
], y=Inches(2.1), size=21)

fig_slide("Dimer PMF, all three force fields",
          "06_atomistic_replication/figures/R-1_replicated_dimer_pmf.png",
          """The main result for the dimer.

Point at the two overlapping curves first. Martini 2.1-E gives 6.59 kJ/mol and 2.1-C gives
6.51, each with an error of 0.28 — the same within error.

This range originally stopped at 0.50 nm and was later extended inward to 0.30, four more
windows per force field. Worth saying what that changed: the depths did not move, each landed
inside its old error bar, so the short cut-off was not hiding anything. What it added is the
left-hand wall. Before, the Martini 2.1 curves just ran off the edge of the plot; now they are
complete wells, crossing zero at about 0.42 nm. It also sharpens the Martini 3 statement — it
is not a shallow well, it is repulsive from 0.895 nm inward and reaches plus 11.5 kJ/mol at
0.35 nm. Where the other two have a minimum, Martini 3 has a wall.

Why that matters: the only difference between those two variants is a bond stiffness inside
each molecule. A dimer binding energy does not feel that. So the elastic-versus-constraint
choice can be dropped as something to optimise. My separate in-house run says the same thing:
7.80 against 7.41.

Then Martini 3 in green: it pushes the molecules apart out to 0.85 nm and is flat after that.
There is no minimum. Its apparent 0.40 kJ/mol well is smaller than the noise, which is the next
slide.""")

fig_slide("Well depth, with the noise floor",
          "06_atomistic_replication/figures/R-2_replicated_well_depth.png",
          """This slide is about how the error bars were made,
because two different mistakes would each have invented a Martini 3 dimer.

First, what bootstrapping is, in one sentence: you have one dataset, you want to know how much
the answer would wobble if you had run the simulation again, so you build many fake datasets by
drawing samples from the one you have (with repeats allowed), redo the whole analysis on each,
and the spread of those answers is your error bar.

Mistake one. pymbar gives you an uncertainty, but it measures the uncertainty relative to the
lowest point of the curve. I report the depth relative to the flat part at large separation.
Those are different numbers, so its error bar was describing something I was not quoting. For
Martini 3 it came out as exactly the same value at every point, which is a sign something is
wrong rather than a measurement. I replaced it by bootstrapping the entire analysis — resample,
re-run MBAR, re-apply the corrections, look at the spread.

Mistake two is more interesting. If a curve is genuinely flat, and you ask a computer for its
lowest point among 60 bins, you always get a negative number, because it finds the deepest
random dip. Bootstrapping cannot catch this, because every fake dataset finds the same dip.
Taken at face value Martini 3's "0.40 plus or minus 0.09" looks like a 4.4-sigma result.

So every depth is now compared against the grey floor on the plot. The floor is whichever is
largest of: twice the error bar, three times how bumpy the curve is in the region that should
be flat, and thermal energy kT. Martini 3 falls inside the floor, so I report it as no well at
all rather than a small one.

One more caution about reading positions off these plots. The bottom of the well is flat — the
curve stays within 0.3 kJ/mol of its minimum over about 175 picometres. When I extended the
range inward, Martini 2.1-E's reported minimum moved from 0.631 to 0.717 nm while its depth did
not change at all: the lowest-point search just picked a different spot in the same flat
trough. So quote the depth, and treat the position as plus or minus 0.1 nm.""")

fig_slide("Compared with atomistic calculations",
          "03_dimer_free_energy/figures/A-5_dimer_reference_comparison.png",
          """Two separate things here.

First, my own cross-check. Two of my protocols share no analysis code: 39 windows analysed with
gmx wham, versus 25 windows analysed with pymbar MBAR. Both say Martini 3 has no dimer. They
differ on Martini 2.1-E by 1.2 kJ/mol — 7.80 against 6.59 — which is bigger than either error
bar. So changing the protocol moves this number by about 1 kJ/mol, and any target specified
more tightly than that would be specifying noise.

If asked why my in-house box is 7.77 nm while the colleague used 4.89: they are two different
calculations, not one. The in-house run came first and was designed for a wider separation
range, out to 2.2 nm, so the box has to be big enough that the two molecules never see their
own periodic images. The replication of their protocol does use their box — it relaxes to
4.90 nm, and that is the calculation on the previous two slides.

Second, the grey points, which I did not measure. One is the colleague's CHARMM36 value, about
3.4 plus or minus 2.0, and I read it off a figure rather than from data. The other is a
published all-atom value of 29.3 plus or minus 2.1, from Anderson, Lake and McCullagh, Journal
of Physical Chemistry B 2018, volume 122, pages 12331 to 12341, using the ff14ipq force field.
That comes from their body text — "the global minimum of the PMF is at 6.25 angstrom with a
depth of 7.0 plus or minus 0.5 kcal/mol" — converted at 4.184 kJ per kcal.

Worth knowing if someone checks: their own figure caption gives 6.31 kcal/mol for the same
well, which is 26.4 kJ/mol, about 3 lower. Their shoulder disagrees the same way. I used the
body number because it is the only one with an error bar, but the real uncertainty on that
reference is wider than the plus or minus 2.1 I quote.

Those two disagree with each other by a factor of 8.6 — much more than either disagrees with
Martini 2.1. So neither can be used to set an absolute target yet. Only my internal Martini 2.1
versus Martini 3 comparison is safe, because that one holds the protocol fixed.""")

# ============================================================ 4 assembly
s = slide("Free energy profile of FF sphere assembly", """Setup for task 3, and the one place I changed
the protocol.

Be direct about it. GROMACS can only bias simple geometric things — a distance, an angle, a
dihedral. A radius of gyration or a surface area is not one of those. AWH does not help either,
because it also runs on those same coordinates. You need PLUMED compiled into GROMACS.

So I built it: a separate conda environment, PLUMED 2.10.1, GROMACS 2025 patched and rebuilt
from source. Mention that the main campaign used 2025.3 and the patched build is 2025.0,
because that is the version PLUMED has a patch for. Only the biased runs use it.

Next slide is what happened when I actually tried the radius of gyration.""")
bullets(s, [
    ("The task asked to bias the radius of gyration or the SASA", ""),
    ("GROMACS biases only geometric pull coordinates; AWH runs on those too", ""),
    ("PLUMED 2.10.1 compiled into GROMACS 2025 in a separate environment", ""),
    ("Then three bias-free routes measured alongside", ""),
], y=Inches(2.1), size=21)

fig_slide("Radius of gyration",
          "09_rg_umbrella_plumed/figures/PL-1_rg_is_ill_defined.png",
          """A negative result, but a clean one, and it is measured rather than
argued.

With PLUMED working I measured the radius of gyration of all 120 peptides directly, for every
force field and both starting points. These are the final frames of the 200 ns runs from task 1
— same systems, no bias applied, just measuring.

The box is 13.7 nm. The dashed line is the box edge, the dotted line is half the box. Five of
the six bars are above half the box, and one is two and a half times the whole box.

Why: the 120 molecules are not bonded to each other. PLUMED's tool for stitching a molecule
back together across the periodic boundary works by following bonds, and there are no bonds
between separate molecules. So it cannot tell whether two molecules are neighbours or on
opposite sides of the box, and the radius of gyration ends up measuring how the periodic copies
are spread out, not how big the clump is.

Note the one exception: Martini 2.1-C seeded, at 5.45 nm, does fit inside half the box, because
that is a single tight clump. But the dispersed end of the same force field is 9.00 nm, and you
need both ends to bias across the range. So the coordinate cannot span what you need.

What this cost in practice: a spring pulling towards a sensible 2.5 nm, against an apparent
14.8 nm, produced a bias energy of six hundred thousand kJ/mol and the simulation exploded on
the first step.

Same argument rules out SASA, by the way. PLUMED's surface-area tools assign radii to individual
atoms by element. A Martini bead stands for four heavy atoms, so those numbers do not mean
anything here.""")

fig_slide("The windows cannot be combined with MBAR",
          "09_rg_umbrella_plumed/figures/PL-3_coordination_window_overlap.png",
          """This is a methods slide. It is worth the time
because the same problem will come up in any assembly free energy calculation.

Quick recap of the vocabulary, in case it is needed.

A collective variable is one number that summarises the whole system, so you can watch assembly
happen along a single axis. Here it is the coordination number: count how many pairs of peptide
beads are within 0.6 nm of each other. More contacts means more assembled. Unlike the radius of
gyration this works fine with periodic boundaries, because it only ever looks at distances
between pairs.

Umbrella sampling: add a spring that holds that number near a chosen value, run, then repeat at
a series of values. Each run is a window. Afterwards you subtract the known spring energy and
join the windows into one free energy curve.

Now the problem. For the windows to be joined, neighbouring windows have to sample some of the
same values — they have to overlap. On this plot each point is a window: the bar shows how much
the coordination number wandered within that window. The wander is about 24. The windows are
spaced 350 apart. So they do not overlap at all, and WHAM and MBAR simply cannot be used.

And this is not a bad choice of spring stiffness. It is forced. The free energy drops steeply
along this coordinate, so a soft spring cannot hold the system where you want it, and a spring
stiff enough to hold it pins the system so tightly that the window becomes narrow. You cannot
get both.

The fix, and it is a standard one: use the average force instead. In each window, at
equilibrium, the average pull from the spring is exactly balanced by the slope of the free
energy at that point. So each window gives you the slope. Collect the slopes from all windows
and integrate them, and you have the curve. This needs no overlap at all.

So: yes, solved, just with a different estimator than planned. The error bars come from
splitting each window's own time series into blocks, so a window that had not settled shows up
as a wide bar rather than a confident wrong number.""")

fig_slide("Assembly free energy of 120 FF molecules",
          "09_rg_umbrella_plumed/figures/PL-2_coordination_assembly_free_energy.png",
          """This is the number the task was after.

What delta F means here: the free energy difference between a loosely connected state on the
left and a fully assembled clump on the right. Free energy is what decides which state the
system prefers, so a negative delta F going right means assembly is downhill — the system wants
to be assembled. The size tells you by how much.

The number is minus 772 plus or minus 9 kJ/mol for the whole 120-molecule system, which works
out at minus 6.43 per molecule. The curve falls steadily and flattens at the right, so the
preferred state is the fully assembled one. Martini 2.1 wants to aggregate, strongly.

Two caveats, and say them rather than waiting to be asked. The run starts from a preformed
clump, so the left-hand windows are a clump being pulled apart, not a genuinely dissolved
solution — that would sit further left, near 2100. So this is part of the range, not all of it.
And the curve is still drifting down slightly at the last window, so the true minimum may be
past where I stopped.

The useful cross-check: 6.43 kJ/mol per molecule sits between the dimer well of 6.59, which is
one molecule binding to one partner, and 20.47 for pulling a molecule off an 80-molecule clump,
which is one molecule surrounded by many. That ordering is exactly what you expect if binding
gets stronger with more neighbours, and it comes from three unrelated calculations.

If asked why there is no Martini 2.1-C curve here: I only ran this for 2.1-E. Given the two
variants came out identical in every other measurement, I did not spend the CPU time twice.""")

fig_slide("The same calculation on the SASA analogue",
          "09_rg_umbrella_plumed/figures/PL-2_solvation_assembly_free_energy.png",
          """The same calculation, but along the other
coordinate — the one standing in for SASA.

The reasoning: SASA measures how much of the peptide surface the solvent touches. In a
coarse-grained model with explicit water beads, you can just count how many water beads are in
contact with peptide beads. Same idea, and unlike SASA it is a distance count, so periodic
boundaries are not a problem.

The measured range: about 2170 water contacts for an assembled clump against 7085 for a
dispersed one. That ratio is 3.27 — which happens to be the same range the aggregation
propensity target of 3.3 to 3.8 was set from. So this is the equilibrium version of the
quantity the current objective is built on.

The result: plus 1253 kJ/mol to re-solvate the system, that is plus 10.45 per molecule. Positive
because this axis runs the other way — more water contacts means less assembled.

One detail worth pointing out: the slope gets steeper as you add water contacts. Pulling in the
last waters is about thirteen times harder than the first ones. That is the clump resisting
being taken apart.

So two independent coordinates, biased separately, give the same answer from opposite
directions.""")

fig_slide("Monomer detachment from an 80-molecule aggregate",
          "05_assembly_free_energy/figures/C2-1_pmf_corrected.png",
          """The first of the routes that needs no
PLUMED, because the coordinate is just a distance and GROMACS can bias that directly.

What is measured: the free energy cost of pulling one molecule off a preformed 80-molecule
clump whose backbone is held in place.

Numbers: 20.47 plus or minus 0.21 kJ/mol for Martini 2.1-E, at least 4.66 for Martini 3, and
16.3 kJ/mol difference at the matched separation.

The physics worth pointing out: compare this to the dimer. Martini 2.1 goes from about 3 kT for
one partner to about 8 kT inside a clump. So binding gets stronger the more neighbours you have.
That is why a weak pair interaction can still build a nanotube, and why the dimer on its own
would have been a misleading target.

The honest caveat: the clump's backbone is restrained, so this is binding to a fixed structure,
not to a freely moving aggregate.""")

fig_slide("Does a preformed aggregate survive?",
          "05_assembly_free_energy/figures/C1_seed_stability.png",
          """This one was not planned. Building the previous
calculation needed a preformed clump, and handing the same clump to both force fields cost
nothing extra.

The result: Martini 2.1-E keeps all 80 molecules together for 5 ns. Martini 3 breaks it into 13
pieces, the biggest holding 6 molecules.

Why this settles something that dispersed simulations never could: taking apart an existing
clump does not need to get over any barrier. It either happens or it does not. If Martini 3 had
simply been slow to form a clump, a ready-made one would have sat there quite happily. It does
not — it falls apart in nanoseconds.

So Martini 3's problem with this peptide is that the assembled state is not stable for it, not
that it takes too long to find. No amount of extra simulation time would have helped.

Two things to land: this retires the "maybe it just needs longer" explanation for good, and the
measurement took 5 ns.""")

fig_slide("Assembly free energy with no bias at all",
          "08_assembly_alternatives/figures/AL-2_unbiased_dimerisation_free_energy.png",
          """The last route, and it uses simulations I had
already run.

The idea: at low enough concentration, small clumps form and break up over and over inside a
single run. When that happens, counting how often you see each clump size tells you their
relative free energies directly. No spring, no preformed clump, nothing built by hand.

One correction is needed first. The raw count still depends on concentration, for a boring
reason — molecules are more likely to bump into each other when there are more of them.
Converting to a standard association constant removes that.

The numbers, and this is the point of the slide. Martini 3 gives minus 2.36, minus 2.08 and
minus 2.25 across three different concentrations — a spread of 0.3. Martini 2.1 gives minus
6.79, minus 3.48 and minus 5.19 — a spread of 3.3.

Once you have removed the concentration dependence, the answer should not depend on
concentration. Martini 3's does not. Martini 2.1's does. So the method checks itself, and what
it is picking up is the same non-equilibrium behaviour from the first part of the talk, showing
up in a completely different measurement.

If asked: I only report a clump size if it was seen forming and breaking up often enough during
the run. Martini 2.1 only passes that test up to pairs; Martini 3 up to fours.""")

# ============================================================ 5 unbiased
s = slide("Martini 2.1 vs 3, unbiased", """Task 4, the analysis of the long unbiased runs.

Bond lengths first, and these are a check rather than a result: the measured spread matches what
the force constants predict, to within 2 % for Martini 3. That tells us the runs really are what
they claim to be, which is worth establishing before drawing conclusions from them.

Dihedrals: the answer to "if there are any" is that there are none. FF is a dipeptide and
neither force field has a proper dihedral for it, only two terms keeping the rings flat. Worth
saying out loud that the side-chain flip the literature says is needed for nanotube formation
therefore has no term in either model. That is a shared limitation, and it limits what tuning
parameters alone can achieve.

Bead types: name them and move on. The next slide shows what the difference actually does.""")
bullets(s, [
    ("Three unbiased 1.25 us runs, 1200 FF, 24.5 nm box", ""),
    ("Bond lengths: widths 38 / 54 / 26 pm against force constants 1250 / 400 / 4000", ""),
    ("Dihedrals: there are NONE in either force field", ""),
    ("FF is a dipeptide; only two ring-planarity impropers each", "sub"),
    ("Bead types: Qd / Qa / SC4 in Martini 2.1, Q5 / SC4 / TC5 in Martini 3", ""),
], y=Inches(2.0), size=21)

fig_slide("Side-chain packing distance",
          "02_unbiased_comparison/figures/D-1_rdf_sidechain.png",
          """The structural fingerprint of the parameter problem.

Explain the normalisation first, someone always asks. Each curve is divided by its own maximum,
so all three peak at 1. That is on purpose: Martini 3 is dissolved in these runs, so the height
of its peak tells you how little structure there is, not where the structure sits. Only the
position of the peak can be compared, and normalising says that in the axis instead of in a
footnote.

Numbers: the side-chain peak sits at 0.625 nm in both Martini 2.1 variants and at 0.545 nm in
Martini 3. The backbone peak is basically the same in all three, 0.515 against 0.525.

So the gap between the two shells collapses from 110 picometres to 20. Martini 2.1 keeps the
aromatic rings sitting well outside the backbone; Martini 3 puts them on top of each other.

Supporting number if useful: contacts per molecule are 44.5 and 45.0 for the Martini 2.1
variants, and 2.2 for Martini 3.""")

fig_slide("The same aggregate, compared directly",
          "05_assembly_free_energy/figures/M-1_matched_contact_composition.png",
          """This is the measurement that names the parameter
that is wrong, and the trick is worth explaining because it is why the result can be trusted.

The problem with comparing contacts normally: the two force fields form completely different
amounts of structure, so any difference could just be a difference in how much aggregated. So
instead I compared them on the same 80-molecule clump, held in place, at nearly the same total
number of contacts — 38.3 against 40.7 per molecule. Now the only thing that can differ is which
kinds of contacts they are.

The number: Martini 3 makes 24 % fewer side-chain-to-backbone contacts, 0.146 against 0.193.

Why that is the answer: that is precisely the aromatic-to-backbone interaction, and that is the
one group in the parameter set the optimiser currently cannot adjust.

Three separate things agree here: the parameter values themselves, what the literature says
about which interaction is off, and this direct measurement. A separate analysis says that group
needs its strength multiplied by about 1.39, and this measurement was made without knowing that
number.""")

fig_slide("Three independent routes, one answer",
          "07_summary/figures/S-1_free_energy_summary.png",
          """Closing slide. The idea is simple: I measured the
same thing three different ways and they agree.

The three bars are all the same quantity — how much more strongly Martini 2.1 holds FF together
than Martini 3 does, in kJ/mol.

They come from completely different calculations. The first pulls two molecules apart. The
second pulls one molecule off a clump of eighty. The third does not pull anything: it just
counts how much stays dissolved across 48 ordinary simulations.

They give about 7, about 16, and at least 10.6 kJ/mol. Same sign, same rough size.

Why that matters: if one protocol had a hidden flaw, the three would not line up. They do, so
the roughly 16 kJ/mol difference is a property of the force fields, not an artefact of how I
measured it.

If asked about the grey colour: these bars are three measurements, not three force fields, so
colouring them with the force-field colours would suggest a link that is not there.""")


# ============================================================ task background
# Written after the slide notes: the same campaign organised by TASK rather than
# by slide, for the questions that come after the talk. Numbers here are the ones
# in the result JSONs, so this section and the figures cannot drift apart.

TASKS = [
("Task 0 — is the optimiser sampling equilibrium?", """
**Asked:** what is wrong with the current setup.

**The problem.** DiffTRe averages an observable by reweighting frames from an earlier
simulation. That only works if those frames came from the force field's equilibrium
distribution. The resampling runs stop after a fixed number of steps, well before that, so
every target is computed from wherever the run happened to be when it stopped. Running longer
helps; averaging harder does not, because a region the simulation never visited cannot be
recovered by reweighting.

**Done.** No new simulations. The optimiser run kept 28 reference trajectories (50 FF, 75 ns
each, 2.1 us in total), so I tested them two ways: a first-half vs second-half comparison
inside each window, and the trend across all 28.

**Found.**
- Across the run the surface area falls 190 to 77 nm2 and is still falling at the end.
- Inside a window, 24 of 28 look settled (median z = 0.79).
- N_eff never drops below its threshold, so the one automatic check never fires.
- Every morphology term in the loss correlates 0.37 or less with the parameters; SASA
  correlates 0.91.

**The point.** Each window looks fine on its own while the system as a whole drifts by a factor
of 2.5. A 75 ns window cannot see a drift that takes microseconds. N_eff cannot see it either,
because it measures something different — how similar two parameter sets are, not whether the
simulation settled.

**Not the story.** There is also a bug in the aggregation-propensity numerator (it uses a frame
from the current run instead of the fixed starting structure, so AP reads 1.0 while the system
buried 62 % of its surface). Real, but a two-line fix, and fixing it would just give a correct
number computed on the wrong ensemble. It stays in the report, not the talk.

**Caveat.** This optimiser run is a documented test run, so nothing here is a claim about FF
itself — only about the estimator.
"""),

("Task 1 — concentration vs cluster fraction", """
**Asked:** run different concentrations in the same box, plot the largest cluster fraction, and
see if it can serve as a top-down target like melting temperature does in the reference paper.

**Done.** Box fixed at 14.0 nm, only the number of molecules changes. 8 concentrations from 9.6
to 448 mM, 200 ns each, three force fields. Every concentration run **twice** — once from
randomly placed molecules, once from a preformed clump. 48 runs, none failed.

That second starting point is what made the task useful. If 200 ns were enough, both starts
would agree.

**Two build problems.** Three seeded systems blew up because the energy minimisation tolerance
was far too loose for packed structures; fixed by tightening it and adding a short settling
run. One system still failed because two rigid rings had been placed pointing at each other,
0.2 nm apart; fixed by trying 40 random rotations per molecule and keeping the best.

**Found.**
- Martini 2.1 aggregates at every concentration tested. Martini 3 does not until 400 mM.
- The two starts differ by up to 0.57 for Martini 2.1 and 0.006 for Martini 3.
- Saturation: 1.14 mM or below (2.1-E), 1.71 or below (2.1-C), 77 mM or above (Martini 3).
  At least 10.6 kJ/mol difference in transfer free energy.
- At 77 mM the cluster measure and the free-monomer measure disagree, which says the slow step
  is clumps merging, not single molecules attaching.

**Where 0.60 nm comes from.** It is the standard Martini contact distance — a bead is about
0.47 nm across, so 0.60 nm is just past touching. It is not taken from these runs' own radial
distribution functions, which put the first minimum at 0.79–0.84 nm. So it is the tighter
choice. I checked whether it matters: recomputing the cluster fraction at 0.50, 0.60, 0.70 and
0.80 nm does not move Martini 2.1-E at all (0.564 every time) or 2.1-C (0.925), because dense
clumps give the same connectivity at any sensible cutoff. Martini 3 goes from 0.034 to 0.056 —
a big relative change on a number that is near zero either way. Nothing here depends on it.

**Recommendation.** Do not use the cluster curve as a target yet — it has not converged for the
force field that works. Free monomer has, so saturation concentration is the better target.

**Caveats.** Martini 2.1's saturation value sits at the counting limit of the box (one molecule
is 0.65 mM), so it is an upper bound, not a measurement. Martini 3's agreement between starts
is agreement by having nothing to disagree about. Everything is a single run.
"""),

("Task 2 — dimerisation free energy", """
**Asked:** umbrella sampling at different separations between two FF molecules, then MBAR, for
Martini 2.1 and 3.

**Done twice, on purpose.**

*My own setup:* 39 windows from 0.30 to 2.20 nm, 150 ns each, analysed with gmx wham and 200
bootstrap resamples. Box 7.77 nm, big enough that at 2.2 nm separation the molecules do not see
their periodic images.

*The colleague's atomistic setup, copied exactly in coarse grain:* their calculation and mine
differed in seven ways at once, so a disagreement could not be traced to anything. I matched
all of it — box (relaxes to 4.90 nm), temperature, spring constant, windows every 0.05 nm,
2 + 20 ns per window, MBAR. Originally 21 windows over 0.50–1.50 nm; later extended inward to
0.30 nm for 25 per force field. 75 windows in total, none failed.

The extension changed no depth — all three moved less than their own error bars — but it added
the repulsive wall the shorter range was missing, and it showed the reported well *position* is
only good to about ±0.1 nm because the bottom is flat over ~175 pm.

Three things could not be matched and are recorded: 20 fs timestep instead of 0.5 fs (0.5 fs is
meaningless in Martini; total sampling matched instead), bead distances instead of atom
distances, and a mass-weighted centre because that is what their code biases.

**Found.**

| | mine | replicated |
|---|---|---|
| Martini 2.1-E | 7.80 ± 0.45 | 6.59 ± 0.28 |
| Martini 2.1-C | 7.41 ± 0.43 | 6.51 ± 0.28 |
| Martini 3 | 0.55 ± 0.44 | 0.41 ± 0.08 |

- The two Martini 2.1 variants are identical within error in both setups. They only differ in a
  bond stiffness inside each molecule, which a binding energy cannot feel. Together with the
  concentration scan that is three separate measurements saying so — drop it as a variable.
- Changing protocol moves the number by about 1 kJ/mol, which is more than any error bar. Any
  target set more precisely than that would be setting noise.
- Martini 2.1 aggregates strongly despite a weak pair interaction, so binding must get stronger
  with more neighbours.

**Two estimator traps.** pymbar's error bar measures uncertainty relative to the lowest point,
but I quote depth relative to the flat tail — different things, so I bootstrapped the whole
analysis instead. And asking for the lowest of 60 bins on a flat curve always returns a
negative number, because it finds the deepest random dip; bootstrapping cannot catch that, since
every resample finds the same dip. So every depth is now checked against a noise floor.

**Against all-atom.** The colleague's CHARMM36 value is about 3.4 ± 2.0 (read off a figure).
The published ff14ipq value is 29.3 ± 2.1 (Anderson, Lake & McCullagh, *J. Phys. Chem. B* 2018,
122, 12331–12341, body text: 7.0 ± 0.5 kcal/mol at 6.25 Å). Their figure caption gives 6.31
kcal/mol for the same well, 2.9 kJ/mol lower, so that reference is less certain than it looks. Those disagree with each other by 8.6×, far more than either disagrees with
Martini 2.1, so neither can anchor an absolute target. Only my internal comparison is safe.
"""),

("Task 3 — assembly free energy", """
**Asked:** same as the dimer but with more molecules, biasing the radius of gyration or the
SASA.

**The tool had to be built first.** GROMACS can only bias simple geometry — distances, angles,
dihedrals. Radius of gyration and surface area are not on that list, and AWH does not help
because it runs on the same coordinates. So: conda environment `gmx-plumed`, PLUMED 2.10.1,
GROMACS 2025.0 patched and rebuilt from source. Two gotchas: PLUMED needs `-ntmpi 1`, and
`grompp -n` fails on a reused index file so the flag is dropped.

**Then the radius of gyration turned out not to work, and that is a result.** Measured on real
frames, 120 molecules in a 13.7 nm box: 5.45 to 34.06 nm depending on force field and starting
point. Five of six values are larger than half the box.

The reason: the 120 molecules are not bonded to each other, and PLUMED's tool for reassembling
things across the periodic boundary follows bonds. With no bonds between molecules it cannot
tell neighbours from periodic copies, so the radius of gyration measures how the copies are
spread out rather than how big the clump is. A spring pulling towards 2.5 nm against an apparent
14.8 nm gave a 6×10⁵ kJ/mol bias and the run exploded immediately.

The same argument rules out SASA: PLUMED's surface-area tools assign radii per atom by element,
and a Martini bead stands for four heavy atoms.

**What replaced it.** Two coordinates that only ever look at distances between pairs, so
periodic boundaries are fine:
- **coordination number** — how many peptide bead pairs are within 0.6 nm;
- **peptide–water contacts** — the coarse-grained version of SASA. Assembled gives 2166,
  dispersed 7085; the ratio 3.27 is the same range the aggregation-propensity target of 3.3–3.8
  came from.

**A method problem.** The windows do not overlap — they wander by 24 while being spaced 350
apart — so WHAM and MBAR cannot be used. This is unavoidable: the free energy drops steeply
along this coordinate, so a soft spring cannot hold the system and a stiff one pins it too
tightly. Fixed by using the average force instead: in each window the average spring force
equals the slope of the free energy there, so collecting slopes and integrating gives the curve
with no overlap needed.

**Found.** 13 windows per coordinate, 2 + 20 ns each, none failed.
- Coordination: **−772 ± 9 kJ/mol** for the system, −6.43 per molecule.
- Solvation: **+1253 ± 13 kJ/mol** to re-solvate, +10.45 per molecule, and the slope steepens
  as you add water — the last waters are 13× harder to bring in than the first.

Two independent coordinates, biased separately, agree from opposite directions.

**Three routes that need no PLUMED at all.**
1. Pulling one molecule off an 80-molecule clump: 20.47 ± 0.21 (2.1-E) vs at least 4.66
   (Martini 3).
2. Second virial coefficient from the dimer curve, free: −16.90 (2.1-E), −15.82 (2.1-C),
   **+0.38** (Martini 3). The sign flips — in Martini 3 the two molecules push apart on
   balance. Only a two-body quantity, so it cannot tell an ordered tube from a shapeless blob.
3. Counting clump sizes in the unbiased runs: Martini 3 gives the same answer at three
   concentrations (spread 0.3), Martini 2.1 does not (spread 3.3). Since the concentration
   dependence was already removed, that spread is the non-equilibrium problem from Task 0
   showing up again.

**The unplanned result.** Building route 1 needed a preformed clump, so I gave the same clump to
both force fields. Martini 2.1 keeps all 80 together for 5 ns; Martini 3 breaks it into 13
pieces. Taking apart an existing clump has no barrier to cross, so this separates "too slow to
form" from "not stable once formed". It is the second: Martini 3's problem is thermodynamic.
Cost: 5 ns.

**Cross-check.** 6.43 per molecule sits between the dimer (6.59, one partner) and detachment
from a clump (20.47, many neighbours) — the ordering you expect if binding strengthens with
neighbours.

**Caveats.** The assembly run starts from a clump, so it covers part of the range, not all of
it, and the curve is still falling at the last window. The detachment number is binding to a
restrained structure. Martini 2.1-C was not run for the assembly or detachment calculations.
"""),

("Task 4 — Martini 2.1 vs 3 without any bias", """
**Asked:** analyse the 1.25 us unbiased runs — bond lengths, dihedrals, bead types.

**Done.** Three runs, 1200 molecules, 24.5 nm box, 20 frames from the last 125 ns. All radial
distribution functions count intermolecular pairs only; an earlier version accidentally included
the bond within each molecule, which faked a peak.

**Bond lengths** — a check rather than a result. The measured spread matches what the force
constants predict, within 2 % for Martini 3. So the runs are what they claim to be.

**Dihedrals** — there are none. FF is a dipeptide and neither force field defines a proper
dihedral for it, only two terms keeping the rings flat. Worth saying: the side-chain flip the
literature says is needed for nanotube formation therefore has no term in either model. That is
a shared limitation and it bounds what parameter tuning can achieve.

**Bead types and what they do.** Martini 2.1 uses Qd/Qa/SC4, Martini 3 uses Q5/SC4/TC5. The
consequence: the side-chain peak sits at 0.625 nm in Martini 2.1 and 0.545 in Martini 3, while
the backbone peak is the same in both. So the gap between the two shells collapses from 110 pm
to 20 pm. Contacts per molecule: 44.5 and 45.0 versus 2.2.

**The measurement that names the wrong parameter.** Comparing contacts directly is confounded,
because the two force fields form different amounts of structure. So I compared them on the same
restrained 80-molecule clump at nearly the same total contact count, leaving composition as the
only difference. Martini 3 makes 24 % fewer side-chain-to-backbone contacts. That is exactly the
aromatic-to-backbone interaction — the one group the optimiser currently cannot touch. A separate
analysis says it needs multiplying by 1.39, and this measurement was made without knowing that.
"""),

("Totals, and what is not solid", """
**Scale.** 254 umbrella windows finished — 117 dimer, 63 replication, 48 detachment, 26 PLUMED
assembly — plus 48 unbiased concentration runs at 200 ns, three 1.25 us trajectories analysed,
and 28 archived reference trajectories re-analysed. No production run failed. A 13-window radius
of gyration attempt was abandoned before production because the coordinate does not work; that
counts as a result. Everything after the GPUs were taken by another user ran on CPU.

**Why the main number can be trusted.** The dimer free energy, the detachment free energy and
the saturation concentration share no code — one pulls two molecules apart, one pulls a molecule
off a clump, one just counts what stays dissolved. They give about 7, about 16, and at least
10.6 kJ/mol. Same sign, same size. If one protocol had a hidden flaw the three would not line up.

**What is not solid.**
- Everything is a single run. No repeats.
- Martini 2.1's saturation concentration is at the box's counting limit — a bound, not a value.
- The detachment number is binding to a restrained structure, not a free clump.
- The two all-atom reference values disagree by 8.6×, so no absolute dimer target can be set.
- The assembly curve covers part of the range and may not have reached its minimum.
- Changing protocol moves the dimer number by ~1 kJ/mol, more than any error bar quoted.
- The optimiser run behind Task 0 is a test run; the conclusions are about the method, not FF.
"""),
]

# ============================================================ write both files
prs.save(PPTX)

lines = ["# Speaker notes — Master's Thesis Seminar, 04.08.2026", "",
         f"{len(DECK)} slides. The slides are almost all figure, so everything below is meant to",
         "be said rather than read. Each entry names the figure and the run behind it, so you can",
         "check you are on the right slide.", "", "---", ""]
for i, d in enumerate(DECK, 1):
    lines.append(f"## Slide {i} — {d['title']}")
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
lines += ["", "# Task background", "",
          "The section above is what to say while each slide is up. This section is for the",
          "questions afterwards: what was run for each task, why it was set up that way, what",
          "went wrong, and what the numbers are.",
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
print(f"wrote {NOTES.name}")

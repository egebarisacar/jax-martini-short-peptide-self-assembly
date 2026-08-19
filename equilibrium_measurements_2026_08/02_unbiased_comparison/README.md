# 02_unbiased_comparison — Martini 2.1 vs 3 without any bias

Analysis of three unbiased 1200-FF trajectories, 24.5 nm box, 1.25 us each, 20 frames from the
last 125 ns, 303 K.

**Script** — `analyse_unbiased.py`. All radial distribution functions count **intermolecular
pairs only**; an earlier version included each molecule's own 0.35 nm backbone bond, which faked
a peak.

**Findings** — bond-length widths track the force constants (Martini 3 within 2 % of sqrt(kT/k)),
so the runs are what they claim to be. There are **no proper dihedrals** in either force field.
The side-chain shell sits 0.625 nm out in Martini 2.1 and 0.545 in Martini 3 while the backbone
shell is unchanged, so the gap between shells collapses from 110 pm to 20 pm. Contacts per
molecule: 44.5 / 45.0 / 2.2.

#!/usr/bin/env python3
"""GPU memory for the FF systems, term by term, calibrated on a MEASURED run.

Every input is either measured on this machine (marked M) or read out of a
GROMACS log/grompp run (marked G).  The pair-list term is the only modelled
one and is given as a bracket, because the bytes GROMACS stores per stored
cluster pair are not something a log reports.
"""
import math

MB = 1024**2

# GROMACS CUDA cluster geometry, from this build's own version header:
#   "NBNxM GPU setup: super-cluster 2x2x2 / cluster 8"
CLUSTER = 8            # atoms per j-cluster
SUPER   = 8 * CLUSTER  # 64 atoms per i-supercluster
BYTES_PER_PAIR = (8, 24)   # bracket: cj index + imask (+ exclusion indices)


def pairlist_MB(n_atoms, rho, rlist):
    """Stored (supercluster, j-cluster) pairs, geometric model."""
    n_super = n_atoms / SUPER
    a = (SUPER / rho) ** (1 / 3)          # side of a cube holding one supercluster
    R = rlist + a * math.sqrt(3) / 2       # its half-diagonal extends the search
    j_atoms = 4 / 3 * math.pi * R**3 * rho
    j_clusters = j_atoms / CLUSTER
    pairs = n_super * j_clusters
    return pairs, tuple(pairs * b / MB for b in BYTES_PER_PAIR)


def nb_per_atom_bytes():
    """Short-range nonbonded task, per atom."""
    return (16    # x on the NBNxM grid, float4
            + 16  # f, float3 padded to float4
            + 4   # atom type, int
            + 4   # charge, float
            + 20) # grid cell indices, sorting and shift buffers


def resident_per_atom_bytes():
    """Extra when the whole step lives on the GPU (-update gpu -bonded gpu)."""
    return (16    # x
            + 16  # v
            + 16  # f
            + 16  # xp (constrained positions)
            + 40  # LINCS/SETTLE index and coupling arrays
            + 30) # bonded interaction index lists


def pme_per_atom_bytes():
    """PME spread/gather, per atom."""
    return (96    # theta + dtheta splines: 2 x DIM(3) x order(4) floats
            + 24  # fractional coords (3 float) + grid line indices (3 int)
            + 4   # PME coefficient (charge)
            + 16) # PME force buffer


def pme_grid_MB(nx, ny, nz):
    real    = nx * ny * nz * 4 / MB
    complex_ = nx * ny * (nz // 2 + 1) * 8 / MB
    work    = max(real, complex_)          # cuFFT work area, same order
    solve   = complex_                      # a second complex buffer for the solve
    return real + complex_ + work + solve


# ---------------------------------------------------------------- calibration
# MEASURED (M): the project's own 800-molecule coarse-grained held-out test.
#   nvidia-smi reports 168 MiB for this process (important.md Q49.7).
# (G) from its md.log: 40,525 beads, 16.50003 nm box, rlist 1.441 nm,
#     reaction field, and ONLY the short-ranged nonbonded task on the GPU.
cg_n, cg_box, cg_rlist, cg_measured = 40525, 16.50003, 1.441, 168.0
cg_rho = cg_n / cg_box**3
cg_pairs, cg_list = pairlist_MB(cg_n, cg_rho, cg_rlist)
cg_atomdata = cg_n * nb_per_atom_bytes() / MB
cg_modelled = (cg_atomdata + cg_list[0], cg_atomdata + cg_list[1])
const = (cg_measured - cg_modelled[1], cg_measured - cg_modelled[0])

print("CALIBRATION on the measured coarse-grained run")
print(f"  particles                 {cg_n:,}   density {cg_rho:.2f} /nm^3")
print(f"  rlist (G, md.log)         {cg_rlist} nm")
print(f"  stored cluster pairs      {cg_pairs/1e6:.2f} M")
print(f"  pair list                 {cg_list[0]:.1f} - {cg_list[1]:.1f} MB")
print(f"  per-atom nonbonded data   {cg_atomdata:.1f} MB")
print(f"  modelled data total       {cg_modelled[0]:.1f} - {cg_modelled[1]:.1f} MB")
print(f"  MEASURED total            {cg_measured:.1f} MiB")
print(f"  => constant overhead      {const[0]:.0f} - {const[1]:.0f} MB "
      f"(CUDA context + fixed allocations)")

# ------------------------------------------------------------------- all-atom
aa_n, aa_box = 475034, 16.9874
aa_rho = aa_n / aa_box**3
GRID = (144, 144, 144)

cases = [
    # label,            rlist (G, from grompp at nstlist=40),  PME?
    ("PME,  nstlist 40",  1.315, True),
    ("PME,  nstlist 100", 1.617, True),
    ("RF,   nstlist 40",  1.611, False),
]

print(f"\nALL-ATOM SYSTEM  {aa_n:,} atoms, {aa_box} nm box, "
      f"density {aa_rho:.1f} atoms/nm^3")
print(f"  PME grid {GRID[0]}x{GRID[1]}x{GRID[2]}  ->  mesh {pme_grid_MB(*GRID):.1f} MB\n")

hdr = f"{'case':<18}{'pairs':>9}{'list MB':>15}{'atom MB':>10}{'PME MB':>9}{'TOTAL MB':>16}"
print(hdr); print("-" * len(hdr))
for label, rlist, pme in cases:
    pairs, lst = pairlist_MB(aa_n, aa_rho, rlist)
    atom = aa_n * (nb_per_atom_bytes() + resident_per_atom_bytes()) / MB
    pmem = (aa_n * pme_per_atom_bytes() / MB + pme_grid_MB(*GRID)) if pme else 0.0
    lo = const[0] + atom + pmem + lst[0]
    hi = const[1] + atom + pmem + lst[1]
    print(f"{label:<18}{pairs/1e6:>8.2f}M{lst[0]:>7.0f}-{lst[1]:<7.0f}"
          f"{atom:>10.0f}{pmem:>9.0f}{lo:>8.0f}-{hi:<7.0f}")

print(f"\nrlist ratio RF/PME at the same nstlist: {1.611/1.315:.3f}"
      f"  ->  pair count x{(1.611/1.315)**3:.2f}")
print(f"nstlist 40 -> 100 at dt 4 fs:          {1.617/1.315:.3f}"
      f"  ->  pair count x{(1.617/1.315)**3:.2f}")

# ------------------------------------------------------- check vs benchRIB/8GB
rib_n, rib_box, rib_rlist = 2136412, 31.23, 1.1
rib_rho = rib_n / rib_box**3
rib_grid = (240, 240, 240)   # 31.23 / 0.135 = 231 -> next good FFT size
pairs, lst = pairlist_MB(rib_n, rib_rho, rib_rlist)
atom = rib_n * nb_per_atom_bytes() / MB          # 2018-era: NB only on the GPU
pmem = rib_n * pme_per_atom_bytes() / MB + pme_grid_MB(*rib_grid)
print(f"\nCROSS-CHECK  benchRIB {rib_n:,} atoms, density {rib_rho:.1f}/nm^3, PME")
print(f"  predicted {const[0]+atom+pmem+lst[0]:.0f} - {const[1]+atom+pmem+lst[1]:.0f} MB")
print(f"  Kutzner et al. ran it on an RTX 2080, which has 8192 MB. Fits: "
      f"{'YES' if const[1]+atom+pmem+lst[1] < 8192 else 'NO'}")

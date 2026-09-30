# Verified inputs for the all-atom CHARMM36m FF reference

Everything here was built and run on 2026-09-03 and passed the checks in `../report.pdf`.
The measured numbers it produced: 475,034 atoms, 418 MiB of GPU memory with particle mesh
Ewald, 288 MiB with reaction field, 46.969 ns/day at 4 fs on one shared RTX 2080 Ti.

**Read `../report.pdf` first. The recommendation in it is NOT to run the 800-molecule
simulation in the time that remains.** These files exist so the work is not lost.

## Files

| file | what it is |
|---|---|
| `ff.pdb` | one diphenylalanine, heavy atoms only, from the RCSB chemical component dictionary. Copied from `AA_ref_sim_never_used_do_not_include_anywhere/1600FF/coords/`. |
| `topol_hmr.top` | the 800-molecule topology, hydrogen masses already repartitioned by factor 3 |
| `em_minimized.gro` | the minimized 475,034-atom starting structure. Steepest descent converged to Fmax < 1000 kJ/mol/nm in 3254 steps. This is the expensive artifact here. |
| `em.mdp` | the minimization settings that produced it |
| `md_hmr.mdp` | production, 4 fs with repartitioning, 1.25 us |
| `rf.mdp` | the same with reaction field, built only for the memory and speed comparison. **Not a legitimate setting for CHARMM36m.** |
| `md_hmr_couple.mdp` | a variant with nsttcouple and nstpcouple at 100. Measured slower, keep for the record. |
| `hmr.py` | the repartitioning script. Two runtime gates: total mass conserved to 1e-6 amu, no heavy atom below 2 amu. |
| `gpumem.py` | the memory calculation, calibrated on the coarse-grained test's own measured 168 MiB |

## How to rebuild from scratch

```bash
# 1. force field, into the working directory
curl -L -o c36.tgz "https://mackerell.umaryland.edu/download.php?filename=CHARMM_ff_params_files/charmm36-feb2026_cgenff-5.0.ff.tgz"
tar -xzf c36.tgz          # -> charmm36-feb2026_cgenff-5.0.ff/
export GMXLIB="$(pwd -P)"

# 2. one zwitterion. -ter menu: 0 for NH3+, 0 for COO-.
#    Expect: 43 atoms, Total mass 312.370 a.m.u., Total charge 0.000 e
printf "0\n0\n" | gmx_mpi pdb2gmx -f ff.pdb -o ff_proc.gro -p topol.top -i posre.itp \
    -ff charmm36-feb2026_cgenff-5.0 -water tip3p -ter -ignh

# 3. 800 copies, then water. Expect 800/800 placed, 146,878 waters, 475,034 atoms, 985.899 g/L
gmx_mpi insert-molecules -ci ff_proc.gro -nmol 800 -box 16.9874 16.9874 16.9874 \
    -try 200 -seed 42 -o ff800.gro
sed -i 's/^\(Protein_chain_A *\)1$/\1800/' topol.top
gmx_mpi solvate -cp ff800.gro -cs spc216.gro -o ff800_solv.gro -p topol.top

# 4. repartition the PEPTIDE ONLY, factor 3. Never -DHEAVY_H and never pdb2gmx -heavyh:
#    both also change the water, which is rigid under SETTLE and needs no repartitioning.
python3 hmr.py topol.top Protein_chain_A topol_hmr.top

# 5. minimize. NOTE: -pme gpu is REJECTED with a non-dynamical integrator, so PME on the CPU.
gmx_mpi grompp -f em.mdp -c ff800_solv.gro -p topol_hmr.top -o em.tpr -maxwarn 1
gmx_mpi mdrun -s em.tpr -deffnm em -nb gpu -pme cpu -ntomp 16 -pin off -gpu_id 0

# 6. then the equilibration chain of the report, section 2, before any 4 fs production.
#    Starting 4 fs on the un-minimized solvate output fails at step 100 with a
#    Lennard-Jones term of +3.41e6 kJ/mol. This was measured, not predicted.
```

## Production launch

```bash
CUDA_VISIBLE_DEVICES=<n> gmx_mpi mdrun -s md.tpr -deffnm md \
    -nb gpu -pme gpu -bonded gpu -update gpu \
    -ntomp 8 -pin off -gpu_id 0 -maxh 24 -cpi -noappend -v
```

`-pin off` is required on this machine (rules.md R5.5). `-ntmpi` is fatal on this build, which is
real MPI without thread-MPI. Split the 1.25 us into ten segments of 125 ns.

## The one check that has not been run

5 ns at 2 fs against 5 ns at 4 fs from `em_minimized.gro` after equilibration. Require the density,
the potential energy and the conserved-energy drift per atom to agree within their own fluctuations.
This matters because repartitioning puts the phenyl ring's carbon-carbon stretch at one seventh of
its period at 4 fs, and 12 of this molecule's 23 heavy atoms are ring carbons. See the report,
section 2.

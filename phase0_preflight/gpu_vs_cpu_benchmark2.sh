#!/bin/bash
# Round 2, on the free cards (GPU 2 and 3), and for BOTH system sizes:
#   (a) one dimer window   ~1000 beads   -- what the new fork runs, 31 at a time
#   (b) the 400-FF box    ~39900 beads   -- one big simulation, the AP_TFI-style campaign
set -u
REPO=/ds/students/go34rit_ege_baris_acar/Thesis/jax-martini
GMX=/home/go34rit/programs/gromacs-2025.3/bin/gmx_mpi
B=$REPO/phase0_preflight/gpu_bench2
rm -rf $B; mkdir -p $B

DIM=$REPO/phase0_preflight/pstar/stock/windows/w0p55/umb.tpr
run () { d=$1; tpr=$2; ns=$3; shift 3
  mkdir -p $B/$d; cp $tpr $B/$d/in.tpr
  ( cd $B/$d && $GMX mdrun -s in.tpr -deffnm b -nsteps $ns -pin off "$@" > m.log 2>&1 )
  p=$(grep -A1 "^Performance:" $B/$d/b.log 2>/dev/null | head -1 | awk '{print $2}')
  printf "  %-30s %10s ns/day\n" "$d" "${p:-FAILED}"; }

echo "(a) ONE DIMER WINDOW  (~1000 beads) -- the new fork's unit of work"
run dimer_cpu2   $DIM 200000 -ntomp 2 -nb cpu
run dimer_gpu2   $DIM 200000 -ntomp 2 -nb gpu -gpu_id 2
run dimer_gpu3   $DIM 200000 -ntomp 2 -nb gpu -gpu_id 3

echo
echo "(b) TWO DIMER WINDOWS SHARING ONE CARD (measures the estimate in the report)"
mkdir -p $B/share_a $B/share_b; cp $DIM $B/share_a/in.tpr; cp $DIM $B/share_b/in.tpr
( cd $B/share_a && $GMX mdrun -s in.tpr -deffnm b -nsteps 200000 -ntomp 2 -nb gpu -gpu_id 2 -pin off > m.log 2>&1 ) &
( cd $B/share_b && $GMX mdrun -s in.tpr -deffnm b -nsteps 200000 -ntomp 2 -nb gpu -gpu_id 2 -pin off > m.log 2>&1 ) &
wait
for d in share_a share_b; do
  p=$(grep -A1 "^Performance:" $B/$d/b.log 2>/dev/null | head -1 | awk '{print $2}')
  printf "  %-30s %10s ns/day\n" "$d (2 sharing GPU 2)" "${p:-FAILED}"; done

echo
echo "(c) THE 400-FF BOX (~39900 beads) -- one big simulation"
T=$REPO/FF_self_assembly_AP_TFI/targets/ff_step0_400
mkdir -p $B/ff400; cd $B/ff400
cp $T/ff400_em.gro $T/ff400.ndx $T/*.itp $T/*.top . 2>/dev/null
sed -e 's/N_PROD_STEPS/20000/' -e 's/SAMPLE_EVERY/20000/' -e 's/TEMPERATURE/303/g' \
    $REPO/FF_self_assembly_AP_TFI/templates/ff_md.mdp > md.mdp
sed -i 's/^gen_vel .*/gen_vel                  = yes/; s/^continuation .*/continuation             = no/' md.mdp
$GMX grompp -f md.mdp -c ff400_em.gro -p $(ls *.top | head -1) -n ff400.ndx -o ff400.tpr -maxwarn 5 > g.log 2>&1 \
  || { echo "  grompp failed, see $B/ff400/g.log"; tail -5 g.log; exit 0; }
cd $B
run ff400_cpu2   $B/ff400/ff400.tpr 20000 -ntomp 2  -nb cpu
run ff400_cpu16  $B/ff400/ff400.tpr 20000 -ntomp 16 -nb cpu
run ff400_gpu2   $B/ff400/ff400.tpr 20000 -ntomp 8  -nb gpu -gpu_id 2
run ff400_gpu3   $B/ff400/ff400.tpr 20000 -ntomp 16 -nb gpu -gpu_id 3

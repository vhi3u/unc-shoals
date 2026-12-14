#!/bin/bash
# submit_paper_sweep2.sh -- the redone paper sweep, all 28 runs (params_paper_sweep2.toml).
#
#   bash src/sweep/submit_paper_sweep2.sh
#
# Runs on develop (submit_paper_sweep2_derecho.pbs.template) as arrays of at
# most 4 (develop's cap; PBS also refuses one-run arrays): 1-4 ... 17-20 and
# 21-22 at the template's 3 h, then 23-26 and 27-28 (z0 = 0.025, tau = +-0.05:
# shorter time steps) at 6 h. -J and -l walltime on the command line override
# the template's; nothing is passed with -v. Then the animations of the whole
# sweep (vis_paper_sweep2.pbs.template, afterany on every array).
# Run from the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
tmpl="$d/submit_paper_sweep2_derecho.pbs.template"
mkdir -p out/sweep/paper_sweep2
ids=()
for r in 1-4 5-8 9-12 13-16 17-20 21-22; do
    rid=$(qsub -J "$r" "$tmpl"); ids+=("$rid"); echo "queued ${rid}  runs $r (3 h)"
done
for r in 23-26 27-28; do
    rid=$(qsub -J "$r" -l walltime=06:00:00 "$tmpl"); ids+=("$rid"); echo "queued ${rid}  runs $r (6 h)"
done
dep=$(IFS=:; echo "${ids[*]}")
vid=$(qsub -W depend=afterany:${dep} "$d/vis_paper_sweep2.pbs.template")
echo "queued ${vid}  (vis_paper_sweep2.pbs.template), held until all runs finish"
echo "Check: qstat -u \$USER. Logs: out/sweep/paper_sweep2/ps2_<N>.log; output sweep_output/paper_sweep2/"

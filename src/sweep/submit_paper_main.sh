#!/bin/bash
# submit_paper_main.sh -- the paper_main sweep, all 7 runs (params_paper_main.toml).
#
#   bash src/sweep/submit_paper_main.sh
#
# Runs on develop (submit_paper_main_derecho.pbs.template) as arrays 1-4 and
# 5-7 (develop's cap is 4; PBS refuses one-run arrays), 3 h each; nothing is
# passed with -v. Then the animations (vis_paper_main.pbs.template, afterany
# on both arrays). Run from the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_main
ids=()
for r in 1-4 5-7; do
    rid=$(qsub -J "$r" "$d/submit_paper_main_derecho.pbs.template"); ids+=("$rid"); echo "queued ${rid}  runs $r"
done
dep=$(IFS=:; echo "${ids[*]}")
vid=$(qsub -W depend=afterany:${dep} "$d/vis_paper_main.pbs.template")
echo "queued ${vid}  (vis_paper_main.pbs.template), held until all runs finish"
echo "Check: qstat -u \$USER. Logs: out/sweep/paper_main/pm_<N>.log; output sweep_output/paper_main/"

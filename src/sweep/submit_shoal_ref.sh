#!/bin/bash
# submit_shoal_ref.sh -- the old reference shoal under the paper sweep's rules
# (params_shoal_ref.toml, one run), then its animation on a CPU node.
#
#   bash src/sweep/submit_shoal_ref.sh
#
# Run from the repo root on a Derecho login node.
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/shoal_ref
rid=$(qsub "$d/submit_shoal_ref_derecho.pbs.template"); echo "queued ${rid}  SR_Zs5_Ls40k_v010 (5 h)"
vid=$(qsub -W depend=afterany:${rid} "$d/vis_shoal_ref.pbs.template")
echo "queued ${vid}  (vis_shoal_ref.pbs.template), held until the run finishes"
echo "Check: qstat -u \$USER. Log: out/sweep/shoal_ref/shoal_ref_1.log; output sweep_output/shoal_ref/"

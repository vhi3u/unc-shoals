#!/bin/bash
# submit_paper_sweep_main_noshoal.sh -- paper_sweep_main run 16 (params_paper_sweep_main.toml),
# the reference without its shoal (Zs = h_deep), 250 m, 80 d. One run: no animation job.
#
#   bash src/sweep/submit_paper_sweep_main_noshoal.sh          (Derecho, PBS)
#   bash src/sweep/slurm/submit_paper_sweep_main_noshoal.sh    (the SLURM cluster, after tools/make_slurm.sh)
set -eu
cd "$(dirname "$0")/../.."
d=src/sweep
mkdir -p out/sweep/paper_sweep_main
rid=$(qsub "$d/paper_sweep_main_noshoal.pbs.template"); echo "queued ${rid}  run 16 (paper_sweep_main_noshoal)"
echo "Log: out/sweep/paper_sweep_main/paper_sweep_main_16.log"
echo "Animation, once the run is on Derecho (sweep_output/paper_sweep_main/sweep_016_SH_ramp10_noshoal_dx250):"
echo "  LAST_DAYS=30 ./tools/run_vishoals.sh sweep_SH_ramp10_noshoal_dx250 paper_sweep_main"

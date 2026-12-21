#!/bin/bash
# submit_shelf_ref.sh -- the shelf_ref reference run alone (run 1 of
# params_shelf_ref.toml, shelf_ref.pbs.template on develop). No plotting job:
# this prints the commands, and so does the end of the run's log.
#
#   bash src/sweep/submit_shelf_ref.sh      (repo root, Derecho login node)
set -eu
cd "$(dirname "$0")/../.."
mkdir -p out/sweep/shelf_ref
label=$(awk -F'"' '/^run_label/ { print $2; exit }' src/sweep/params_shelf_ref.toml)
rid=$(qsub src/sweep/shelf_ref.pbs.template)
cat <<EOF
queued ${rid}  ${label}
log: out/sweep/shelf_ref/shelf_ref_1.log

When it has finished, plot it with
  ./tools/run_vishoals.sh sweep_${label} shelf_ref
  PF_PDF=0 PF_RUNS="${label}" bash tools/paper/run_pf_energy_maps.sh shelf_ref
EOF

#!/bin/bash
# after_sweep_run.sh -- what happens when a sweep run finishes: queue its animation.
#
# Called at the end of the sweep PBS templates (src/sweep/submit_*_derecho.pbs.template),
# only when the run succeeded (the templates run under set -eo pipefail):
#   bash tools/after_sweep_run.sh "$PBS_ARRAY_INDEX" "$SWEEP_PARAMS" >> "$log" 2>&1 || true
#
# It submits a separate small CPU job (tools/vis_job.pbs.template) that runs
#   tools/run_vishoals.sh sweep_<label>
# so the GPU is released at once and MATLAB runs on a CPU core. The movie
# lands in animations/ as usual; its log in out/sweep/vis_<label>.log.
#
# Switches (environment, set in the template or with qsub -v):
#   AUTO_VIS=0      do nothing
#   VIS_QUEUE       queue for the animation job (default develop: routed to
#                   cpudev for a CPU-only job)
#   VIS_ACCOUNT     project to charge (default UOSC0040)
#   VIS_WALLTIME    default 02:00:00
#
# If qsub is unavailable on the compute node, it prints the command to run by
# hand instead; the sweep job itself never fails because of this hook.

set -u
idx="${1:?usage: after_sweep_run.sh <array index> <params toml>}"
params="${2:?usage: after_sweep_run.sh <array index> <params toml>}"
[ "${AUTO_VIS:-1}" = "0" ] && { echo "after_sweep_run: AUTO_VIS=0, no animation queued."; exit 0; }

ROOT="${PROJECT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
toml="${ROOT}/src/sweep/${params}"
[ -f "$toml" ] || { echo "after_sweep_run: no ${toml}"; exit 0; }

# run_label of the idx-th [[runs]] block
label=$(awk -v n="$idx" '
    /^\[\[runs\]\]/ { k++ }
    k == n && /^[[:space:]]*run_label[[:space:]]*=/ {
        sub(/^[^=]*=[[:space:]]*"/, ""); sub(/".*$/, ""); print; exit
    }' "$toml")
[ -n "$label" ] || { echo "after_sweep_run: no run_label for run ${idx} in ${params}"; exit 0; }
tag="sweep_${label}"

scratch="${SWEEP_OUTPUT:-/glade/derecho/scratch/nguyen/unc-shoals/sweep_output}"
dir="${scratch}/sweep_$(printf '%03d' "$idx")_${label}"
if [ ! -f "${dir}/top_${tag}.nc" ] || [ ! -f "${dir}/midy_${tag}.nc" ]; then
    echo "after_sweep_run: ${dir} lacks top_/midy_${tag}.nc; no animation queued."
    exit 0
fi

mkdir -p "${ROOT}/out/sweep"
vlog="${ROOT}/out/sweep/vis_${label}.log"
cmd=(qsub -A "${VIS_ACCOUNT:-UOSC0040}" -q "${VIS_QUEUE:-develop}"
     -N "vis_${label:0:11}" -l "walltime=${VIS_WALLTIME:-02:00:00}" -l select=1:ncpus=4:mem=40gb
     -j oe -o "$vlog" -v "RUN_TAG=${tag},PROJECT_DIR=${ROOT}" "${ROOT}/tools/vis_job.pbs.template")
if command -v qsub >/dev/null 2>&1 && jid=$("${cmd[@]}" 2>&1); then
    echo "after_sweep_run: queued the animation of ${tag} as ${jid} (log ${vlog})"
else
    echo "after_sweep_run: could not queue the animation (${jid:-no qsub}). Run by hand:"
    echo "    cd ${ROOT} && ./tools/run_vishoals.sh ${tag}"
fi
exit 0

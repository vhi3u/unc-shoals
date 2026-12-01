#!/bin/bash
# after_sweep_run.sh -- what happens when a sweep run finishes: draw its animation.
#
# Called at the end of the sweep PBS templates (src/sweep/submit_*_derecho.pbs.template),
# only when the run succeeded (the templates run under set -eo pipefail):
#   bash tools/after_sweep_run.sh "$PBS_ARRAY_INDEX" "$SWEEP_PARAMS" >> "$log" 2>&1 || true
#
# By default it draws the animation right there, on the GPU node, in the same
# job: tools/run_vishoals.sh sweep_<label> (MATLAB on the node's CPU cores; the
# GPU sits idle meanwhile). This is how tomchor/CoarseGrainedKHAPE does it:
# the simulation job draws its own animation and figures after the run, and a
# failed plot is reported, not fatal. The movie lands in animations/ as usual.
#
# Switches (environment, set in the template or with qsub -v):
#   AUTO_VIS=0       do nothing
#   VIS_MODE=job     instead submit a separate CPU job (tools/vis_job.pbs.template),
#                    releasing the GPU at once; its log in out/sweep/vis_<label>.log.
#                    Then VIS_QUEUE (default develop -> cpudev), VIS_ACCOUNT
#                    (UOSC0040), VIS_WALLTIME (02:00:00) apply.
#
# The sweep job never fails because of this hook. Leave walltime for the
# animation (minutes) beyond the run itself: if PBS kills the job mid-movie, the
# run is complete and the movie is drawn by hand with run_vishoals.sh.

set -u
idx="${1:?usage: after_sweep_run.sh <array index> <params toml>}"
params="${2:?usage: after_sweep_run.sh <array index> <params toml>}"
[ "${AUTO_VIS:-1}" = "0" ] && { echo "after_sweep_run: AUTO_VIS=0, no animation drawn."; exit 0; }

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
# the driver's layout: sweep_output/<cluster>/sweep_NNN_<label>, the cluster
# SWEEP_CLUSTER or the params name without params_ and .toml
stem="${params#params_}"; stem="${stem%.toml}"
cluster="${SWEEP_CLUSTER-$stem}"
dir="${scratch}${cluster:+/${cluster}}/sweep_$(printf '%03d' "$idx")_${label}"
# a run from before the cluster layout (submitted with an older template)
if [ ! -d "$dir" ] && [ -d "${scratch}/sweep_$(printf '%03d' "$idx")_${label}" ]; then
    cluster=""
    dir="${scratch}/sweep_$(printf '%03d' "$idx")_${label}"
fi
if [ ! -f "${dir}/top_${tag}.nc" ] || [ ! -f "${dir}/midy_${tag}.nc" ]; then
    echo "after_sweep_run: ${dir} lacks top_/midy_${tag}.nc; no animation drawn."
    exit 0
fi

if [ "${VIS_MODE:-node}" != "job" ]; then
    echo "after_sweep_run: drawing the animation of ${tag} on $(hostname) at $(date)"
    if (cd "${ROOT}" && ./tools/run_vishoals.sh "${tag}" ${cluster:+"${cluster}"}); then
        echo "after_sweep_run: animation done at $(date)"
    else
        echo "after_sweep_run: WARNING the animation failed (see above); the run itself completed. By hand:"
        echo "    cd ${ROOT} && ./tools/run_vishoals.sh ${tag} ${cluster}"
    fi
    exit 0
fi

mkdir -p "${ROOT}/out/sweep${cluster:+/${cluster}}"
vlog="${ROOT}/out/sweep${cluster:+/${cluster}}/vis_${label}.log"
cmd=(qsub -A "${VIS_ACCOUNT:-UOSC0040}" -q "${VIS_QUEUE:-develop}"
     -N "vis_${label:0:11}" -l "walltime=${VIS_WALLTIME:-02:00:00}" -l select=1:ncpus=4:mem=40gb
     -j oe -o "$vlog" -v "RUN_TAG=${tag},RUN_CLUSTER=${cluster},PROJECT_DIR=${ROOT}" "${ROOT}/tools/vis_job.pbs.template")
if command -v qsub >/dev/null 2>&1 && jid=$("${cmd[@]}" 2>&1); then
    echo "after_sweep_run: queued the animation of ${tag} as ${jid} (log ${vlog})"
else
    echo "after_sweep_run: could not queue the animation (${jid:-no qsub}). Run by hand:"
    echo "    cd ${ROOT} && ./tools/run_vishoals.sh ${tag} ${cluster}"
fi
exit 0

#!/bin/bash
# vis_sweep.sh -- draw the animation of every run in a sweep (tools/run_vishoals.sh).
#
#   tools/vis_sweep.sh <params.toml> [cluster]
#
# <params.toml> is the run table's name in src/sweep/ (params_preprod_test1_bathy.toml);
# cluster is the sweep_output/ folder (default: the name without params_ and
# .toml, as sweep_driver.jl does). Runs VIS_PARALLEL animations at a time
# (default 2), each logged to out/sweep/<cluster>/vis_<label>.log, and prints a
# summary. A run with no output yet (failed, or not run) is reported and
# skipped; the script exits nonzero if any animation failed.
#
# Meant for a CPU job queued behind the sweep's run jobs
# (src/sweep/vis_<sweep>.pbs.template, submitted by src/sweep/submit_<sweep>.sh),
# so the GPU jobs end with the model (AUTO_VIS=0 in their templates).
set -u
params="${1:?usage: vis_sweep.sh <params.toml> [cluster]}"
ROOT="${PROJECT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
toml="${ROOT}/src/sweep/${params}"
[ -f "$toml" ] || { echo "vis_sweep: no ${toml}"; exit 1; }
stem="${params#params_}"; stem="${stem%.toml}"
cluster="${2:-$stem}"
logdir="${ROOT}/out/sweep/${cluster}"
mkdir -p "$logdir"

labels=$(awk '/^[[:space:]]*run_label[[:space:]]*=/ { sub(/^[^=]*=[[:space:]]*"/, ""); sub(/".*$/, ""); print }' "$toml")
n=$(printf '%s\n' "$labels" | grep -c .)
echo "vis_sweep: ${n} runs of ${params} (cluster ${cluster}), ${VIS_PARALLEL:-2} at a time, on $(hostname) at $(date)"

one() {
    label="$1"
    log="${logdir}/vis_${label}.log"
    if (cd "${ROOT}" && ./tools/run_vishoals.sh "sweep_${label}" "${cluster}") > "$log" 2>&1; then
        echo "ok      ${label}"
    else
        echo "FAILED  ${label}  (see ${log})"
    fi
}
export -f one
export ROOT cluster logdir

result=$(printf '%s\n' "$labels" | xargs -P "${VIS_PARALLEL:-2}" -I{} bash -c 'one "$@"' _ {})
echo "$result" | sort
echo "vis_sweep: done at $(date); animations in ${ROOT}/animations/"
if echo "$result" | grep -q '^FAILED'; then exit 1; fi
exit 0

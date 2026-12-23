#!/bin/bash
# make_slurm.sh -- SLURM versions of the sweep's PBS job scripts, from slurm_settings.
#
#   bash tools/make_slurm.sh [settings file]        (default: slurm_settings in the repo root)
#
# Reads every src/sweep/*.pbs.template and src/sweep/submit_*.sh and writes
#   src/sweep/slurm/<name>.slurm        the job script
#   src/sweep/slurm/submit_<name>.sh    the submit script (sbatch, --dependency=afterany)
# Both are generated: change the PBS templates or slurm_settings and rerun this
# (src/sweep/slurm/ is gitignored, as slurm_settings is).
#
# What changes from PBS:
#   #PBS -A, -q             --account, --partition (and --qos) from slurm_settings
#   -l walltime, select     --time, --cpus-per-task, --mem, --gres=gpu[:type]:N
#                           (the PBS values unless slurm_settings overrides them)
#   -J a-b                  --array=a-b;  $PBS_ARRAY_INDEX -> $SLURM_ARRAY_TASK_ID
#   -M, -m abe              --mail-user, --mail-type
#   -o dir, -j oe           --output=dir/%x_%a.out (arrays) or %x.out: no job id, so a rerun
#                           overwrites its own log (--open-mode=truncate), as on PBS
#   extra options           SLURM_GPU_EXTRA (GPU jobs) / SLURM_CPU_EXTRA (CPU jobs)
#   Derecho's modules       SLURM_GPU_SETUP (GPU jobs) / SLURM_CPU_SETUP (CPU jobs);
#                           peak_memusage dropped (NCAR only)
#   output                  SWEEP_OUTPUT_ROOT exported, when set (sweep_driver.jl and
#                           tools/run_vishoals.sh write and read there)
#   qsub                    sbatch --parsable; -W depend=afterany:a:b -> --dependency=afterany:a:b
#   animations              left out unless SLURM_VIS=1: by default the output is copied back
#                           to Derecho and animated there with the PBS vis templates
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
S="${1:-slurm_settings}"
[ -f "$S" ] || { echo "make_slurm: no settings file $S (fill in slurm_settings in the repo root)" >&2; exit 1; }
# shellcheck disable=SC1090
source "$S"

miss=()
[ -n "${SLURM_ACCOUNT:-}" ] || miss+=(SLURM_ACCOUNT)
[ -n "${PROJECT_DIR:-}" ] || miss+=(PROJECT_DIR)
if [ ${#miss[@]} -gt 0 ]; then echo "make_slurm: set ${miss[*]} in $S" >&2; exit 1; fi
VIS="${SLURM_VIS:-0}"
if [ "$VIS" = 1 ]; then
    [ -n "${SLURM_CPU_PARTITION:-}" ] || echo "make_slurm: SLURM_CPU_PARTITION is empty: the animation jobs will not be usable" >&2
    [ -n "${SLURM_CPU_SETUP:-}" ] || echo "make_slurm: SLURM_CPU_SETUP is empty: the animation jobs need matlab on PATH" >&2
fi

OUT=src/sweep/slurm
mkdir -p "$OUT"
stamp="$(date '+%Y-%m-%d %H:%M')"

hdr() { sed -n "s/^#PBS $1 //p" "$2" | head -1; }

for t in src/sweep/*.pbs.template; do
    [ -e "$t" ] || continue
    name=$(basename "$t" .pbs.template)
    # the animation jobs (CPU, no GPU) only with SLURM_VIS=1: by default they run on Derecho
    if [ "$VIS" != 1 ] && ! grep -q '^#PBS -l select=.*ngpus=[1-9]' "$t"; then continue; fi
    jn=$(hdr -N "$t"); odir=$(hdr -o "$t")
    wall=$(sed -n 's/^#PBS -l walltime=//p' "$t" | head -1)
    sel=$(sed -n 's/^#PBS -l select=//p' "$t" | head -1)
    arr=$(hdr -J "$t")
    ncpus=$(echo "$sel" | sed -n 's/.*ncpus=\([0-9]*\).*/\1/p'); ncpus=${ncpus:-1}
    ngpus=$(echo "$sel" | sed -n 's/.*ngpus=\([0-9]*\).*/\1/p'); ngpus=${ngpus:-0}
    mem=$(echo "$sel" | sed -n 's/.*mem=\([0-9]*\)gb.*/\1/p')
    odir=${odir:-out/sweep/}; odir=${odir%/}
    if [ "$ngpus" -gt 0 ]; then
        part=${SLURM_GPU_PARTITION:-}; qos=${SLURM_GPU_QOS:-}; time=${SLURM_GPU_TIME:-$wall}; extra=${SLURM_GPU_EXTRA:-}
        mm=${SLURM_GPU_MEM:-${mem:+${mem}G}}; cpus=${SLURM_GPU_CPUS:-$ncpus}; setup=${SLURM_GPU_SETUP:-}
        gres="gpu:${SLURM_GPU_TYPE:+${SLURM_GPU_TYPE}:}${ngpus}"
    else
        part=${SLURM_CPU_PARTITION:-}; qos=${SLURM_CPU_QOS:-}; time=${SLURM_CPU_TIME:-$wall}; extra=${SLURM_CPU_EXTRA:-}
        mm=${SLURM_CPU_MEM:-${mem:+${mem}G}}; cpus=$ncpus; setup=${SLURM_CPU_SETUP:-}; gres=""
    fi
    f="$OUT/$name.slurm"
    {
        echo '#!/bin/bash -l'
        echo "#SBATCH --job-name=${jn:-$name}"
        echo "#SBATCH --account=$SLURM_ACCOUNT"
        [ -n "$part" ] && echo "#SBATCH --partition=$part"
        [ -n "$qos" ] && echo "#SBATCH --qos=$qos"
        [ -n "$time" ] && echo "#SBATCH --time=$time"
        echo "#SBATCH --nodes=1"
        echo "#SBATCH --ntasks=1"
        echo "#SBATCH --cpus-per-task=$cpus"
        [ -n "$mm" ] && echo "#SBATCH --mem=$mm"
        [ -n "$gres" ] && echo "#SBATCH --gres=$gres"
        if [ -n "$arr" ]; then
            echo "#SBATCH --array=$arr"
            echo "#SBATCH --output=$odir/%x_%a.out"
        else
            echo "#SBATCH --output=$odir/%x.out"
        fi
        echo "#SBATCH --open-mode=truncate"
        [ -n "${SLURM_MAIL_USER:-}" ] && echo "#SBATCH --mail-user=$SLURM_MAIL_USER"
        [ -n "${SLURM_MAIL_TYPE:-}" ] && echo "#SBATCH --mail-type=$SLURM_MAIL_TYPE"
        if [ -n "$extra" ]; then
            IFS=';' read -r -a ex <<< "$extra"
            for e in "${ex[@]}"; do e="${e#"${e%%[![:space:]]*}"}"; [ -n "$e" ] && echo "#SBATCH $e"; done
        fi
        echo
        echo "# Generated from $t by tools/make_slurm.sh ($stamp), with $S."
        echo "# Do not edit: change the PBS template or $S and rerun tools/make_slurm.sh."
        # the body: everything after the #PBS header, Derecho specifics swapped
        awk 'NR == 1 { next } /^#PBS / { next } { print }' "$t" |
        sed -e 's/\$PBS_ARRAY_INDEX/$SLURM_ARRAY_TASK_ID/g' \
            -e 's/\$PBS_JOBID/$SLURM_JOB_ID/g' \
            -e 's/PBS job %s started/SLURM job %s started/' \
            -e "s|\${PROJECT_DIR:-/glade/work/nguyen/unc-shoals}|\${PROJECT_DIR:-$PROJECT_DIR}|g" \
            -e '/^[[:space:]]*module --force purge[[:space:]]*$/d' \
            -e '/^[[:space:]]*module load ncarenv\/[^[:space:]]*[[:space:]]*$/d' \
            -e '/^[[:space:]]*module load peak-memusage[[:space:]]*$/d' \
            -e 's/peak_memusage //' \
            -e 's|src/sweep/\([A-Za-z0-9_]*\)\.pbs\.template|src/sweep/slurm/\1.slurm|g' \
            -e 's/\.pbs\.template/.slurm/g' \
            -e 's|src/sweep/submit_|src/sweep/slurm/submit_|g' \
            -e 's/qsub /sbatch /g' |
        awk -v setup="$setup" -v gpu="$ngpus" -v outroot="${SWEEP_OUTPUT_ROOT:-}" '
            # GPU jobs: the Julia loader line becomes SLURM_GPU_SETUP
            gpu > 0 && /source .*tools\/load_julia\.sh/ && setup != "" {
                match($0, /^[[:space:]]*/); ind = substr($0, 1, RLENGTH)
                print ind "{ " setup " ; } || exit 1"; next }
            { print }
            # after the first cd into the repo: the output root, and the CPU jobs setup
            !done && /^[[:space:]]*cd "\$\{PROJECT_DIR/ {
                done = 1
                if (outroot != "") print "export SWEEP_OUTPUT_ROOT=\"" outroot "\""
                if (gpu == 0 && setup != "") print setup
            }'
    } > "$f"
    chmod +x "$f"
    echo "wrote $f  (${ngpus} GPU, ${cpus} CPU, ${time:-default time}${arr:+, array $arr})"
done

# without SLURM_VIS=1: drop the submit lines of the animation jobs (the comments stay)
visdel='/^[^#]*vis_[A-Za-z0-9_]*\.slurm/d'; [ "$VIS" = 1 ] && visdel='/^$a^/d'
for s in src/sweep/submit_*.sh; do
    [ -e "$s" ] || continue
    f="$OUT/$(basename "$s")"
    {
        awk 'NR == 1 { print; next }
             NR == 2 { print "# Generated from '"$s"' by tools/make_slurm.sh ('"$stamp"'): the SLURM version." }
             { print }' "$s" |
        sed -e 's|cd "$(dirname "$0")/../.."|cd "$(dirname "$0")/../../.."|' \
            -e 's|^d=src/sweep$|d=src/sweep/slurm|' \
            -e 's/\.pbs\.template/.slurm/g' \
            -e 's|bash src/sweep/submit_|bash src/sweep/slurm/submit_|g' \
            -e 's/qsub -W depend=afterany:/sb --dependency=afterany:/g' \
            -e 's/qsub "/sb "/g' \
            -e 's/Derecho login node/login node of the SLURM cluster/g' \
            -e "$visdel" \
            -e 's/^set -eu$/set -eu\
# sbatch --parsable prints "id" or "id;cluster": keep the id (and fail when sbatch does)\
sb() { local o; o=$(sbatch --parsable "$@") || return 1; echo "${o%%;*}"; }/'
        if [ "$VIS" != 1 ]; then
            v=$(sed -n 's/.*"$d\/\(vis_[A-Za-z0-9_]*\)\.pbs\.template".*/\1/p' "$s" | head -1)
            echo 'echo "No animation job here (SLURM_VIS=0). When the runs are done, copy each sweep_NNN_<label>/ into'
            echo '      Derecho'"'"'s /glade/derecho/scratch/nguyen/unc-shoals/sweep_output/<cluster>/, then on Derecho:'
            [ -n "$v" ] && echo "      qsub src/sweep/$v.pbs.template\""
            [ -z "$v" ] && echo '"'
        fi
    } > "$f"
    chmod +x "$f"
    echo "wrote $f"
done
echo "make_slurm: done. Submit from the repo root, e.g.  bash $OUT/submit_paper_sweep_main_wind.sh"

#!/bin/bash
# convert_avi_to_mp4.sh
#
# Convert AVI animations (from the vishoals.m fallback) to MP4 — no MATLAB needed.
#
# Usage:
#   ./convert_avi_to_mp4.sh                       # convert every .avi in the animations folder
#   ./convert_avi_to_mp4.sh file.avi [file2.avi]  # convert specific file(s)
#
# Env options:
#   FPS=15       frame rate of the output (default 15)
#   KEEP_AVI=1   keep the .avi after a successful conversion (default: delete it)

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 1
ANIM_DIR="${ROOT}/animations"
FPS="${FPS:-15}"

# Files to convert: arguments, or all .avi in the animations folder
if [ "$#" -gt 0 ]; then
    files=("$@")
else
    shopt -s nullglob
    files=("${ANIM_DIR}"/*.avi)
fi

if [ "${#files[@]}" -eq 0 ]; then
    echo "No .avi files found in ${ANIM_DIR}"
    exit 0
fi

if ! command -v ffmpeg >/dev/null 2>&1 && type module >/dev/null 2>&1; then
    module load ffmpeg 2>/dev/null || true
fi
if command -v ffmpeg >/dev/null 2>&1; then
    encoder=(ffmpeg)
else
    if ! command -v julia >/dev/null 2>&1 && type module >/dev/null 2>&1; then
        source "$(dirname "${BASH_SOURCE[0]}")/load_julia.sh" || exit $?
    fi
    if ! command -v julia >/dev/null 2>&1; then
        echo "Error: neither FFmpeg nor Julia is available. See tools/README.md." >&2
        exit 1
    fi
    # Plots already brings FFMPEG_jll into both project manifests.
    encoder=(julia --startup-file=no --project="$ROOT" -e '
        package = Base.require(Base.PkgId(Base.UUID("b22a6f82-2f65-5046-a5b2-351ab43fb4e5"), "FFMPEG_jll"))
        Base.invokelatest() do
            ffmpeg = package.ffmpeg()
            run(`$ffmpeg $ARGS`)
        end
    ' --)
fi

status=0
for avi in "${files[@]}"; do
    if [ ! -f "$avi" ]; then
        echo "Skip (not found): $avi" >&2
        status=1
        continue
    fi
    mp4="${avi%.avi}.mp4"
    echo "Converting: $avi"
    # Only replace the MP4 after a successful encode. H.264 needs even
    # dimensions, and CRF 16 preserves fine lines and text in the figures.
    temp_mp4="$(mktemp "${mp4}.tmp.XXXXXX")" || exit 1
    if "${encoder[@]}" -y -loglevel error -i "$avi" -c:v libx264 -preset slow -crf 16 -pix_fmt yuv420p \
           -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" -r "$FPS" -f mp4 "$temp_mp4" &&
           mv -f -- "$temp_mp4" "$mp4"; then
        echo "  -> $mp4"
        [ "${KEEP_AVI:-0}" = "1" ] || rm -f -- "$avi" || status=1
    else
        rm -f -- "$temp_mp4"
        echo "  Conversion failed; kept $avi" >&2
        status=1
    fi
done
exit "$status"


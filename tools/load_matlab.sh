#!/bin/bash
# Source this to load MATLAB and, for video, optional MP4 encoding.
load_matlab_modules() {
    local cluster="${NCAR_HOST:-}"

    if [[ -z "$cluster" ]]; then
        case "$(hostname -s)" in
            derecho*|de[gc][0-9]*) cluster=derecho ;;
            casper*|crhtc*|crgpu*) cluster=casper ;;
        esac
    fi

    case "$cluster" in
        casper|derecho)
            if ! type module >/dev/null 2>&1; then
                printf 'ERROR: the module command is unavailable on %s.\n' "$cluster" >&2
                return 1
            fi
            # Both systems provide MATLAB R2024b in the 24.12 module stack.
            module --force purge || return
            module load ncarenv/24.12 || return
            module load matlab/R2024b || return
            printf 'Using MATLAB R2024b on %s.\n' "$cluster"
            ;;
    esac

    if ! command -v matlab >/dev/null 2>&1; then
        printf 'ERROR: MATLAB is unavailable on %s.\n' "${cluster:-$(hostname -s)}" >&2
        return 1
    fi

    if [[ "${1:-}" == video ]] && ! command -v ffmpeg >/dev/null 2>&1; then
        case "$cluster" in
            casper|derecho)
                module load ffmpeg 2>/dev/null || true
                if ! command -v ffmpeg >/dev/null 2>&1 && ! command -v julia >/dev/null 2>&1; then
                    source "$(dirname "${BASH_SOURCE[0]}")/load_julia.sh" || true
                fi
                ;;
        esac
    fi
}

load_matlab_modules "${1:-}"

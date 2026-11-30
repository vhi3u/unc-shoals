#!/bin/bash
# Source this to put Julia >= 1.12 from juliaup on PATH (Casper, Derecho,
# laptop alike):
#   source tools/load_julia.sh || exit $?
#
# The project needs Julia 1.12 (Project.toml compat): Oceanostics 0.21, the
# first release for Oceananigans 0.118, requires it, and NCAR's julia module
# is 1.11.2. juliaup lives in $HOME, which /glade shares between Casper and
# Derecho, so one install serves both. Install and pin it once, on a login
# node:
#   curl -fsSL https://install.julialang.org | sh
#   juliaup add 1.12 && juliaup default 1.12
# Override the location with JULIAUP_BIN if it is elsewhere.
load_julia() {
    local bin="${JULIAUP_BIN:-$HOME/.juliaup/bin}"
    if [ -d "$bin" ]; then
        # first on PATH, ahead of any module's julia
        export PATH="$bin:$PATH"
    fi
    if ! command -v julia >/dev/null 2>&1; then
        printf 'ERROR: julia not found. Install juliaup: curl -fsSL https://install.julialang.org | sh\n' >&2
        return 1
    fi
    local ok
    ok=$(julia --startup-file=no -e 'print(VERSION >= v"1.12")' 2>/dev/null)
    if [ "$ok" != "true" ]; then
        printf 'ERROR: %s (%s) is older than 1.12. Run: juliaup add 1.12 && juliaup default 1.12\n' \
            "$(julia --version 2>/dev/null)" "$(command -v julia)" >&2
        return 1
    fi
    printf 'Using %s (%s).\n' "$(julia --version)" "$(command -v julia)"
}

load_julia

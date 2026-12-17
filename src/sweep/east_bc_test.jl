# ═══════════════════════════════════════════════════════════════════════════
# east_bc_test.jl -- coarse CPU tests of the open east boundary (2026-12-17)
# ═══════════════════════════════════════════════════════════════════════════
#
#   julia -t 8 --project=. src/sweep/east_bc_test.jl N        # N = 1 .. 4
#
# sponge_test runs 12-16 (no east strip) grew eddies at x = Lx: a band of
# them under the downwelling wind (14, ST_Wm05_ek), the whole domain turbulent
# with exterior u = 0 (16), a few even with no wind (12). The old periodic-y
# runs, with the same radiation scheme on u, T, S at x = Lx, did not. Each
# case here changes one thing from case 1, at 1 km / 2 m on a laptop CPU
# (SWEEP_CPU_FULLGRID), 10 days, so the cause can be found before GPU time:
#   1 EB_Wm05      PM_R, no strip, tau -0.05, Ekman exterior u (run 14, coarse)
#   2 EB_Wm05_py   y PERIODIC: the wind-driven alongshore flow is not fought
#                  by the south and north boundaries' wind-free exterior state
#   3 EB_Wm05_vf   no radiation condition on v at x = Lx (free slip): the
#                  wind-driven v is not pulled to v-inf(Lx) = 0 there
#   4 EB_nowind    no wind (run 12, coarse)
# nu4 = dx^4 / 1 day at 1 km (1.2e7); everything else PM_R.
# Output sweep_output/east_bc_test/ (local); read with tools/east_bc_check.m.
# ═══════════════════════════════════════════════════════════════════════════
using TOML

here = @__DIR__
ref = first(r for r in TOML.parsefile(joinpath(here, "params_paper_main.toml"))["runs"] if r["run_label"] == "PM_R")
case = isempty(ARGS) ? 1 : parse(Int, ARGS[1])
base = Dict("sim_days" => parse(Float64, get(ENV, "EB_DAYS", "10")), "dx" => 1000.0, "dz" => 2.0, "nu4" => 1.2e7, "kappa4" => 0.0,
            "Lx" => 75000.0, "Ly" => 150000.0, "east_sponge_width" => 0.0)
wm05 = Dict("wind_stress" => -0.05, "east_ekman" => true, "east_u_inflow_days" => 1.0)
runs = [merge(ref, base, wm05, Dict("run_label" => "EB_Wm05")),
        merge(ref, base, wm05, Dict("run_label" => "EB_Wm05_py", "open_y" => false, "outflow_sponge" => false)),
        merge(ref, base, wm05, Dict("run_label" => "EB_Wm05_vf", "east_v_radiation" => false)),
        merge(ref, base, Dict("run_label" => "EB_nowind"))]
1 <= case <= length(runs) || error("east_bc_test: case 1 .. $(length(runs))")

table = joinpath(here, "params_east_bc_test.toml")
tmp = table * ".tmp$(getpid())"
open(tmp, "w") do io
    println(io, "# Written by src/sweep/east_bc_test.jl from params_paper_main.toml's PM_R: do not edit.\n")
    TOML.print(io, Dict("runs" => runs); sorted = true)
end
mv(tmp, table; force = true)
@info "east_bc_test: $(runs[case]["run_label"]), $(Threads.nthreads()) threads"

ENV["SWEEP_CPU_FULLGRID"] = "true"
ENV["SWEEP_PARAMS"] = "params_east_bc_test.toml"
ENV["SWEEP_CLUSTER"] = "east_bc_test"
empty!(ARGS); push!(ARGS, string(case))
include(joinpath(here, "sweep_driver.jl"))

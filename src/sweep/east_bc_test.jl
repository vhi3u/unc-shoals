# ═══════════════════════════════════════════════════════════════════════════
# east_bc_test.jl -- coarse CPU tests of the open east boundary (2026-12-17)
# ═══════════════════════════════════════════════════════════════════════════
#
#   julia -t 8 --project=. src/sweep/east_bc_test.jl N        # N = 1 .. 11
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
#   5 EB_Wm05_cl   u CLAMPED to the Ekman profile at x = Lx (no radiation on u)
#   6 EB_Wp05_cl   as 5, upwelling wind tau +0.05
#   7 EB_Wm05_slab as 5, the clamped Ekman profile a 10 m slab, not exp(z/10)
#   8 EB_Wm05_gr   u zero gradient at x = Lx, v free (no radiation)
#   9 EB_Wm05_grts as 8, T and S zero gradient too
#  10 EB_Wp05_grts as 9, upwelling wind
#  11 EB_nowind_grts as 9, no wind
# Results (day 10, rms Ro boundary band / interior): 1 0.68/0.18, 2 0.52/0.05,
# 3 0.93/0.13, 4 0.02/0.02: under wind the boundary makes a cold band, a
# southward jet and eddies whatever the y or v treatment; the radiation on u
# keeps only a 1-3 m inflow against the ~10 m Ekman layer.
# nu4 = dx^4 / 1 day at 1 km (1.2e7); everything else PM_R.
# Output sweep_output/east_bc_test/ (local); read with tools/east_bc_check.m.
# ═══════════════════════════════════════════════════════════════════════════
using TOML

here = @__DIR__
ref = first(r for r in TOML.parsefile(joinpath(here, "params_paper_main.toml"))["runs"] if r["run_label"] == "PM_R")
case = isempty(ARGS) ? 1 : parse(Int, ARGS[1])
# EB_DX (m, default 1000): the grid; nu4 = dx^4 / 1 day; labels get _dx<EB_DX> if not 1000.
dx = parse(Float64, get(ENV, "EB_DX", "1000"))
sfx = dx == 1000 ? "" : "_dx$(round(Int, dx))"
base = Dict("sim_days" => parse(Float64, get(ENV, "EB_DAYS", "10")), "dx" => dx, "dz" => 2.0, "nu4" => dx^4 / 86400, "kappa4" => 0.0,
            "Lx" => 75000.0, "Ly" => 150000.0, "east_sponge_width" => 0.0)
wm05 = Dict("wind_stress" => -0.05, "east_ekman" => true, "east_u_inflow_days" => 1.0)
runs = [merge(ref, base, wm05, Dict("run_label" => "EB_Wm05")),
        merge(ref, base, wm05, Dict("run_label" => "EB_Wm05_py", "open_y" => false, "outflow_sponge" => false, "cape_dye" => false)),
        merge(ref, base, wm05, Dict("run_label" => "EB_Wm05_vf", "east_v_radiation" => false)),
        merge(ref, base, Dict("run_label" => "EB_nowind")),
        merge(ref, base, wm05, Dict("run_label" => "EB_Wm05_cl", "east_u_clamp" => true)),
        merge(ref, base, wm05, Dict("run_label" => "EB_Wp05_cl", "wind_stress" => 0.05, "east_u_clamp" => true)),
        merge(ref, base, wm05, Dict("run_label" => "EB_Wm05_slab", "east_u_clamp" => true, "east_ekman_slab" => true)),
        merge(ref, base, wm05, Dict("run_label" => "EB_Wm05_gr", "east_u_gradient" => true, "east_v_radiation" => false)),
        merge(ref, base, wm05, Dict("run_label" => "EB_Wm05_grts", "east_u_gradient" => true, "east_ts_gradient" => true, "east_v_radiation" => false)),
        merge(ref, base, wm05, Dict("run_label" => "EB_Wp05_grts", "wind_stress" => 0.05, "east_u_gradient" => true, "east_ts_gradient" => true, "east_v_radiation" => false)),
        merge(ref, base, Dict("run_label" => "EB_nowind_grts", "east_u_gradient" => true, "east_ts_gradient" => true, "east_v_radiation" => false))]
for r in runs; r["run_label"] *= sfx; end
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

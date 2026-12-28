# ═══════════════════════════════════════════════════════════════════════════
# sweep_driver.jl -- run one entry of a sweep table with flow_over_shoals_sweep.jl
#
#   julia --project=. src/sweep/sweep_driver.jl <run index>
#
# SWEEP_PARAMS   the table in src/sweep/ (default params_paper_sweep_main.toml)
# SWEEP_CLUSTER  the output folder: sweep_output/<cluster>/sweep_NNN_<label>
#                (default: the table's name without params_ and .toml)
#
# DEFAULTS below is every setting a run can have. A key that is not in it is an
# error, so an old table cannot run half-ignored: tables from before 2026-12-20
# need the code at the git tag pre-cleanup-2026-12-20 (other bathymetries, east
# boundaries, periodic y, fronts, pulsed wind, ...).
# ═══════════════════════════════════════════════════════════════════════════

# Safe to run concurrently; precompile() is not (array jobs fight over
# pidfiles), so precompile once on a login node before submitting an array.
using Pkg
Pkg.instantiate()
using TOML

const DEFAULTS = (
    # bathymetry (src/bathymetry.jl), m. bathy and shelf_profile have one value
    # each: they tell the MATLAB tools which formula the table is for.
    bathy = "capeprofile",
    shelf_profile = "step",
    Zs = -5.0,                     # crest depth (= h_deep: no shoal)
    L_s = 40e3,                    # shoal length, ramp centre to end of taper
    Zsh = -24.75,                  # shelf depth, off the grid faces (see params_paper_sweep_main.toml)
    h_deep = -50.0,                # depth beyond the break
    shoreface_L = 10e3,            # width of the coastal ramp
    break_distance = 63.5e3,       # shelf break, from the coast or cape point
    rise_width = 5e3,              # half-width of the break
    taper_length = 10e3,           # cosine taper at the shoal's end
    shoulder_length = 1e3,
    sigma = 5e3,                   # Gaussian width of the shoal in y
    shoal_y0 = 50e3,
    cape_length = 0.0,             # land cape (0 = straight coast)
    cape_angle = 34.0,
    # domain and grid
    Lx = 100e3, Ly = 150e3, Lz = 50.0,
    dx = 500.0, dz = 1.0,
    partial_cells = true, min_frac = 0.5,
    sim_days = 80.0,
    # forcing
    v0 = 0.1,                      # inflow, m/s
    wind_stress = 0.0,             # N/m^2, steady, > 0 toward +y (upwelling)
    # water: scale the T, S departures from their surface values
    strat_scale_T = 8.59, strat_scale_S = 1.0,
    deep_strat_frac = 0.1,         # T, S slope below -30 m, of the slope above it
    bounded_tracers = true,
    # bottom drag and horizontal mixing
    z0 = 2.5e-4,
    drag_per_cell = true,          # log law at each bottom cell's half height
    offshore_free_slip = false,    # no drag beyond the break
    free_slip = false,             # no drag anywhere
    nu4 = 0.0,                     # biharmonic viscosity, m^4/s
    kappa4 = 0.0,                  # and tracer diffusivity
    # boundary strips
    inflow_tau_hours = 48.0,       # south: u, v, T, S
    outflow_sponge = true,         # north: u
    outflow_sponge_v = false,      # north: v as well
    outflow_sponge_hours = 48.0,
    north_ts_hours = 48.0,         # north: T, S
    east_sponge_width = 0.0,       # east: > 0 adds a viscosity rising to east_sponge_visc (m^2/s)
    east_sponge_visc = 20.0,
    # open boundaries under wind (flow_over_shoals_sweep.jl, "The wind's current")
    wind_exterior = false,         # south and north exterior (and east eta) carry the wind's spun-up current
    free_east_north = false,       # north transport not pinned, east barotropic U, eta zero gradient
    flow_strips = false,           # one strip functor (needed for the east band); with wind_exterior the strips relax only where the exterior flows in
    east_bc = "open",              # east: "open" (u zero gradient, v free, Flather U to 0), "oblique" (u, v radiated
                                   # toward u = 0, v = v_ext; T, S reservoirs) or "wall" (closed)
    east_relax_width = 0.0,        # with flow_strips: an east band (m) relaxing u to 0, v to v_ext, T, S to the profiles
    east_relax_hours = 6.0,        # its timescale at the east edge (cos^2 taper to 0 at east_relax_width)
)

function read_run(file, index)
    runs = TOML.parsefile(file)["runs"]
    1 <= index <= length(runs) || error("run $index is out of range: $file has $(length(runs)) runs")
    t = runs[index]
    unknown = setdiff(keys(t), vcat(["run_label"], collect(String.(keys(DEFAULTS)))))
    isempty(unknown) || error("$(t["run_label"]): not settings of this model: $(join(sort(collect(unknown)), ", ")). " *
                              "For a table from before 2026-12-20 use the git tag pre-cleanup-2026-12-20.")
    for k in ("bathy", "shelf_profile")       # required, so that an old table cannot slip through
        get(t, k, "missing") == DEFAULTS[Symbol(k)] || error("$(t["run_label"]): $k must be \"$(DEFAULTS[Symbol(k)])\"")
    end
    value(k, default) = convert(typeof(default), get(t, String(k), default))
    p = map(value, keys(DEFAULTS), values(DEFAULTS))
    p = (; run_label=String(t["run_label"]), run_index=index, NamedTuple{keys(DEFAULTS)}(p)...)
    p.h_deep < p.Zsh || error("h_deep ($(p.h_deep)) must be deeper than Zsh ($(p.Zsh))")
    p.Lz >= -p.h_deep || error("Lz ($(p.Lz)) is shallower than h_deep ($(p.h_deep))")
    return p
end

isempty(ARGS) && error("usage: julia --project=. src/sweep/sweep_driver.jl <run index>")
const PARAMS_NAME = get(ENV, "SWEEP_PARAMS", "params_paper_sweep_main.toml")
const RUN = read_run(joinpath(@__DIR__, PARAMS_NAME), parse(Int, ARGS[1]))

# Output goes to scratch on Derecho, to $SWEEP_OUTPUT_ROOT when set (other
# clusters: tools/make_slurm.sh exports it from slurm_settings), to <repo>/sweep_output elsewhere.
const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
isfile(joinpath(ROOT, "Project.toml")) || error("$ROOT is not the project root")
const SCRATCH = "/glade/derecho/scratch/nguyen"
const OUTPUT_ROOT = !isempty(get(ENV, "SWEEP_OUTPUT_ROOT", "")) ? ENV["SWEEP_OUTPUT_ROOT"] :
                    isdir(SCRATCH) ? joinpath(SCRATCH, "unc-shoals", "sweep_output") : joinpath(ROOT, "sweep_output")
const CLUSTER = get(ENV, "SWEEP_CLUSTER", replace(PARAMS_NAME, r"^params_" => "", r"\.toml$" => ""))
const OUTPUT_DIR = joinpath(OUTPUT_ROOT, CLUSTER, "sweep_$(lpad(RUN.run_index, 3, '0'))_$(RUN.run_label)")
mkpath(OUTPUT_DIR)
cd(OUTPUT_DIR)

include(joinpath(ROOT, "src", "flow_over_shoals_sweep.jl"))

# A single run: how to plot it. (A sweep's array job has its own plotting job.)
if !haskey(ENV, "PBS_ARRAY_INDEX")
    println("""

    $(RUN.run_label) is done. To plot it, from the repo root:
      animation:    ./tools/run_vishoals.sh sweep_$(RUN.run_label) $CLUSTER
      energy maps:  PF_PDF=0 PF_RUNS="$(RUN.run_label)" bash tools/paper/run_pf_energy_maps.sh $CLUSTER
    """)
end

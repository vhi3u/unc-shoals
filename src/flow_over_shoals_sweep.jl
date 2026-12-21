# ═══════════════════════════════════════════════════════════════════════════
# flow_over_shoals_sweep.jl
# ═══════════════════════════════════════════════════════════════════════════
# Modified version of flow_over_shoals.jl for parameter sweeps.
# Reads sweep parameters from environment variables set by sweep_driver.jl:
#   SWEEP_Hs, SWEEP_SHOAL_LENGTH, SWEEP_SHELF_DEPTH, SWEEP_SHELF_BREAK_END,
#   SWEEP_RUN_LABEL, SWEEP_RUN_INDEX
# ═══════════════════════════════════════════════════════════════════════════

using Oceananigans
using Oceananigans.Grids: Periodic, Bounded, Closed, Open, znode, xnode, static_column_depthᶜᶜᵃ
using Oceananigans.BoundaryConditions: ObliqueRadiation, TracerReservoir
using Oceananigans.Units
using Oceananigans.BoundaryConditions: FieldBoundaryConditions
using Oceananigans.Fields: interior
using Oceananigans.TurbulenceClosures
using Oceananigans.OutputWriters
using Oceananigans.Forcings
using Oceananigans.Models.BulkDragBoundaryConditions: speed²ᶠᶜᶜ, speed²ᶜᶠᶜ
using Oceananigans.Operators: Δzᶠᶜᶜ, Δzᶜᶠᶜ
using Oceananigans.ImmersedBoundaries: PartialCellBottom
using Statistics: mean
using Oceanostics: RossbyNumber, KineticEnergy, ErtelPotentialVorticity
using Oceanostics.ProgressMessengers: TimedMessenger
using SeawaterPolynomials.TEOS10
import SeawaterPolynomials
using Printf: @sprintf
using NCDatasets
using DataFrames
using CUDA: has_cuda_gpu, allowscalar

# ═══════════════════════════════════════════════════════════════════════════
# Read sweep parameters from environment (set by sweep_driver.jl)
# Falls back to defaults so script can also be run standalone.
# ═══════════════════════════════════════════════════════════════════════════
sweep_Zs = parse(Float64, get(ENV, "SWEEP_Zs", "-5.0"))
sweep_shoal_length = parse(Float64, get(ENV, "SWEEP_SHOAL_LENGTH", "40000.0"))
sweep_sigma = parse(Float64, get(ENV, "SWEEP_SIGMA", "8000.0"))
sweep_Zsh = parse(Float64, get(ENV, "SWEEP_Zsh", "-25.0"))
sweep_shelf_break_end = parse(Float64, get(ENV, "SWEEP_SHELF_BREAK_END", "12000.0"))
sweep_rise_mid = parse(Float64, get(ENV, "SWEEP_RISE_MID", "63500.0"))
sweep_rise_width = parse(Float64, get(ENV, "SWEEP_RISE_WIDTH", "5000.0"))
# 0.0 reproduces the shoal-welded-to-the-coast geometry exactly.
sweep_shoal_start = parse(Float64, get(ENV, "SWEEP_SHOAL_START", "0.0"))
sweep_shoal_inner_width = parse(Float64, get(ENV, "SWEEP_SHOAL_INNER_WIDTH", "0.0"))
# Flat offshore depth. Must be deeper than Zsh or no shelf break exists.
sweep_h_deep = parse(Float64, get(ENV, "SWEEP_H_DEEP", "-50.0"))
# Domain depth and vertical spacing. Nz is derived, so changing Lz cannot
# silently change the vertical resolution.
sweep_Lz = parse(Float64, get(ENV, "SWEEP_LZ", "50.0"))
sweep_dz = parse(Float64, get(ENV, "SWEEP_DZ", "1.0"))
# Stratification below the deepest T/S breakpoint, as a FRACTION of the
# gradient in the segment above it. The profiles were constant below their
# last breakpoint, which left the bottom 40% of a 50 m column unstratified --
# 10 to 15 of 50 levels in the offshore reference column, every run, which is
# what forces ape_wedge.m to floor N^2 and makes eta and APE_qg unreliable
# there. A deeper domain would make that worse, not better. 0.0 reproduces
# the old constant tail exactly, so existing runs are unchanged.
const DEEP_STRAT_FRAC = parse(Float64, get(ENV, "SWEEP_DEEP_STRAT_FRAC", "0.0"))
# Multiply the T (and S) profiles' departures from their surface values
# (1 = every run before 2026-11-28). The profiles give N ~ 0.017 1/s, close to
# mooring B2 (Raleigh Bay) in summer, 0.021; B1, north of Hatteras and
# upstream of the shoal in southward flow, has 0.033 in summer (JJA means,
# MATLAB/shoal_stuff/ctd). Summer stratification there is thermal (B1: 12.5 C
# top to bottom, 0.8 psu), so scale T: strat_scale_T = 8.59 gives N^2 x 3.8
# (TEOS-10), 9.7 C top to bottom, like B1.
const STRAT_SCALE_T = parse(Float64, get(ENV, "SWEEP_STRAT_SCALE_T", "1.0"))
const STRAT_SCALE_S = parse(Float64, get(ENV, "SWEEP_STRAT_SCALE_S", "1.0"))
# Bounds-preserving tracer advection (false = every run before 2026-11-28).
# With no surface heat or freshwater flux, T and S can only be mixtures of the
# water in the domain and what the boundaries bring in -- all inside the range
# of the initial (south) profile -- so any value outside it is numerical.
# The summer-stratification runs (strat_scale_T 8.6-17.6) produced 40-70 C at
# the shoal tip's separation line and in the outflow boundary row
# (tools/locate_extremes.m). This switches on WENO's maximum-principle limiter
# (Zhang & Shu 2010, experimental in Oceananigans) with that range as bounds.
const BOUNDED_TRACERS = get(ENV, "SWEEP_BOUNDED_TRACERS", "false") == "true"
const CAPE_DYE = get(ENV, "SWEEP_CAPE_DYE", "false") == "true"
sweep_run_label = get(ENV, "SWEEP_RUN_LABEL", "standalone")
sweep_run_index = parse(Int, get(ENV, "SWEEP_RUN_INDEX", "0"))
sweep_wind_stress = parse(Float64, get(ENV, "SWEEP_WIND_STRESS", "0.0"))
sweep_v0 = parse(Float64, get(ENV, "SWEEP_V0", "0.2"))
sweep_dx = parse(Float64, get(ENV, "SWEEP_DX", "500.0"))
sweep_sim_days = parse(Float64, get(ENV, "SWEEP_SIM_DAYS", "50.0"))
# Alongshore domain length and the shoal's alongshore centre. 200 km with the
# shoal in the middle reproduces every earlier run. With open y boundaries the
# domain no longer has to be long enough for the wake to recirculate, so it can
# be shorter, with the shoal placed upstream to leave room for its wake.
const sweep_Ly = parse(Float64, get(ENV, "SWEEP_LY", "200000.0"))
# Cross-shore domain width. 150 km (every run before 2026-11-28) leaves ~87 km
# offshore of the 63.5 km break; a high-resolution run can afford much less.
const sweep_Lx = parse(Float64, get(ENV, "SWEEP_LX", "150000.0"))
const sweep_shoal_y0 = parse(Float64, get(ENV, "SWEEP_SHOAL_Y0", string(sweep_Ly / 2)))
# crest_length > 0: the flat crest is this long, starting where the coastal
# slope reaches Zs; shoal_length is then derived (see dshoal_param_bottom).
# 0 (the default) keeps shoal_length as given, as in every earlier run.
const sweep_crest_length = parse(Float64, get(ENV, "SWEEP_CREST_LENGTH", "0.0"))
# The table's L_s, from which the driver derived crest_length (NaN = not declared);
# only recorded in the output.
const SWEEP_L_S = parse(Float64, get(ENV, "SWEEP_L_S", "NaN"))
# Disturbance in the inflow nudging targets, as a fraction of v0 (0 = none,
# every run before 2026-11-26). See the inflow-noise block by the sponges.
const INFLOW_NOISE = parse(Float64, get(ENV, "SWEEP_INFLOW_NOISE", "0.0"))
# Bottom drag only where the bottom is shelf-deep; free slip over the slope and
# the deep region (false = drag everywhere, every run before 2026-11-26). See
# the drag block.
const OFFSHORE_FREE_SLIP = get(ENV, "SWEEP_OFFSHORE_FREE_SLIP", "false") == "true"
# Horizontal biharmonic viscosity = diffusivity, m^4/s (0 = none, every run
# before 2026-12-03). See the closure block.
const NU4 = parse(Float64, get(ENV, "SWEEP_NU4", "0.0"))
# Its tracer (T, S, dye) diffusivity, m^4/s; < 0 = NU4 (every run before
# 2026-12-08). Biharmonic diffusion is not monotone: it overshoots at sharp
# fronts, and the WENO bounds limit advection only. PT1B_Zs0_L10 grew a surface
# cell 1.2 C above any initial or target T at the east strip's inner edge.
# 0 leaves the tracers to WENO alone; momentum keeps NU4.
const KAPPA4 = let k = parse(Float64, get(ENV, "SWEEP_KAPPA4", "-1.0")); k < 0 ? NU4 : k end
# Bottom representation and drag law, from the channel tests of
# src/test_bottom_cells.jl (2026-12-02). Defaults reproduce every earlier run.
#   PARTIAL_CELLS  PartialCellBottom instead of GridFittedBottom: the same drag
#                  and mixing, but no staircase noise in the near-bed w
#   MIN_FRAC       its minimum fractional cell height (0.5 matched 0.2 within
#                  1% and keeps the thinnest cell's drag stable at the usual Δt)
#   DRAG_PER_CELL  C_d from the log law at half the height of each bottom
#                  cell (a partial cell is thinner, so its C_d is larger):
#                  the effective drag <|τ|>/<|ū|²> then holds to 1% from
#                  Δz = 1 to 0.25 m, where a fixed C_d drifts 20-24%
#   Z0             roughness length (m), 2.5e-4 smooth sand (every earlier run)
#   FREE_SLIP      no bottom drag at all (the roughness sweep's lower limit)
const PARTIAL_CELLS = get(ENV, "SWEEP_PARTIAL_CELLS", "false") == "true"
const MIN_FRAC = parse(Float64, get(ENV, "SWEEP_MIN_FRAC", "0.5"))
const DRAG_PER_CELL = get(ENV, "SWEEP_DRAG_PER_CELL", "false") == "true"
const SWEEP_Z0 = parse(Float64, get(ENV, "SWEEP_Z0", "2.5e-4"))
const FREE_SLIP = get(ENV, "SWEEP_FREE_SLIP", "false") == "true"
# Open y only: also relax u and v (not just T and S) in the north outflow strip,
# across its full width (false = tracer-only strip, every run before
# 2026-11-28). See the outflow-strip block by the sponges.
const OUTFLOW_SPONGE = get(ENV, "SWEEP_OUTFLOW_SPONGE", "false") == "true"
# With OUTFLOW_SPONGE: also relax v -> v∞(x) there (true, every run before
# 2026-11-30). false relaxes u -> 0 only and leaves v free, so the outflow's
# split between shelf and offshore is the model's own: see the strip block.
const OUTFLOW_SPONGE_V = get(ENV, "SWEEP_OUTFLOW_SPONGE_V", "true") == "true"
# With OUTFLOW_SPONGE: the u (and v) relaxation time of the north strip, hours
# (6 = params.τ, every run before 2026-12-16). Longer lets eddies and the wake
# reach the radiation boundary and leave instead of being stopped in the strip.
const OUTFLOW_SPONGE_HOURS = parse(Float64, get(ENV, "SWEEP_OUTFLOW_SPONGE_HOURS", "6.0"))
# Open y: the T and S relaxation time of the north strip, hours (24, every run
# before 2026-12-18). Nudging faster than the inertial period (20.7 h) knocks
# the strip out of geostrophic balance and it radiates inertia-gravity waves.
const NORTH_TS_HOURS = parse(Float64, get(ENV, "SWEEP_NORTH_TS_HOURS", "24.0"))
# Gulf Stream-like offshore jet added to the inflow profile:
#   v_gs(x) = GS_V sech²((x - GS_X) / GS_W), depth-uniform, geostrophic
# (its sea-level step is in η_geo). GS_V = 0 (default): no jet, every run
# before 2026-11-30. It is part of v∞, so it enters everything the inflow
# does: the inflow strip and boundary, the transport pin, the east strip's
# target, the initial state.
const GS_V = parse(Float64, get(ENV, "SWEEP_GS_V", "0.0"))
const GS_X = parse(Float64, get(ENV, "SWEEP_GS_X", "65000.0"))
const GS_W = parse(Float64, get(ENV, "SWEEP_GS_W", "8000.0"))
# Open y + open east: hold the east boundary's exterior sea level at the
# inflow's geostrophic level, eta_geo(Lx), instead of 0 (false = 0, every run
# before 2026-11-29). See the east-boundary block.
const EAST_ETA_GEO = get(ENV, "SWEEP_EAST_ETA_GEO", "false") == "true"
# Open east: a nudging strip inside the radiation boundary, this wide (m; 0 =
# none, every run before 2026-11-29), relaxing u -> 0, v -> v∞(x), T and S to
# the inflow profiles at a rate ramping linearly from 0 at its inner edge to
# 1 / EAST_SPONGE_DAYS at x = Lx. See the sponge block.
const EAST_SPONGE_WIDTH = parse(Float64, get(ENV, "SWEEP_EAST_SPONGE_WIDTH", "0.0"))
const EAST_SPONGE_DAYS = parse(Float64, get(ENV, "SWEEP_EAST_SPONGE_DAYS", "1.0"))
# Whether the east strip also nudges u -> 0 (true: every run before
# 2026-12-13). false nudges only v, T and S, so the strip leaves the cross-shore
# Ekman flow alone: under a downwelling wind it must come IN at the surface.
const EAST_SPONGE_U = get(ENV, "SWEEP_EAST_SPONGE_U", "true") == "true"
# Whether the east strip nudges v -> v∞(x) (true: every run before
# 2026-12-15). false leaves the along-shore flow to pass through it: only u
# (if EAST_SPONGE_U), T and S are nudged.
const EAST_SPONGE_V = get(ENV, "SWEEP_EAST_SPONGE_V", "true") == "true"
# The shape of the east strip's rate across its width W from its inner edge x0:
#   "linear" (every run before 2026-12-15): (x - x0)/W, Oceananigans'
#            PiecewiseLinearMask; its slope jumps from 0 to 1/W at x0
#   "cos2"   sin^2(pi/2 (x - x0)/W): the same mean rate, but its slope is
#            0 at x0 and at Lx, so the rate starts smoothly. The linear
#            strip's inner edge bunched the isopycnals in sponge_test
#            (2026-12-15); a kink in the damping reflects the shortest waves.
const EAST_SPONGE_SHAPE = get(ENV, "SWEEP_EAST_SPONGE_SHAPE", "linear")
EAST_SPONGE_SHAPE in ("linear", "cos2") || error("SWEEP_EAST_SPONGE_SHAPE must be linear or cos2; got $(EAST_SPONGE_SHAPE)")
# A viscous east strip: a horizontal Laplacian viscosity (momentum only)
# rising from 0 at the strip's inner edge to EAST_SPONGE_VISC (m^2/s) at
# x = Lx, in the strip's shape (0 = none, every run before 2026-12-15).
# Nudging u, v at 1/0.25 d (faster than the inertial period) knocks the strip's
# flow out of balance and it radiates inertia-gravity waves across the domain
# (sponge_test runs 2-7); a viscosity damps eddies and waves without a target
# to pull toward. Use it with east_sponge_u = east_sponge_v = false, the strip
# then nudging only T and S (Marchesiello et al. 2001: a viscous sponge plus
# tracer nudging inside a radiation boundary).
const EAST_SPONGE_VISC = parse(Float64, get(ENV, "SWEEP_EAST_SPONGE_VISC", "0.0"))
# EAST_SPONGE_NUDGE = false: the strip nudges nothing (no u, v, T, S
# relaxation) and is only the viscosity above, so it has no target state to
# make a front or an edge step against (the 40 km strip's step at its inner
# edge, sponge_test run 20). For a zero-gradient east boundary, where small
# scales still collect at x = Lx with no wind (runs 12, 17, 21).
const EAST_SPONGE_NUDGE = get(ENV, "SWEEP_EAST_SPONGE_NUDGE", "true") == "true"
# A GPU-safe mask (a plain struct, called as mask(x, y, z) by Relaxation).
struct EastCos2Mask{FT}
    x0::FT
    W::FT
end
@inline (m::EastCos2Mask)(x, y, z) = x < m.x0 ? zero(x) : sin(oftype(x, π / 2) * min((x - m.x0) / m.W, one(x)))^2
# Inflow relaxation time of u at the open east boundary, days (1: every run
# before 2026-12-13). On inflow the radiation scheme relaxes the boundary u
# toward its exterior value 0 in this time, which throttles a surface Ekman
# INFLOW (downwelling wind): the water upwells at the boundary instead and
# builds a front there (PS_Wm02, 2026-12-13). T and S keep 1 day, so what does
# come in carries the inflow water mass.
const EAST_U_INFLOW_DAYS = parse(Float64, get(ENV, "SWEEP_EAST_U_INFLOW_DAYS", "1.0"))
# Open east: the exterior u is the wind's Ekman profile instead of 0 (false,
# every run before 2026-12-17). A uniform alongshore stress tau carries
# U_E = tau / (rho0 f) per metre of coast to the right of the wind, in a
# surface layer, with an equal return below (no net flow: target_transport
# = 0). With u -> 0 outside, the radiation scheme can pass the surface outflow
# of an upwelling wind but has nothing to supply the return inflow at depth
# (and under a downwelling wind the surface inflow), so the water turns over at
# the boundary instead: the east-boundary front of PS_Wm02. Profile
#   u_ext(z) = U_E(t) [exp(z / d) / (d (1 - exp(-H / d))) - 1 / H],
# d = EAST_EKMAN_DEPTH (m), H the water depth at x = Lx; it integrates to 0
# over the column and follows the wind's ramp and envelope. Its pull on inflow
# is EAST_U_INFLOW_DAYS: set it short (1 d) with this, or the exterior barely
# acts. T, S on inflow stay the south profile (east_radiation, 1 d).
const EAST_EKMAN = get(ENV, "SWEEP_EAST_EKMAN", "false") == "true"
const EAST_EKMAN_DEPTH = parse(Float64, get(ENV, "SWEEP_EAST_EKMAN_DEPTH", "10.0"))
# EAST_U_CLAMP: u at x = Lx is set to its exterior value at every depth (the
# Ekman profile with EAST_EKMAN, else 0), with no radiation. The radiation
# scheme treats each depth on its own, so under wind it kept only a 1-3 m
# surface inflow against the interior's ~10 m Ekman layer and let -7 m flow
# out: the water upwelled at the boundary, a cold band and a jet formed, and
# eddies grew from it (east_bc_test, 2026-12-17). T, S keep east_radiation.
const EAST_U_CLAMP = get(ENV, "SWEEP_EAST_U_CLAMP", "false") == "true"
# EAST_EKMAN_SLAB: the Ekman exterior is a slab, uniform over the top
# EAST_EKMAN_DEPTH m with a 2 m tanh edge, instead of exp(z / d). The model's
# Ekman layer is a slab over the mixed layer (u -4 cm/s at -1 m, -2.4 at -7 m),
# which exp(z / 10 m) misses (-0.2 at -7 m), so a clamp to it still diverges.
const EAST_EKMAN_SLAB = get(ENV, "SWEEP_EAST_EKMAN_SLAB", "false") == "true"
# EAST_U_GRADIENT: u at x = Lx copies the column next to it (zero gradient,
# no exterior state, no radiation): whatever Ekman structure the interior has
# leaves unchanged, so the boundary makes no divergence and no w.
const EAST_U_GRADIENT = get(ENV, "SWEEP_EAST_U_GRADIENT", "false") == "true"
# EAST_TS_GRADIENT: T and S zero gradient at x = Lx (no exterior profile).
const EAST_TS_GRADIENT = get(ENV, "SWEEP_EAST_TS_GRADIENT", "false") == "true"
# Open east: an oblique radiation condition on v, the tangential velocity, at
# x = Lx, toward v∞(Lx) (false: no condition, so the boundary is free slip for
# v, every run before 2026-12-09). The y boundaries treat u, their tangential
# velocity, the same way. A free-slip v lets a jet grow against the boundary
# (the 0.3-0.4 m/s northward jet of 2026-11-29 that the nudging strip was
# added to remove); this is the test of removing it at the boundary instead.
const EAST_V_RADIATION = get(ENV, "SWEEP_EAST_V_RADIATION", "false") == "true"
# East boundary: open (radiation, true: every run before 2026-12-14) or a
# closed wall (false): no normal flow, no tracer flux. With a wall the east
# nudging strip (EAST_SPONGE_WIDTH > 0) is what absorbs the offshore signal;
# without one the old 50 km, 6 h sponge (east_mask) is used, as before open_east.
const OPEN_EAST = get(ENV, "SWEEP_OPEN_EAST", "true") == "true"
# Relaxation time of the SOUTH inflow strip (u, v, T, S, dye), hours (6: every
# run before 2026-12-14). The north outflow strip and the old east sponge keep
# params.τ = 6 h.
const INFLOW_TAU_HOURS = parse(Float64, get(ENV, "SWEEP_INFLOW_TAU_HOURS", "6.0"))
# Which bathymetry: "param" (dshoal_vn_param.jl, every run before 2026-11-27)
# or "diamond" (dshoal_diamond.jl: Diamond Shoals' measured shape, optionally
# with a land cape) or "capeprofile" (dshoal_capeprofile_bottom in
# dshoal_diamond.jl, 2026-12-07: x-profiles from each coast, the cape running
# into the shelf with no step and no minimum depth, fit to GEBCO). The diamond
# keys below are read for both; it also uses Zs, sigma, Zsh, crest_length,
# rise_width and h_deep from above. capeprofile also reads the CP_ keys.
const BATHY = get(ENV, "SWEEP_BATHY", "param")
BATHY in ("param", "diamond", "capeprofile") || error("SWEEP_BATHY must be param, diamond or capeprofile, got $BATHY")
const CAPE_BATHY = BATHY in ("diamond", "capeprofile")     # a land cape, the shoal measured from its point
const DS_TIP_DEPTH = parse(Float64, get(ENV, "SWEEP_TIP_DEPTH", "-13.0"))
const DS_TAPER_LENGTH = parse(Float64, get(ENV, "SWEEP_TAPER_LENGTH", "3000.0"))
const DS_SHOREFACE_WIDTH = parse(Float64, get(ENV, "SWEEP_SHOREFACE_WIDTH", "10000.0"))
const DS_BREAK_DISTANCE = parse(Float64, get(ENV, "SWEEP_BREAK_DISTANCE", "22000.0"))
const DS_CAPE_LENGTH = parse(Float64, get(ENV, "SWEEP_CAPE_LENGTH", "0.0"))
# capeprofile only: the shoreface e-folding distance from each coast (m), the
# cape's angle to the y axis (deg) and the crest's shoulder at the point (m).
const CP_SHOREFACE_L = parse(Float64, get(ENV, "SWEEP_SHOREFACE_L", "4700.0"))
const CP_CAPE_ANGLE = parse(Float64, get(ENV, "SWEEP_CAPE_ANGLE", "34.0"))
const CP_SHOULDER_LENGTH = parse(Float64, get(ENV, "SWEEP_SHOULDER_LENGTH", "1000.0"))
# capeprofile only: "param" puts the shoal on dshoal_vn_param.jl's shelf
# (coastal ramp, slope to Zsh by shelf_break_end, break at break_distance),
# the old reference domain's; see dshoal_capeprofile_bottom.
const CP_SHELF_PROFILE = get(ENV, "SWEEP_SHELF_PROFILE", "capeprofile")
# Offshore edge of the inflow jet. It sits on the shelf break: 65 km for the
# param bathymetry (break at 63.5 km, as in every earlier run); for diamond
# and capeprofile, at the break, cape_length + break_distance.
const JET_XS = CAPE_BATHY ? DS_CAPE_LENGTH + DS_BREAK_DISTANCE : 65e3

# ── Time-varying wind ─────────────────────────────────────────────────────
# A constant wind and a constant jet settle into STEADY meanders around the
# shoal, and in every steady run so far those standing meanders carry 4-20x
# the buoyancy flux of the transient eddies. Real shelf wind comes in 2-10 day
# events, and fronts sharpened during an event go unstable when it relaxes.
#   steady     tau(t) = SWEEP_WIND_STRESS                      (default; as before)
#   pulsed     on/off events: SWEEP_WIND_STRESS is the PEAK, held for a fraction
#              SWEEP_WIND_DUTY of each SWEEP_WIND_PERIOD_DAYS, zero otherwise
#   reversing  +peak for half of each period, -peak for the other half (mean 0)
# Edges are smoothed over about half an inertial period. Choose a period that
# divides the 10-day averaging window (5 or 10 d), so every average spans
# whole cycles. The time-mean stress is written to sweep_metadata as
# wind_stress_mean; the MATLAB tools use it for the Ekman transport.
const WIND_MODE_NAME = get(ENV, "SWEEP_WIND_MODE", "steady")
const WIND_MODE_ID = WIND_MODE_NAME == "steady" ? 0 :
                     WIND_MODE_NAME == "pulsed" ? 1 :
                     WIND_MODE_NAME == "reversing" ? 2 :
                     error("SWEEP_WIND_MODE must be steady, pulsed or reversing, not '$WIND_MODE_NAME'")
const WIND_PERIOD_DAYS = parse(Float64, get(ENV, "SWEEP_WIND_PERIOD_DAYS", "10.0"))
const WIND_DUTY = parse(Float64, get(ENV, "SWEEP_WIND_DUTY", "0.5"))
WIND_MODE_ID == 1 && !(0 < WIND_DUTY < 1) && error("SWEEP_WIND_DUTY must lie in (0, 1), not $WIND_DUTY")
WIND_MODE_ID > 0 && !(WIND_PERIOD_DAYS > 0) && error("SWEEP_WIND_PERIOD_DAYS must be positive")

# ── Cross-shelf salinity front ────────────────────────────────────────────
# The interior starts horizontally uniform and the inflow strip is nudged
# back to that one profile, so nothing maintains a cross-shelf density
# contrast except what wind and the shoal build. Zhao et al.'s eddies feed on
# a continuously supplied light coastal water mass. This adds one: shelf water
# FRESHER by SWEEP_FRONT_DS psu inshore of SWEEP_FRONT_X, with a tanh front of
# half-width SWEEP_FRONT_WIDTH:
#   S(x, z) = S_ambient(z) - DS * 1/2 [1 - tanh((x - X) / W)] * G(z)
#   G(z) = exp(z / SWEEP_FRONT_DEPTH)   (surface-trapped), or 1 if that is 0
#                                       (full-depth, the default)
# Applied to the initial condition AND the inflow nudging target, so the
# inflow keeps resupplying it. Without the second the nudging erases the
# front within one pass of the periodic channel. The east open boundary is
# 130 km offshore of any front used here, where the anomaly is < 1e-10 psu,
# so its exterior state is unchanged. Salinity only, with temperature
# unchanged, so salinity doubles as Zhao et al.'s freshwater tracer:
# FWF = int u (S_ref - S)/S_ref. DS = 0 (the default) reproduces every
# earlier run exactly.
#
# TEMPERATURE FRONT (SWEEP_FRONT_DT, K): the same shape, inshore COLDER by DT,
# i.e. warm water offshore, the Gulf Stream side of a shelf-break front.
#
# THERMAL-WIND INFLOW (SWEEP_FRONT_TW = true, needs FRONT_DEPTH > 0). Without
# it the inflow carries the front with a depth-uniform jet, out of balance.
# With it, the jet gets the shear that balances the front, zero at depth and
# surface-intensified, in the inflow strip, the open-boundary exterior, the
# pinned transport, the boundary η and the initial state. With the coast to
# the west, warm-offshore (DT > 0) gives NORTHWARD surface shear (with the
# jet); fresh-inshore (DS > 0) gives SOUTHWARD (against it). Formulas, signs
# and the test: src/front_profile.jl, tools/test_front_thermal_wind.jl.
include(joinpath(@__DIR__, "front_profile.jl"))
const FRONT_DS = parse(Float64, get(ENV, "SWEEP_FRONT_DS", "0.0"))
const FRONT_DT = parse(Float64, get(ENV, "SWEEP_FRONT_DT", "0.0"))
const FRONT_X = parse(Float64, get(ENV, "SWEEP_FRONT_X", "20000.0"))
const FRONT_W = parse(Float64, get(ENV, "SWEEP_FRONT_WIDTH", "4000.0"))
const FRONT_H = parse(Float64, get(ENV, "SWEEP_FRONT_DEPTH", "0.0"))
const FRONT_TW = get(ENV, "SWEEP_FRONT_TW", "false") == "true"
(FRONT_DS != 0 || FRONT_DT != 0) && !(FRONT_W > 0) && error("SWEEP_FRONT_WIDTH must be positive")
FRONT_TW && !(FRONT_H > 0) && error("SWEEP_FRONT_TW needs a surface-trapped front: SWEEP_FRONT_DEPTH > 0")
@inline S_front(x, z) = -FRONT_DS * front_xshape(x, FRONT_X, FRONT_W) * front_zshape(z, FRONT_H)
@inline T_front(x, z) = -FRONT_DT * front_xshape(x, FRONT_X, FRONT_W) * front_zshape(z, FRONT_H)

@info "Wind mode: $WIND_MODE_NAME (period $WIND_PERIOD_DAYS d, duty $WIND_DUTY); front: DS=$FRONT_DS psu, DT=$FRONT_DT K at x=$FRONT_X m, width $FRONT_W m, depth scale $FRONT_H m, thermal-wind inflow $FRONT_TW"
@info "Sweep parameters: Zs=$sweep_Zs, shoal_length=$sweep_shoal_length, shoal_start=$sweep_shoal_start, shoal_inner_width=$sweep_shoal_inner_width, sigma=$sweep_sigma, Zsh=$sweep_Zsh, shelf_break_end=$sweep_shelf_break_end, wind_stress=$sweep_wind_stress, v0=$sweep_v0"

# build
@info "building domain"

# switches
LES = true
mass_flux = true
# y boundaries. Periodic (the default, every run before 2026-11-25): water
# leaving the north re-enters the south through the nudging strip. Open
# (SWEEP_OPEN_Y = true, Oceananigans >= 0.118): the jet enters through the
# south boundary and leaves through the north one, so the shoal's wake is not
# recirculated. See the boundary-condition section and src/test_open_boundaries.jl,
# where this configuration was developed and tested.
const open_y = get(ENV, "SWEEP_OPEN_Y", "false") == "true"
periodic_y = !open_y
gradient_IC = false
sigmoid_v_bc = true
sigmoid_ic = true
sigmoid_wind = false         # uniform wind. The taper's stress gradient drives
# shear instability at the taper line (seen in runs 51/52), and with open_east
# there is no sponge for it to protect.
is_coriolis = true
checkpointing = false
shoal_bath = true
ramp_wind = true             # ramp τ over ~2 inertial periods
open_east = OPEN_EAST        # radiative east boundary (SWEEP_OPEN_EAST) or wall + strip

# Vertical mixing closure. :catke is the recommended production choice;
# :ribased and :constant exist so the wind run can be repeated against the
# closure used in shoals38/39 without changing anything else.
closure_choice = :catke      # :catke | :ribased | :constant
# Equation of state. :teos10 is the physically correct choice (the linear
# default's alpha = 1.67e-4 is a ~10 C value; the true value here is 2.94e-4).
# :linear exists so a blow-up can be tested against the EOS as a single
# controlled variable without editing the model constructor.
eos_choice = :linear         # :teos10 | :linear
if has_cuda_gpu()
    arch = GPU()
else
    arch = CPU()
end
@info "architecture = $(arch)"

# ═══════════════════════════════════════════════════════════════════════════
# Bathymetry (shared with flow_over_shoals.jl)
# ═══════════════════════════════════════════════════════════════════════════
include(joinpath(@__DIR__, "dshoal_vn_param.jl"))
include(joinpath(@__DIR__, "dshoal_diamond.jl"))

# ═══════════════════════════════════════════════════════════════════════════
# simulation knobs
# ═══════════════════════════════════════════════════════════════════════════
run_number = sweep_run_index
sim_runtime = sweep_sim_days * days
callback_interval = 86400seconds
# Sub-inertial output. The inertial period is 20.74 h, so DAILY snapshots alias
# it to a spurious 6.35-day oscillation sitting squarely in the mesoscale band.
snapshot_interval = 6hours
run_tag = "sweep_$(sweep_run_label)"

# Lx stays at 150 km. The 250 km domain in flow_over_shoals_hydrostatic.jl was
# needed only to push the east SPONGE away from the shelf; with open_east there
# is no sponge. The bathymetry's offshore ramp is fixed at 63.5 km and no sweep
# parameter moves it, so 150 km leaves 87 km of offshore room — more than the
# 37 km the sponged 250 km domain actually left usable.
if LES
    params = (; Lx=sweep_Lx, Ly=sweep_Ly, Lz=sweep_Lz)
else
    params = (; Lx=sweep_Lx, Ly=sweep_Ly, Lz=sweep_Lz)
end

# Horizontal grid spacing is the knob, not Nx/Ny, so changing Lx can never
# silently change the resolution (and vice versa).
# Set per run from the sweep table (SWEEP_DX), default 500 m. Nx/Ny are
# derived, so changing dx cannot silently change the domain.
Δh = sweep_dx
# SWEEP_CPU_FULLGRID=true: a CPU run uses dx, dz as on the GPU (coarse CPU
# tests of the real set-up, src/sweep/east_bc_test.jl), not the 60x60x10 toy.
if arch == CPU() && get(ENV, "SWEEP_CPU_FULLGRID", "false") != "true"
    params = (; params..., Nx=60, Ny=60, Nz=10)
else
    params = (; params...,
        Nx=round(Int, params.Lx / Δh),
        Ny=round(Int, params.Ly / Δh),
        Nz=round(Int, params.Lz / sweep_dz))
end

x, y, z = (0, params.Lx), (0, params.Ly), (-params.Lz, 0)

# grid
# Oceananigans >= 0.118 sets topology per SIDE, and an open-boundary scheme is
# accepted only on an `Open` side: x is a coast wall at x = 0 and, with
# open_east, open at x = Lx. y is Periodic or Open at both ends.
x_topology = open_east ? (Closed, Open) : Bounded
y_topology = open_y ? Open : Periodic
# The bounds-preserving WENO limiter needs one more halo cell horizontally.
grid = RectilinearGrid(arch; size=(params.Nx, params.Ny, params.Nz), halo=(BOUNDED_TRACERS ? (5, 5, 4) : (4, 4, 4)), x, y, z,
                       topology=(x_topology, y_topology, Bounded))

# model parameters
if shoal_bath && BATHY == "diamond"
    slope_bottom = dshoal_diamond_bottom(params.Ly;
        Zs=sweep_Zs, tip_depth=DS_TIP_DEPTH,
        crest_length=(sweep_crest_length > 0 ? sweep_crest_length : 17e3),
        taper_length=DS_TAPER_LENGTH, sigma=sweep_sigma, Zsh=sweep_Zsh,
        shoreface_width=DS_SHOREFACE_WIDTH, break_distance=DS_BREAK_DISTANCE,
        rise_width=sweep_rise_width, h_deep=sweep_h_deep,
        cape_length=DS_CAPE_LENGTH, shoal_y0=sweep_shoal_y0)
    @info "Bathymetry: diamond (cape_length $(DS_CAPE_LENGTH / 1e3) km, break at x = $(JET_XS / 1e3) km)"
    GFB = PARTIAL_CELLS ? PartialCellBottom(slope_bottom; minimum_fractional_cell_height=MIN_FRAC) :
                          GridFittedBottom(slope_bottom)
    ib_grid = ImmersedBoundaryGrid(grid, GFB)
elseif shoal_bath && BATHY == "capeprofile"
    slope_bottom = dshoal_capeprofile_bottom(params.Ly;
        Zs=sweep_Zs, tip_depth=DS_TIP_DEPTH,
        crest_length=(sweep_crest_length > 0 ? sweep_crest_length : 17e3),
        shoulder_length=CP_SHOULDER_LENGTH, taper_length=DS_TAPER_LENGTH,
        sigma=sweep_sigma, Zsh=sweep_Zsh, shoreface_L=CP_SHOREFACE_L,
        break_distance=DS_BREAK_DISTANCE, rise_width=sweep_rise_width, h_deep=sweep_h_deep,
        cape_length=DS_CAPE_LENGTH, cape_angle=CP_CAPE_ANGLE, shoal_y0=sweep_shoal_y0,
        shelf_profile=CP_SHELF_PROFILE, shelf_break_end=sweep_shelf_break_end)
    CP_SHELF_PROFILE == "param" && @info "Bathymetry: capeprofile shoal on the param shelf (slope to Zsh by $(sweep_shelf_break_end / 1e3) km)"
    CP_SHELF_PROFILE == "step" && @info "Bathymetry: capeprofile shoal on the step shelf (0 m at the coast, a tanh step to Zsh over $(CP_SHOREFACE_L / 1e3) km)"
    CP_SHELF_PROFILE == "tanh" && @info "Bathymetry: capeprofile shoal on the tanh shelf (0 m at the coast, Zsh tanh(x / $(CP_SHOREFACE_L / 1e3) km))"
    @info "Bathymetry: capeprofile (cape_length $(DS_CAPE_LENGTH / 1e3) km at $(CP_CAPE_ANGLE) deg, break at x = $(JET_XS / 1e3) km, no minimum depth)"
    GFB = PARTIAL_CELLS ? PartialCellBottom(slope_bottom; minimum_fractional_cell_height=MIN_FRAC) :
                          GridFittedBottom(slope_bottom)
    ib_grid = ImmersedBoundaryGrid(grid, GFB)
elseif shoal_bath
    slope_bottom = dshoal_param_bottom(params.Ly;
        Zs=sweep_Zs,
        shoal_length=sweep_shoal_length,
        sigma=sweep_sigma,
        Zsh=sweep_Zsh,
        shelf_break_end=sweep_shelf_break_end,
        rise_mid=sweep_rise_mid,
        rise_width=sweep_rise_width,
        shoal_start=sweep_shoal_start,
        shoal_inner_width=sweep_shoal_inner_width,
        h_deep=sweep_h_deep,
        crest_length=(sweep_crest_length > 0 ? sweep_crest_length : nothing),
        shoal_y0=sweep_shoal_y0)
    GFB = PARTIAL_CELLS ? PartialCellBottom(slope_bottom; minimum_fractional_cell_height=MIN_FRAC) :
                          GridFittedBottom(slope_bottom)
    ib_grid = ImmersedBoundaryGrid(grid, GFB)
else
    ib_grid = grid
end

@info ib_grid

# ═══════════════════════════════════════════════════════════════════════════
# Stratification and Wind Setup
# ═══════════════════════════════════════════════════════════════════════════
if mass_flux
    v₀ = sweep_v0
else
    v₀ = 0.0
end

v₀ = abs(v₀)

# defaults
T_north_v1, S_north_v1 = 20.5389, 32.6264
T_south_v1, S_south_v1 = 24.5378, 35.5830

params = (; params...,
    v₀=v₀,
    Ls=20e3,
    Le=50e3,
    Lw=10e3,
    τ=6hours,
    τ_in=INFLOW_TAU_HOURS * hours,
    T_north_v1=T_north_v1,
    T_south_v1=T_south_v1,
    S_north_v1=S_north_v1,
    S_south_v1=S_south_v1,
    wind_stress=sweep_wind_stress)

# GPU-compatible SMOOTH piecewise linear T/S profiles (from CTD data)
const δ_smooth = 2.5

@inline smooth_step_z(z, z0) = 0.5 * (1.0 - tanh((z - z0) / δ_smooth))

@inline function T_north_pwl(z, v1=20.5389)
    z1, z2, z3 = -5.0, -15.0, -35.0
    v2, v3 = 17.8875, 14.3323
    v2, v3 = v1 + STRAT_SCALE_T * (v2 - v1), v1 + STRAT_SCALE_T * (v3 - v1)   # strat_scale_T
    m12 = (v2 - v1) / (z2 - z1)
    m23 = (v3 - v2) / (z3 - z2)
    val1 = v1
    val2 = v1 + m12 * (z - z1)
    val3 = v2 + m23 * (z - z2)
    val4 = v3 + DEEP_STRAT_FRAC * m23 * (z - z3)
    w1 = smooth_step_z(z, z1)
    w2 = smooth_step_z(z, z2)
    w3 = smooth_step_z(z, z3)
    return val1 * (1 - w1) + val2 * (w1 - w2) + val3 * (w2 - w3) + val4 * w3
end

@inline function T_south_pwl(z, v1=24.5378)
    STRAT_SCALE_T == 0 && return v1
    z1, z2, z3 = -5.0, -15.0, -30.0
    v2, v3 = 24.3073, 23.4116
    v2, v3 = v1 + STRAT_SCALE_T * (v2 - v1), v1 + STRAT_SCALE_T * (v3 - v1)   # strat_scale_T
    m12 = (v2 - v1) / (z2 - z1)
    m23 = (v3 - v2) / (z3 - z2)
    val1 = v1
    val2 = v1 + m12 * (z - z1)
    val3 = v2 + m23 * (z - z2)
    val4 = v3 + DEEP_STRAT_FRAC * m23 * (z - z3)
    w1 = smooth_step_z(z, z1)
    w2 = smooth_step_z(z, z2)
    w3 = smooth_step_z(z, z3)
    return val1 * (1 - w1) + val2 * (w1 - w2) + val3 * (w2 - w3) + val4 * w3
end

@inline function S_north_pwl(z, v1=32.6264)
    z1, z2, z3 = -5.0, -15.0, -35.0
    v2, v3 = 33.7062, 33.2648
    v2, v3 = v1 + STRAT_SCALE_S * (v2 - v1), v1 + STRAT_SCALE_S * (v3 - v1)   # strat_scale_S
    m12 = (v2 - v1) / (z2 - z1)
    m23 = (v3 - v2) / (z3 - z2)
    val1 = v1
    val2 = v1 + m12 * (z - z1)
    val3 = v2 + m23 * (z - z2)
    val4 = v3 + DEEP_STRAT_FRAC * m23 * (z - z3)
    w1 = smooth_step_z(z, z1)
    w2 = smooth_step_z(z, z2)
    w3 = smooth_step_z(z, z3)
    return val1 * (1 - w1) + val2 * (w1 - w2) + val3 * (w2 - w3) + val4 * w3
end

@inline function S_south_pwl(z, v1=35.5830)
    STRAT_SCALE_S == 0 && return v1
    z1, z2, z3 = -5.0, -15.0, -30.0
    v2, v3 = 35.9986, 36.1776
    v2, v3 = v1 + STRAT_SCALE_S * (v2 - v1), v1 + STRAT_SCALE_S * (v3 - v1)   # strat_scale_S
    m12 = (v2 - v1) / (z2 - z1)
    m23 = (v3 - v2) / (z3 - z2)
    val1 = v1
    val2 = v1 + m12 * (z - z1)
    val3 = v2 + m23 * (z - z2)
    val4 = v3 + DEEP_STRAT_FRAC * m23 * (z - z3)
    w1 = smooth_step_z(z, z1)
    w2 = smooth_step_z(z, z2)
    w3 = smooth_step_z(z, z3)
    return val1 * (1 - w1) + val2 * (w1 - w2) + val3 * (w2 - w3) + val4 * w3
end

# Temperature at East boundary (Offshore) - STRATIFIED
@inline function T_east_pwl(z)
    z1, z2, z3 = -5.0, -25.0, -45.0
    v1, v2, v3 = 25.0, 23.0, 21.0
    v2, v3 = v1 + STRAT_SCALE_T * (v2 - v1), v1 + STRAT_SCALE_T * (v3 - v1)   # strat_scale_T
    m12 = (v2 - v1) / (z2 - z1)
    m23 = (v3 - v2) / (z3 - z2)
    val1 = v1
    val2 = v1 + m12 * (z - z1)
    val3 = v2 + m23 * (z - z2)
    val4 = v3 + DEEP_STRAT_FRAC * m23 * (z - z3)
    w1 = smooth_step_z(z, z1)
    w2 = smooth_step_z(z, z2)
    w3 = smooth_step_z(z, z3)
    return val1 * (1 - w1) + val2 * (w1 - w2) + val3 * (w2 - w3) + val4 * w3
end

# Salinity at East boundary (Offshore) - STABLE (Saltier at depth)
@inline function S_east_pwl(z)
    z1, z2, z3 = -5.0, -25.0, -45.0
    v1, v2, v3 = 35.8, 36.0, 36.2      # Flipped: 35.8 at surface, 36.2 at bottom
    v2, v3 = v1 + STRAT_SCALE_S * (v2 - v1), v1 + STRAT_SCALE_S * (v3 - v1)   # strat_scale_S
    m12 = (v2 - v1) / (z2 - z1)
    m23 = (v3 - v2) / (z3 - z2)
    val1 = v1
    val2 = v1 + m12 * (z - z1)
    val3 = v2 + m23 * (z - z2)
    val4 = v3 + DEEP_STRAT_FRAC * m23 * (z - z3)
    w1 = smooth_step_z(z, z1)
    w2 = smooth_step_z(z, z2)
    w3 = smooth_step_z(z, z3)
    return val1 * (1 - w1) + val2 * (w1 - w2) + val3 * (w2 - w3) + val4 * w3
end

# Eastern boundary targets are now functions of z
params = (; params...)

#+++ Drag 
z₀ = SWEEP_Z0 # roughness length (2.5e-4 m: smooth sand, every run before 2026-12-02)
z₁ = Oceananigans.Grids.minimum_zspacing(grid, Center(), Center(), Center()) / 2
@info "Using z₁ =" z₁

const κᵛᵏ = 0.4 # von Karman constant
c_dz = (κᵛᵏ / log(z₁ / z₀))^2 # quadratic drag coefficient
@info "Defining momentum BCs with Cᴰ =" c_dz
drag = BulkDrag(coefficient=c_dz)
# Bottom facet only: with a stair-stepped bottom, applying drag to the vertical
# side faces of the steps is unphysical and is itself a grid-scale vorticity
# source. `immersed=drag` (the old form) does apply it to all faces.
immersed_drag = ImmersedBoundaryCondition(bottom=drag)
domain_bottom_drag = drag

# ── Offshore free slip (OFFSHORE_FREE_SLIP) ────────────────────────────────
# Our offshore floor is 50 m deep; a real one past the shelf break is
# hundreds to thousands of metres. With drag there, a 50 m column spins down
# in ~1 day (H / (Cd v)), so eddies and wake water that leave the shelf are
# damped where real ones would run on over a deep, frictionless interior. On
# the shelf (20-40 m) the bottom boundary layer really does fill the column,
# so the drag stays there. The coefficient is tapered with the depth of the
# facet: full drag shallower than |Zsh| + 5 m, none deeper than |Zsh| + 15 m,
# linear between (on the slope). The flat domain floor at -Lz is always
# deeper than that, so it is free slip. Same quadratic law as BulkDrag
# (τ = -Cᴰ |U| u, speed from all three components), as a discrete flux.
const DRAG_FULL_DEPTH = abs(sweep_Zsh) + 5.0
const DRAG_ZERO_DEPTH = abs(sweep_Zsh) + 15.0
# weight from the depth of the facet under fluid cell k (its bottom face)
@inline function drag_weight(k, grid)
    d = -znode(k, grid, Face())
    return clamp((DRAG_ZERO_DEPTH - d) / (DRAG_ZERO_DEPTH - DRAG_FULL_DEPTH), 0.0, 1.0)
end
@inline shelf_drag_u(i, j, k, grid, clock, fields, Cd) =
    @inbounds -Cd * drag_weight(k, grid) * sqrt(speed²ᶠᶜᶜ(i, j, k, grid, fields, 0, 0, 0)) * fields.u[i, j, k]
@inline shelf_drag_v(i, j, k, grid, clock, fields, Cd) =
    @inbounds -Cd * drag_weight(k, grid) * sqrt(speed²ᶜᶠᶜ(i, j, k, grid, fields, 0, 0, 0)) * fields.v[i, j, k]
if OFFSHORE_FREE_SLIP
    immersed_drag_u = ImmersedBoundaryCondition(bottom=FluxBoundaryCondition(shelf_drag_u, discrete_form=true, parameters=c_dz))
    immersed_drag_v = ImmersedBoundaryCondition(bottom=FluxBoundaryCondition(shelf_drag_v, discrete_form=true, parameters=c_dz))
    domain_bottom_drag = FluxBoundaryCondition(0.0)
    @info "Offshore free slip: bottom drag full shallower than $(DRAG_FULL_DEPTH) m, zero deeper than $(DRAG_ZERO_DEPTH) m; domain floor free slip"
else
    immersed_drag_u = immersed_drag_v = immersed_drag
end

# Per-cell log law (DRAG_PER_CELL): the same quadratic law, with C_d from the
# log law at half the height of the bottom cell this facet belongs to, so a
# thin partial cell gets its larger C_d (tested in src/test_bottom_cells.jl).
# Keeps the offshore taper when OFFSHORE_FREE_SLIP is on.
@inline cd_cell(Δz, z0) = (κᵛᵏ / log(Δz / 2 / z0))^2
@inline cell_drag_u(i, j, k, grid, clock, fields, p) =
    @inbounds -cd_cell(Δzᶠᶜᶜ(i, j, k, grid), p.z0) * ifelse(p.taper, drag_weight(k, grid), 1.0) *
              sqrt(speed²ᶠᶜᶜ(i, j, k, grid, fields, 0, 0, 0)) * fields.u[i, j, k]
@inline cell_drag_v(i, j, k, grid, clock, fields, p) =
    @inbounds -cd_cell(Δzᶜᶠᶜ(i, j, k, grid), p.z0) * ifelse(p.taper, drag_weight(k, grid), 1.0) *
              sqrt(speed²ᶜᶠᶜ(i, j, k, grid, fields, 0, 0, 0)) * fields.v[i, j, k]
if DRAG_PER_CELL && !FREE_SLIP
    pcell = (; z0=z₀, taper=OFFSHORE_FREE_SLIP)
    immersed_drag_u = ImmersedBoundaryCondition(bottom=FluxBoundaryCondition(cell_drag_u, discrete_form=true, parameters=pcell))
    immersed_drag_v = ImmersedBoundaryCondition(bottom=FluxBoundaryCondition(cell_drag_v, discrete_form=true, parameters=pcell))
    @info "Bottom drag: log law per bottom cell, z0 = $(z₀) m (full-cell C_d $(c_dz))"
end
if FREE_SLIP
    immersed_drag_u = immersed_drag_v = ImmersedBoundaryCondition(bottom=FluxBoundaryCondition(0.0))
    domain_bottom_drag = FluxBoundaryCondition(0.0)
    @info "Bottom drag: none (free slip everywhere)"
end
@info "Bottom: $(PARTIAL_CELLS ? "PartialCellBottom, minimum fraction $(MIN_FRAC)" : "GridFittedBottom")"
#---
if LES
    @inline tsbc(x, z, t) = T_south_pwl(z, T_south_v1)
    @inline tnbc(x, z, t) = T_north_pwl(z, T_north_v1)
    @inline ssbc(x, z, t) = S_south_pwl(z, S_south_v1)
    @inline snbc(x, z, t) = S_north_pwl(z, S_north_v1)
end

# ═══════════════════════════════════════════════════════════════════════════
# Wind stress
# ═══════════════════════════════════════════════════════════════════════════
ρ₀ = 1024.0
const f₀ = 2 * 7.292115e-5 * sind(35.2480)          # 8.42e-5 s⁻¹
const inertial_period = 2π / f₀                     # 20.74 h
const T_ramp = ramp_wind ? 2 * inertial_period : 0.0
const τ_kinematic = sweep_wind_stress / ρ₀         # m² s⁻²
const Lx_c = params.Lx
const Le_c = params.Le

@info @sprintf("f = %.3e s⁻¹, inertial period = %.2f h, wind ramp = %.1f h",
    f₀, inertial_period / 3600, T_ramp / 3600)

# Offshore taper: the east sponge relaxes v → 0 over the outer Le = 50 km. If
# the wind keeps accelerating v there, the sponge and the forcing fight each
# other permanently. Taper the stress to zero across that same band so the wind
# is uniform over the shelf and slope (0–100 km) and absent where the sponge
# takes over. Set sigmoid_wind = false for a genuinely uniform wind.
@inline wind_shape(x) = 0.5 * (1 - tanh((x - (Lx_c - Le_c)) / (0.25 * Le_c)))
@inline wind_ramp(t) = ifelse(T_ramp > 0, 1 - exp(-t / T_ramp), one(t))

# Time envelope of the stress (SWEEP_WIND_MODE). s = sin(2 pi t / P) is above
# cos(pi d) for a fraction d of each period, so thresholding it gives duty d;
# tanh with sharpness P / (2 pi T_edge) makes each edge last about T_edge.
const WIND_PERIOD = WIND_PERIOD_DAYS * 86400.0
const WIND_EDGE = inertial_period / 2
const WIND_THRESH = cospi(WIND_DUTY)
const WIND_SHARP = WIND_PERIOD / (2π * WIND_EDGE)
@inline function wind_envelope(t)
    s = sin(2π * t / WIND_PERIOD)
    return ifelse(WIND_MODE_ID == 0, one(t),
           ifelse(WIND_MODE_ID == 1, 0.5 * (1 + tanh((s - WIND_THRESH) * WIND_SHARP)),
                                     tanh(s * WIND_SHARP)))
end
# Time-mean of the envelope over one period, for the metadata (Ekman transport
# in the MATLAB tools). Exact for steady, ~duty for pulsed, ~0 for reversing.
const WIND_MEAN_FACTOR = WIND_MODE_ID == 0 ? 1.0 :
    mean(wind_envelope(t) for t in range(0, WIND_PERIOD, length=20001)[1:end-1])
@info @sprintf("wind envelope: mode %s, mean factor %.4f -> time-mean stress %.4g N/m^2",
    WIND_MODE_NAME, WIND_MEAN_FACTOR, sweep_wind_stress * WIND_MEAN_FACTOR)

if sigmoid_wind
    @inline wind_v_flux(x, y, t) = -τ_kinematic * wind_ramp(t) * wind_envelope(t) * wind_shape(x)
else
    @inline wind_v_flux(x, y, t) = -τ_kinematic * wind_ramp(t) * wind_envelope(t)
end

wind_bc_u = FluxBoundaryCondition(0.0)
wind_bc_v = FluxBoundaryCondition(wind_v_flux)

# Pinned, NOT tied to Lx. Tying k to Lx means changing the domain width
# silently rebroadens the inflow profile and breaks comparability between runs.
const k1_fixed = 80 / 150e3     # coastal sigmoid, e-folding width 1875 m
const k2_fixed = 40 / 150e3     # offshore sigmoid, e-folding width 3750 m

@inline function sigmoidal_s2(x)
    xS = JET_XS
    return 1 / (1 + exp(k2_fixed * (x - xS)))
end

# Thermal wind of the cross-shelf front (SWEEP_FRONT_TW; see the front block
# and src/front_profile.jl). α and β are those of the EOS the model runs
# (eos_choice), at the surface of the inflow water mass: exact for :linear,
# within ~2% for :teos10 (tools/test_front_thermal_wind.jl).
const FRONT_ALPHA, FRONT_BETA = if eos_choice === :teos10
    let eos = TEOS10EquationOfState(reference_density=ρ₀),
        T0 = T_south_pwl(0.0, params.T_south_v1), S0 = S_south_pwl(0.0, params.S_south_v1)
        (SeawaterPolynomials.thermal_expansion(T0, S0, 0.0, eos),
         SeawaterPolynomials.haline_contraction(T0, S0, 0.0, eos))
    end
else
    let eos = SeawaterBuoyancy().equation_of_state
        (eos.thermal_expansion, eos.haline_contraction)
    end
end
const FRONT_GAMMA = front_gamma(FRONT_DT, FRONT_DS, FRONT_ALPHA, FRONT_BETA)
const G_TW = 9.80665
@inline v_tw(x, z) = FRONT_TW ? front_tw_v(x, z, FRONT_X, FRONT_W, FRONT_H, FRONT_GAMMA, G_TW, f₀) : zero(x)
FRONT_TW && @info @sprintf("Thermal-wind inflow: alpha %.3e, beta %.3e, surface speed at the front %+.3f m/s",
                           FRONT_ALPHA, FRONT_BETA, v_tw(FRONT_X, 0.0))

# ── Inshore water mass (SWEEP_INNER_WATER) ─────────────────────────────────
# The separable front above perturbs the south water by one shape G(z). This
# instead puts a different WATER MASS inshore: mooring B1 (north of Hatteras,
# Mid-Atlantic Bight water; T_north_pwl/S_north_pwl knots, UNSCALED, since
# strat_scale_T = 8.59 applied to B1 gives about -33 C at depth), blended into
# the south (PT2E) water across the same tanh as the front:
#   T(x, z) = T_o(z) + [T_i(z) - T_o(z)] xshape(x)          (likewise S)
#   T_i = B1 temperature
#   S_i = S_o - INNER_SFRAC (S_o - S_B1)   (1 = B1 salinity; 0.5 = half its contrast)
# with X = SWEEP_FRONT_X and W = SWEEP_FRONT_WIDTH. Applied to the initial
# state, the inflow strip, the open-boundary exterior state and the north
# tracer strip, so the inflow keeps supplying it. Design and the three
# candidates: tools/interior_scenarios_preview.m and the cross-shelf front
# primer (vault, shoals/Reports/cross-shelf-front-primer).
#
# THERMAL WIND. With a linear EOS, db/dx = Δb(z) xshape'(x), Δb = b_i - b_o, so
#   v_tw(x, z) = xshape'(x)/f [D(z) - C(x)],   D(z) = ∫_{-Lz}^{z} Δb dz'
# and C(x) sets the reference (SWEEP_INNER_TW):
#   "depthmean"  zero depth mean over the local column (h at y = 0): the jet's
#                transport is unchanged, only its vertical structure. Default.
#   "bottom"     v_tw = 0 at the bed (the arrested state); removes transport
#                (89% of the jet for the full B1 contrast).
#   "none"       no thermal wind; the front adjusts on its own.
# Light water inshore makes the shear SOUTHWARD upward (against the jet). The
# surface η that balances it, g dη/dx = f v_tw(x, 0), is added to η_geo.
# D(z) is tabulated every 0.25 m and C, the column transport and η per grid
# column, all as constant tuples (GPU-safe; slope_bottom is a closure and
# cannot be called in a kernel). Columns are those of the y = 0 section, so
# over the cape (y ≈ 23-97 km) the initial thermal wind is out of balance,
# as the initial jet already is there.
const INNER_WATER = get(ENV, "SWEEP_INNER_WATER", "none")
INNER_WATER in ("none", "b1") || error("SWEEP_INNER_WATER must be none or b1, not '$INNER_WATER'")
const INNER_ON = INNER_WATER == "b1"
const INNER_SFRAC = parse(Float64, get(ENV, "SWEEP_INNER_SFRAC", "1.0"))
const INNER_TW_REF = get(ENV, "SWEEP_INNER_TW", "depthmean")
INNER_TW_REF in ("depthmean", "bottom", "none") || error("SWEEP_INNER_TW must be depthmean, bottom or none, not '$INNER_TW_REF'")
INNER_ON && (FRONT_DS != 0 || FRONT_DT != 0 || FRONT_TW) &&
    error("inner_water replaces the separable front: set front_ds = front_dt = 0 and front_tw = false")
INNER_ON && DEEP_STRAT_FRAC != 0 && error("inner_water assumes deep_strat_frac = 0 (constant profiles below the last knot)")
INNER_ON && gradient_IC && error("inner_water needs gradient_IC = false")
INNER_ON && eos_choice !== :linear && @warn "inner_water thermal wind uses the surface α, β: exact only for eos_choice = :linear"

# smooth piecewise-linear profile, knots -5, -15, z3, scale 1, constant tails
@inline function pwl3(z, v1, v2, v3, z3)
    z1, z2 = -5.0, -15.0
    m12 = (v2 - v1) / (z2 - z1)
    m23 = (v3 - v2) / (z3 - z2)
    w1, w2, w3 = smooth_step_z(z, z1), smooth_step_z(z, z2), smooth_step_z(z, z3)
    return v1 * (1 - w1) + (v1 + m12 * (z - z1)) * (w1 - w2) + (v2 + m23 * (z - z2)) * (w2 - w3) + v3 * w3
end
# Literals, not T_south_v1 etc.: non-const globals get boxed in GPU kernels.
@inline T_outer(z) = T_south_pwl(z, 24.5378)
@inline S_outer(z) = S_south_pwl(z, 35.5830)
@inline T_inner(z) = pwl3(z, 20.5389, 17.8875, 14.3323, -35.0)
@inline S_inner(z) = S_outer(z) - INNER_SFRAC * (S_outer(z) - pwl3(z, 32.6264, 33.7062, 33.2648, -35.0))
@inline T_mass(x, z) = INNER_ON ? front_xshape(x, FRONT_X, FRONT_W) * (T_inner(z) - T_outer(z)) : zero(x)
@inline S_mass(x, z) = INNER_ON ? front_xshape(x, FRONT_X, FRONT_W) * (S_inner(z) - S_outer(z)) : zero(x)

const INNER_DZT = 0.25
const INNER_NZT = round(Int, params.Lz / INNER_DZT) + 1
const INNER_NX = params.Nx
const INNER_DX = params.Lx / params.Nx
function inner_tables()
    zt = collect(range(-params.Lz, 0.0, length=INNER_NZT))
    Δb = [G_TW * (FRONT_ALPHA * (T_inner(z) - T_outer(z)) - FRONT_BETA * (S_inner(z) - S_outer(z))) for z in zt]
    D = zeros(INNER_NZT); E = zeros(INNER_NZT)
    for k in 2:INNER_NZT
        D[k] = D[k-1] + 0.5 * (Δb[k] + Δb[k-1]) * INNER_DZT
        E[k] = E[k-1] + 0.5 * (D[k] + D[k-1]) * INNER_DZT
    end
    interp(F, z) = (s = (clamp(z, -params.Lz, 0.0) + params.Lz) / INNER_DZT;
                    k = clamp(floor(Int, s) + 1, 1, INNER_NZT - 1); θ = s - (k - 1);
                    (1 - θ) * F[k] + θ * F[k+1])
    xc = Array(xnodes(grid, Center()))
    A = zeros(INNER_NX); C = zeros(INNER_NX); V = zeros(INNER_NX); vs = zeros(INNER_NX)
    for (i, x) in enumerate(xc)
        h = max(-slope_bottom(x, 0.0), 0.0)
        INNER_TW_REF == "none" && continue
        A[i] = front_dxshape(x, FRONT_X, FRONT_W) / f₀
        C[i] = INNER_TW_REF == "bottom" ? interp(D, -h) :
               h > 0.5 ? (interp(E, 0.0) - interp(E, -h)) / h : interp(D, 0.0)
        V[i] = A[i] * (interp(E, 0.0) - interp(E, -h) - h * C[i])   # column transport, m²/s
        vs[i] = A[i] * (interp(D, 0.0) - C[i])                         # surface v_tw
    end
    η = f₀ / G_TW * (cumsum(vs) .- 0.5 .* vs) .* INNER_DX              # g dη/dx = f v_tw(x, 0)
    return Tuple(D), Tuple(A), Tuple(C), Tuple(V), Tuple(η), vs
end
const INNER_D, INNER_A, INNER_C, INNER_VTW, INNER_ETA, INNER_VS =
    INNER_ON ? inner_tables() : (ntuple(_ -> 0.0, INNER_NZT), ntuple(_ -> 0.0, INNER_NX), ntuple(_ -> 0.0, INNER_NX),
                                 ntuple(_ -> 0.0, INNER_NX), ntuple(_ -> 0.0, INNER_NX), zeros(INNER_NX))
@inline inner_col(x) = clamp(unsafe_trunc(Int, x / INNER_DX) + 1, 1, INNER_NX)
@inline function inner_D(z)
    s = (clamp(z, -INNER_NZT * INNER_DZT + INNER_DZT, 0.0) + (INNER_NZT - 1) * INNER_DZT) / INNER_DZT
    k = clamp(unsafe_trunc(Int, s) + 1, 1, INNER_NZT - 1)
    θ = s - (k - 1)
    return (1 - θ) * INNER_D[k] + θ * INNER_D[k+1]
end
@inline v_inner(x, z) = INNER_ON ? (i = inner_col(x); INNER_A[i] * (inner_D(z) - INNER_C[i])) : zero(x)
@inline V_inner(x) = INNER_ON ? INNER_VTW[inner_col(x)] : zero(x)
@inline η_inner(x) = INNER_ON ? INNER_ETA[inner_col(x)] : zero(x)
INNER_ON && @info @sprintf("Inshore water B1 (salinity fraction %.2f) at x = %.1f km, W = %.1f km; thermal wind %s: surface v from %+.3f to %+.3f m/s, max |column transport| %.2f m^2/s, η range %.3f m",
                           INNER_SFRAC, FRONT_X / 1e3, FRONT_W / 1e3, INNER_TW_REF, minimum(INNER_VS), maximum(INNER_VS),
                           maximum(abs, INNER_VTW), maximum(INNER_ETA) - minimum(INNER_ETA))

# Gulf Stream-like jet (GS_V; zero by default) and its integral, for η_geo
@inline v_gs(x) = GS_V / cosh((x - GS_X) / GS_W)^2
@inline V_gs_int(x) = GS_V * GS_W * (tanh((x - GS_X) / GS_W) - tanh(-GS_X / GS_W))   # ∫₀ˣ v_gs dx

# velocity function
if sigmoid_v_bc
    @inline function v∞(x, z, t, p)
        xC = 3e3
        k1 = k1_fixed

        s1 = 1 / (1 + exp(-k1 * (x - xC)))
        s2 = sigmoidal_s2(x)
        s = (s1 - 1) + s2
        sc = clamp(s, 0.0, 1.0)
        return p.v₀ * sc + v_tw(x, z) + v_inner(x, z) + v_gs(x)
    end
else
    @inline function v∞(x, z, t, p)
        return p.v₀ + v_tw(x, z) + v_inner(x, z) + v_gs(x)
    end
end

# built-in masks
const south_mask = PiecewiseLinearMask{:y}(center=0.0, width=params.Ls)
const north_mask = PiecewiseLinearMask{:y}(center=params.Ly, width=params.Ls)
const east_mask = PiecewiseLinearMask{:x}(center=params.Lx, width=params.Le)

# targets
const global_params = params
# With inner_water, skip the table lookups of v_inner where no relaxation mask
# reaches (the masks are zero there, so the target is never used): the
# south and north strips (Ls) and an east strip if one is set.
@inline v_target_inflow(x, y, z, t) =
    INNER_ON && global_params.Ls < y < global_params.Ly - global_params.Ls && x < global_params.Lx - EAST_SPONGE_WIDTH ?
    zero(x) : v∞(x, z, t, global_params)

@inline T_target_south(x, y, z, t) = T_south_pwl(z, global_params.T_south_v1) + T_front(x, z) + T_mass(x, z)
# + S_front: the inflow strip resupplies the cross-shelf front (zero when
# SWEEP_FRONT_DS = 0).
@inline S_target_south(x, y, z, t) = S_south_pwl(z, global_params.S_south_v1) + S_front(x, z) + S_mass(x, z)

@inline T_target_north(x, y, z, t) = T_north_pwl(z, global_params.T_north_v1)
@inline S_target_north(x, y, z, t) = S_north_pwl(z, global_params.S_north_v1)

const T_target = T_target_south
const S_target = S_target_south
const inflow_mask = south_mask

# ── Inflow noise (INFLOW_NOISE > 0) ────────────────────────────────────────
# A controlled disturbance in the incoming flow. In a periodic run the shoal's
# wake re-enters through the south strip, which damps it to a few percent but
# not to zero, so the shoal always sees slightly disturbed water and its shear
# layer breaks into eddies within ~20 km. With open y boundaries the inflow is
# exactly v∞ and the shear layer has only round-off to grow from. This puts a
# disturbance of known size back in: the u and v targets of the south strip
# get a sum of NOISE_N cross-shore modes (wavelengths 6-40 km) oscillating at
# periods 0.5-5 days, with fixed phases (reproducible, GPU-safe, no callback).
# Shaped by the jet profile (zero at the coast and offshore), depth-uniform,
# scaled so its RMS is INFLOW_NOISE * v0 where the jet is full strength. The
# strip relaxes over τ = 6 h, so the fastest modes arrive somewhat weaker:
# measure the delivered amplitude with tools/inflow_diagnostics.m.
const NOISE_K = (2π / 40e3, 2π / 27e3, 2π / 18e3, 2π / 13e3, 2π / 9e3, 2π / 6e3)
const NOISE_Ω = (2π / 5days, 2π / 3.1days, 2π / 2.2days, 2π / 1.4days, 2π / 0.9days, 2π / 0.5days)
const NOISE_PHI_U = (0.31, 2.87, 4.12, 1.05, 5.66, 3.49)
const NOISE_PSI_U = (1.73, 0.48, 3.91, 5.20, 2.36, 4.77)
const NOISE_PHI_V = (4.40, 1.92, 0.67, 5.83, 3.15, 2.58)
const NOISE_PSI_V = (2.95, 5.41, 1.27, 0.12, 4.63, 3.80)
# each sin*cos term has RMS 1/2; NOISE_N of them with independent phases has
# RMS sqrt(N)/2, so scale by 2/sqrt(N) for an RMS of 1
const NOISE_AMP = INFLOW_NOISE * 2 / sqrt(length(NOISE_K))

@inline noise_sum(x, t, Φ, Ψ) = sum(map((k, ω, φ, ψ) -> sin(k * x + φ) * cos(ω * t + ψ), NOISE_K, NOISE_Ω, Φ, Ψ))
# v∞(x)/v0 * v0 = v∞(x): the noise follows the jet profile
@inline u_target_noisy(x, y, z, t) = NOISE_AMP * v∞(x, z, t, global_params) * noise_sum(x, t, NOISE_PHI_U, NOISE_PSI_U)
@inline v_target_noisy(x, y, z, t) = v∞(x, z, t, global_params) * (1 + NOISE_AMP * noise_sum(x, t, NOISE_PHI_V, NOISE_PSI_V))
INFLOW_NOISE > 0 && @info "Inflow noise: RMS $(INFLOW_NOISE) x v0 in the south strip's u and v targets"

# forcing functions — note there is no w sponge: w is diagnosed from continuity
# in the hydrostatic model and cannot (and should not) be relaxed.
# The south strip is kept with open y boundaries too. An open boundary passes
# what the interior sends it, but cannot make the interior accept the profile
# imposed on inflow (a depth-uniform jet that bottom drag shears within a few
# km): without the strip, test_open_boundaries.jl grew a 0.34 m/s
# recirculation along the inflow boundary. The analysis excludes the strip.
if true
    u_sponge_inflow = Relaxation(; rate=1 / global_params.τ_in, mask=inflow_mask,
                                 target=INFLOW_NOISE > 0 ? u_target_noisy : 0.0)
    u_sponge_e = Relaxation(; rate=1 / global_params.τ, mask=east_mask, target=0.0)

    v_sponge_inflow = Relaxation(; rate=1 / global_params.τ_in, mask=inflow_mask,
                                 target=INFLOW_NOISE > 0 ? v_target_noisy : v_target_inflow)
    v_sponge_e = Relaxation(; rate=1 / global_params.τ, mask=east_mask, target=0.0)

    T_sponge_inflow = Relaxation(; rate=1 / global_params.τ_in, mask=inflow_mask, target=T_target)
    T_sponge_e = Relaxation(; rate=1 / global_params.τ, mask=east_mask, target=T_target)

    S_sponge_inflow = Relaxation(; rate=1 / global_params.τ_in, mask=inflow_mask, target=S_target)
    S_sponge_e = Relaxation(; rate=1 / global_params.τ, mask=east_mask, target=S_target)

    # Open y: a weak TRACER-only sponge at the outflow end (1 day, 20 km).
    # Without it the 2.5 km test overshot S by 0.05 psu where the outflow
    # boundary meets the coast. Velocities are left to the radiation condition,
    # so eddies and the wake still leave freely. Exclude y > Ly - 20 km in the
    # analysis.
    if open_y
        north_strip = PiecewiseLinearMask{:y}(center=params.Ly, width=params.Ls)
        T_sponge_inflow = (T_sponge_inflow, Relaxation(; rate=1 / (NORTH_TS_HOURS * hours), mask=north_strip, target=T_target))
        S_sponge_inflow = (S_sponge_inflow, Relaxation(; rate=1 / (NORTH_TS_HOURS * hours), mask=north_strip, target=S_target))

        # OUTFLOW_SPONGE: a velocity sponge in the same strip, full width,
        # u -> 0 and v -> v∞(x) over τ (6 h, as in the inflow strip). The
        # radiation condition alone let eddies build up in the north-east
        # corner (DSN_cape_*_bt), where the offshore target is nearly stagnant
        # and two open boundaries meet. Standard practice: a nudging layer
        # inside the radiation boundary (Marchesiello et al. 2001). The
        # radiation BC still carries the transport out; the strip damps what
        # it cannot pass. The strip's dynamics are not physical, so the
        # analysis excludes y > Ly - Ls.
        #
        # OUTFLOW_SPONGE_V = false drops the v part. v -> v∞(x) PINS the
        # downstream shelf transport to the inflow's: water the shoal turns
        # offshore must come back onto the shelf before the strip, so the net
        # cross-shelf transport is set by the boundaries (Q_net ~ Q_shelf(y_up)
        # - Q_target in DSE_*). Without it the strip still damps u (the
        # cross-stream eddies that piled up in the NE corner) and T, S, and
        # Flather still pins the TOTAL outflow (no mean sea-level drift), but
        # how that outflow splits between the shelf and offshore is free.
        if OUTFLOW_SPONGE
            u_sponge_inflow = (u_sponge_inflow, Relaxation(; rate=1 / (OUTFLOW_SPONGE_HOURS * hours), mask=north_strip, target=0.0))
            if OUTFLOW_SPONGE_V
                v_sponge_inflow = (v_sponge_inflow, Relaxation(; rate=1 / (OUTFLOW_SPONGE_HOURS * hours), mask=north_strip, target=v_target_inflow))
            end
        end
    end

    # EAST_SPONGE_WIDTH > 0: a nudging layer inside the open east boundary
    # (Marchesiello et al. 2001), as the outflow strip is for the north. With
    # no flow offshore of the jet (v∞ = 0 past the shelf break) nothing carries
    # the cape's and shoal's eddies out, so they merge into large vortices and
    # pile up against the radiation boundary. u -> 0 matches the east
    # boundary's zero target transport; v -> v∞(x), which is 0 offshore
    # unless a front is imposed. Exclude x > Lx - EAST_SPONGE_WIDTH in the
    # analysis.
    !EAST_SPONGE_NUDGE && EAST_SPONGE_VISC <= 0 && EAST_SPONGE_WIDTH > 0 &&
        @warn "east_sponge_nudge = false with no east_sponge_visc: the east strip does nothing"
    if EAST_SPONGE_WIDTH > 0 && EAST_SPONGE_NUDGE   # open east, or the wall (OPEN_EAST = false)
        east_strip = EAST_SPONGE_SHAPE == "cos2" ?
                     EastCos2Mask(params.Lx - EAST_SPONGE_WIDTH, EAST_SPONGE_WIDTH) :
                     PiecewiseLinearMask{:x}(center=params.Lx, width=EAST_SPONGE_WIDTH)
        east_rate = 1 / (EAST_SPONGE_DAYS * days)
        astuple(a) = a isa Tuple ? a : (a,)
        EAST_SPONGE_U &&
            (u_sponge_inflow = (astuple(u_sponge_inflow)..., Relaxation(; rate=east_rate, mask=east_strip, target=0.0)))
        EAST_SPONGE_V &&
            (v_sponge_inflow = (astuple(v_sponge_inflow)..., Relaxation(; rate=east_rate, mask=east_strip, target=v_target_inflow)))
        T_sponge_inflow = (astuple(T_sponge_inflow)..., Relaxation(; rate=east_rate, mask=east_strip, target=T_target))
        S_sponge_inflow = (astuple(S_sponge_inflow)..., Relaxation(; rate=east_rate, mask=east_strip, target=S_target))
        @info @sprintf("East nudging strip: x > %.1f km, %s rate up to 1/%.2f d, on %s", (params.Lx - EAST_SPONGE_WIDTH) / 1e3,
                       EAST_SPONGE_SHAPE, EAST_SPONGE_DAYS,
                       join(vcat(EAST_SPONGE_U ? ["u"] : String[], EAST_SPONGE_V ? ["v"] : String[], ["T", "S"]), ", "))
    end

    # With open_east the east sponges are NOT applied. A sponge relaxing u -> 0
    # at an open boundary fights the radiation condition directly, and the T/S
    # sponge is redundant because the open BC prescribes the exterior on inflow.
    # A wall with the nudging strip uses the strip alone, like the open boundary.
    strip_only = open_east || EAST_SPONGE_WIDTH > 0
    if mass_flux
        forcings = strip_only ?
                   (u=u_sponge_inflow, v=v_sponge_inflow,
                    T=T_sponge_inflow, S=S_sponge_inflow) :
                   (u=(u_sponge_inflow, u_sponge_e),
                    v=(v_sponge_inflow, v_sponge_e),
                    T=(T_sponge_inflow, T_sponge_e),
                    S=(S_sponge_inflow, S_sponge_e))
    else
        forcings = strip_only ?
                   (T=T_sponge_inflow, S=S_sponge_inflow) :
                   (T=(T_sponge_inflow, T_sponge_e), S=(S_sponge_inflow, S_sponge_e))
    end
end

if open_y
    # ═══════════════════════════════════════════════════════════════════════
    # Open south (inflow) and north (outflow) boundaries
    # ═══════════════════════════════════════════════════════════════════════
    # Developed in src/test_open_boundaries.jl. Per field:
    #   v (normal)       ObliqueRadiation, exterior v∞(x): imposed on inflow over
    #                    1 h at the south; at the north, radiated on outflow
    #                    (weak 30-day pull) and nudged over 1 day on backflow.
    #                    Oblique, not Normal, radiation because eddies and the
    #                    wake reach the boundary at an angle.
    #   u (tangential)   ObliqueRadiation toward 0
    #   V (barotropic)   Flather with the transport PINNED to the jet's: in at
    #                    the south = out at the north, so the mean free surface
    #                    cannot drift. The exterior η is the GEOSTROPHIC one,
    #                    g dη/dx = f v∞ (~10 cm across the shelf): with η_ext = 0
    #                    Flather fights the jet's own balance.
    #   T, S             TracerReservoir: the exterior water mass (south profile,
    #                    plus the front if one is set) enters on inflow.
    # v_in is the depth-uniform jet; v_tw (zero unless SWEEP_FRONT_TW) the
    # front's thermal-wind shear, which the exterior state carries too.
    @inline v_in(x) = v∞(x, 0.0, 0.0, global_params) - v_tw(x, 0.0) - v_inner(x, 0.0)
    @inline v_ext_bc(x, z, t) = v_in(x) + v_tw(x, z) + v_inner(x, z)

    # Net inflow transport over the wet part of the y = 0 section, computed on
    # the actual grid so the pinned target is exactly what the interior holds.
    xc_cpu = Array(xnodes(grid, Center()))
    zc_cpu = Array(znodes(grid, Center()))
    Δx_in = params.Lx / params.Nx
    Δz_in = params.Lz / params.Nz
    Q_in = sum((v_in(xi) + v_tw(xi, zk) + v_inner(xi, zk)) * Δx_in * Δz_in
               for xi in xc_cpu for zk in zc_cpu if zk > slope_bottom(xi, 0.0))
    @info @sprintf("open y: inflow transport pinned at %.3e m^3/s", Q_in)

    # Discrete form (i, k, grid, clock, fields), as Flather's (U, η) tuple
    # requires; column depth from the immersed grid, which is GPU-safe.
    @inline function V_ext_bc(i, k, grid, clock, fields)
        x, h = xnode(i, grid, Center()), static_column_depthᶜᶜᵃ(i, 1, grid)
        V_tw = FRONT_TW ? front_tw_V(x, h, FRONT_X, FRONT_W, FRONT_H, FRONT_GAMMA, G_TW, f₀) : zero(x)
        return v_in(x) * h + V_tw + V_inner(x)
    end
    # ∫ of the sigmoid jet (k1_fixed, k2_fixed, xC = 3 km, xS = JET_XS); its clamp
    # is never active, so the integral is exact.
    @inline Fjet(x) = log1p(exp(k1_fixed * (x - 3e3))) / k1_fixed - x - log1p(exp(-k2_fixed * (x - JET_XS))) / k2_fixed
    # + the front's share: g dη/dx = f v_tw(x, 0), so the thermal-wind jet is
    # geostrophic at the surface and the flow below it is the depth-uniform jet
    @inline η_tw(x) = FRONT_TW ? front_tw_η(x, FRONT_X, FRONT_W, FRONT_H, FRONT_GAMMA) - front_tw_η(0.0, FRONT_X, FRONT_W, FRONT_H, FRONT_GAMMA) : zero(x)
    @inline η_geo(x) = f₀ / 9.80665 * (global_params.v₀ * (Fjet(x) - Fjet(0.0)) + V_gs_int(x)) + η_tw(x) + η_inner(x)
    @inline η_ext_bc(i, k, grid, clock, fields) = η_geo(xnode(i, grid, Center()))

    @inline T_ext_y(x, z, t) = T_south_pwl(z, 24.5378) + T_front(x, z) + T_mass(x, z)
    @inline S_ext_y(x, z, t) = S_south_pwl(z, 35.5830) + S_front(x, z) + S_mass(x, z)

    south_scheme = ObliqueRadiation(inflow_timescale=1hour, outflow_timescale=30days)
    north_scheme = ObliqueRadiation(inflow_timescale=1day, outflow_timescale=30days)
    reservoir = TracerReservoir(inflow_length_scale=10e3, outflow_length_scale=10e3)

    # South/north conditions per field, splatted into the constructors below.
    vy = (south=NormalFlowBoundaryCondition(v_ext_bc; scheme=south_scheme),
          north=NormalFlowBoundaryCondition(v_ext_bc; scheme=north_scheme))
    uy = (south=ValueBoundaryCondition(0.0; scheme=south_scheme),
          north=ValueBoundaryCondition(0.0; scheme=north_scheme))
    Ty = (south=ValueBoundaryCondition(T_ext_y; scheme=reservoir),
          north=ValueBoundaryCondition(T_ext_y; scheme=reservoir))
    Sy = (south=ValueBoundaryCondition(S_ext_y; scheme=reservoir),
          north=ValueBoundaryCondition(S_ext_y; scheme=reservoir))
    # The north exterior state stays the inflow's (v∞ h, η_geo): taking it
    # from the interior instead (zero-gradient U and η, target_transport for
    # the total) is ill-posed for the barotropic mode -- in a 1-day 1.3 km
    # test (2026-11-30) |u| reached 1-2 m/s from 0.05 after half a day, while
    # the same run with this condition stayed at 0.13. Test the north pin by
    # moving the boundary (Ly) instead.
    GS_V != 0 && @info @sprintf("Gulf Stream jet: %.2f m/s at x = %.1f km, sech² width %.1f km", GS_V, GS_X / 1e3, GS_W / 1e3)
    V_bcs = FieldBoundaryConditions(south=GravityWaveRadiationBoundaryCondition((V_ext_bc, η_ext_bc); target_transport=Q_in),
                                    north=GravityWaveRadiationBoundaryCondition((V_ext_bc, η_ext_bc); target_transport=Q_in))
else
    vy = uy = Ty = Sy = NamedTuple()
    V_bcs = nothing
end



if open_east
    # ═══════════════════════════════════════════════════════════════════════
    # Radiative eastern boundary
    # ═══════════════════════════════════════════════════════════════════════
    # A closed wall + sponge cannot pass the wind-driven Ekman transport; it is
    # forced downward instead, bending isopycnals at the sponge edge. An open
    # boundary lets it leave.
    #
    # outflow_timescale = Inf is PURE RADIATION. Any FINITE value applies
    #   dφ/dt + c dφ/dn = -(φ - φ_ext)/τ
    # i.e. it relaxes the boundary velocity toward the exterior value (0),
    # suppressing the very outflow we are trying to permit.
    #
    # target_transport (radiation schemes, Oceananigans >= 0.113) pins the NET
    # flux by shifting u uniformly along the boundary each step. The west
    # boundary is a closed coast and y is periodic, so the net must be ~0; the
    # vertical profile is left free, giving Ekman out at the surface and a
    # return inflow at depth.
    # outflow_timescale: FINITE, not Inf. Inf means literally no restoring term
    # on outflow, so the boundary value can drift without bound — and the whole
    # point of the Marchesiello et al. (2001) nudging is to prevent that. The
    # docstring's own example uses 360 days rather than Inf. At 30 days the
    # steady-state suppression is phi_b/phi_1 = Cn/(Cn + Dt/tau) >= 98% even for
    # a small phase-speed Courant number Cn, so the Ekman outflow is preserved
    # while the value stays bounded. (6 h, used in run 59, keeps only ~26% at
    # small Cn — that is why it passed just 11% of the Ekman transport.)
    east_radiation = NormalRadiation(outflow_timescale=30days,
        inflow_timescale=1days,
        target_transport=0)
    # u alone may take a longer inflow time (EAST_U_INFLOW_DAYS, see its
    # definition); T and S keep east_radiation's 1 day.
    east_radiation_u = NormalRadiation(outflow_timescale=30days,
        inflow_timescale=EAST_U_INFLOW_DAYS * days,
        target_transport=0)
    EAST_U_INFLOW_DAYS != 1 && @info @sprintf("East boundary: u inflow relaxation %.1f d (T, S: 1 d)", EAST_U_INFLOW_DAYS)

    # EAST_EKMAN: the exterior u is the Ekman profile (see its definition).
    # Discrete form, as T_east_bc: (j, k) index the east face.
    if EAST_EKMAN
        const H_EAST = min(-slope_bottom(params.Lx, params.Ly / 2), params.Lz)
        const EK_NORM = EAST_EKMAN_DEPTH * (1 - exp(-H_EAST / EAST_EKMAN_DEPTH))
        @inline ekman_shape(z) = EAST_EKMAN_SLAB ?
            (1 + tanh((z + EAST_EKMAN_DEPTH) / 2)) / (2 * EAST_EKMAN_DEPTH) - 1 / H_EAST :
            exp(z / EAST_EKMAN_DEPTH) / EK_NORM - 1 / H_EAST
        @inline u_east_ekman(j, k, grid, clock, fields) =
            τ_kinematic / f₀ * wind_ramp(clock.time) * wind_envelope(clock.time) * ekman_shape(znode(k, grid, Center()))
        @info @sprintf("East boundary: exterior u = Ekman profile, U_E = %.3f m^2/s (tau %.3f N/m^2), d = %.1f m, H = %.1f m; surface u_ext %.3f m/s, return %.4f m/s",
                       τ_kinematic / f₀, sweep_wind_stress, EAST_EKMAN_DEPTH, H_EAST,
                       τ_kinematic / f₀ * ekman_shape(0.0), -τ_kinematic / f₀ / H_EAST)
        sweep_wind_stress == 0 && @warn "east_ekman with no wind: the exterior u is 0, as without it"
        u_east = EAST_U_CLAMP ? NormalFlowBoundaryCondition(u_east_ekman; discrete_form=true) :
                 NormalFlowBoundaryCondition(u_east_ekman; scheme=east_radiation_u, discrete_form=true)
    else
        u_east = EAST_U_CLAMP ? NormalFlowBoundaryCondition(0) : NormalFlowBoundaryCondition(0; scheme=east_radiation_u)
    end
    EAST_U_CLAMP && @info "East boundary: u clamped to its exterior value (no radiation on u)"
    if EAST_U_GRADIENT
        @inline u_east_gradient(j, k, grid, clock, fields) = @inbounds fields.u[grid.Nx, j, k]
        u_east = NormalFlowBoundaryCondition(u_east_gradient; discrete_form=true)
        @info "East boundary: u zero gradient (copies the column at x = Lx - dx)"
    end

    # Exterior T/S on the inflow branch. Must vary with depth, or the deep
    # return flow imports surface properties and destroys the stratification at
    # the boundary. Discrete form (j, k, grid, clock, fields) — the only
    # function-valued exterior state exercised in Oceananigans' open-boundary
    # tests. NOTE: this uses the SOUTH profile, matching the interior water
    # mass. T_east_pwl / S_east_pwl above define a distinct offshore water mass
    # and are currently unused; swapping them in would impose a cross-shore
    # front, which is a deliberate experiment rather than a default.
    # Literals, not T_south_v1/S_south_v1: those are non-const globals, and a
    # kernel function that closes over one gets it boxed, which can trigger
    # InvalidIRError on GPU.
    @inline T_east_bc(j, k, grid, clock, fields) = T_south_pwl(znode(k, grid, Center()), 24.5378)
    @inline S_east_bc(j, k, grid, clock, fields) = S_south_pwl(znode(k, grid, Center()), 35.5830)

    T_east = EAST_TS_GRADIENT ? GradientBoundaryCondition(0) :
             ValueBoundaryCondition(T_east_bc; scheme=east_radiation, discrete_form=true)
    S_east = EAST_TS_GRADIENT ? GradientBoundaryCondition(0) :
             ValueBoundaryCondition(S_east_bc; scheme=east_radiation, discrete_form=true)
    EAST_TS_GRADIENT && @info "East boundary: T, S zero gradient"
    T_bcs = FieldBoundaryConditions(; east=T_east, Ty...)
    S_bcs = FieldBoundaryConditions(; east=S_east, Sy...)
    u_bcs = FieldBoundaryConditions(; immersed=immersed_drag_u, bottom=domain_bottom_drag, top=wind_bc_u,
        east=u_east, uy...)
    # v is tangential at the east boundary; with open_y it also carries the
    # south/north conditions.
    # EAST_V_RADIATION: radiate v at x = Lx toward the far field there, as the
    # north boundary does u (inflow pulled over 1 day, outflow free for 30 days).
    v_east_target = v∞(params.Lx, 0.0, 0.0, global_params)
    vx = EAST_V_RADIATION ?
         (east=ValueBoundaryCondition(v_east_target; scheme=ObliqueRadiation(inflow_timescale=1day, outflow_timescale=30days)),) :
         NamedTuple()
    EAST_V_RADIATION && @info @sprintf("East boundary: oblique radiation on v toward %.4f m/s", v_east_target)
    v_bcs = FieldBoundaryConditions(; immersed=immersed_drag_v, bottom=domain_bottom_drag, top=wind_bc_v, vx..., vy...)

    # Barotropic transport: exterior (U, η) = (0, 0). This is what holds the net
    # mass flux at zero. Omit it and the baroclinic mode radiates while the
    # barotropic mode reflects off a closed boundary — worse than either choice.
    #
    # EAST_ETA_GEO (open y): the exterior η must be the level the interior
    # actually sits at there. With open y the inflow jet is geostrophic, so η
    # rises by η_geo(Lx) = f v0 ∫ jet dx / g across the shelf (≈ 1.9 cm at
    # v0 = 0.05 with the 3-47 km Diamond jet, ∝ v0), and the run starts with
    # η = η_geo(x) everywhere. An exterior η of 0 then puts a step of
    # η_geo(Lx) at the east boundary that the south and north boundaries,
    # holding η_geo(Lx), do not share. η_geo(Lx) is constant along the
    # boundary, so (U, η) = (0, η_geo(Lx)) is still a zero-transport exterior.
    # A consistency fix only: in a 6-day test (v0 = 0.05, 1.3 km) it changed
    # little. The 0.3-0.4 m/s northward jet that grows along x = Lx in every
    # open-y run is baroclinic (isotherms pushed ~15 m down against the
    # boundary, a coastal-trapped signal the radiation condition partly
    # reflects); the east nudging strip (EAST_SPONGE_WIDTH) is what removes it.
    η_east = open_y && EAST_ETA_GEO ? η_geo(params.Lx) : 0.0
    η_east != 0 && @info @sprintf("East boundary: exterior η = η_geo(Lx) = %.4f m", η_east)
    U_bcs = FieldBoundaryConditions(ib_grid, (Face(), Center(), nothing);
        east=GravityWaveRadiationBoundaryCondition((0.0, η_east)))
else
    T_bcs = FieldBoundaryConditions(; Ty...)
    S_bcs = FieldBoundaryConditions(; Sy...)
    u_bcs = FieldBoundaryConditions(; immersed=immersed_drag_u, bottom=domain_bottom_drag, top=wind_bc_u, uy...)
    v_bcs = FieldBoundaryConditions(; immersed=immersed_drag_v, bottom=domain_bottom_drag, top=wind_bc_v, vy...)
    U_bcs = nothing
end

bcs = (; u=u_bcs, v=v_bcs, T=T_bcs, S=S_bcs)
isnothing(U_bcs) || (bcs = (; bcs..., U=U_bcs))
isnothing(V_bcs) || (bcs = (; bcs..., V=V_bcs))
@info "Boundary Conditions:" bcs

if is_coriolis
    coriolis = FPlane(latitude=35.2480)
else
    coriolis = nothing
end

# ═══════════════════════════════════════════════════════════════════════════
# Turbulence closure
# ═══════════════════════════════════════════════════════════════════════════
# Unused: see the closure assignment below.
# horizontal_closure = HorizontalScalarDiffusivity(ν=1e-3, κ=1e-3)

if closure_choice === :catke
    vertical_closure = CATKEVerticalDiffusivity()
    tracers = (:T, :S)
elseif closure_choice === :ribased
    vertical_closure = RiBasedVerticalDiffusivity()
    tracers = (:T, :S)
elseif closure_choice === :constant
    vertical_closure = VerticalScalarDiffusivity(ν=1e-4, κ=1e-5)
    tracers = (:T, :S)
else
    error("closure_choice must be :catke, :ribased or :constant; got $(closure_choice)")
end

# Vertical only unless NU4 > 0. Without it nothing but WENO damps the 2dx
# offshore noise in w (tools/offshore_waves.m: internal, peaked in the
# thermocline). Biharmonic damping rate nu4 k^4: nu4 = dx^4 / (1 day) e-folds
# 2dx in ~15 min and a 9 km eddy (2 pi Rd) in ~3 years at dx = 250 m.
closure = NU4 > 0 || KAPPA4 > 0 ? (vertical_closure, HorizontalScalarBiharmonicDiffusivity(ν=NU4, κ=KAPPA4)) :
                                 vertical_closure
if EAST_SPONGE_VISC > 0
    EAST_SPONGE_WIDTH > 0 || error("east_sponge_visc needs east_sponge_width > 0")
    const VISC_X0 = params.Lx - EAST_SPONGE_WIDTH
    const VISC_COS2 = EAST_SPONGE_SHAPE == "cos2"
    @inline function ν_east_strip(x, y, z, t)
        ξ = clamp((x - VISC_X0) / EAST_SPONGE_WIDTH, zero(x), one(x))
        return EAST_SPONGE_VISC * (VISC_COS2 ? sin(oftype(x, π / 2) * ξ)^2 : ξ)
    end
    # Oceananigans also evaluates ν without a clock, as ν(x, y, z) (the time
    # step's diffusive limit sums the closures' viscosities in a FunctionField
    # with clock = nothing): without this method that kernel failed to compile
    # on the GPU (MethodError, sponge_test run 8, 2026-12-15).
    @inline ν_east_strip(x, y, z) = ν_east_strip(x, y, z, zero(x))
    closure = ((closure isa Tuple ? closure : (closure,))..., HorizontalScalarDiffusivity(ν=ν_east_strip))
    @info @sprintf("East strip viscosity: 0 at x = %.1f km to %.0f m^2/s at Lx (%s)", VISC_X0 / 1e3, EAST_SPONGE_VISC, EAST_SPONGE_SHAPE)
end
@info "Closure ($(closure_choice)):" closure

# ═══════════════════════════════════════════════════════════════════════════
# Model
# ═══════════════════════════════════════════════════════════════════════════
# TEOS10 rather than the default LinearEquationOfState, whose alpha = 1.67e-4 is
# a ~10 C value; at this site's 24-26 C the true thermal expansion is 2.94e-4.
# It barely moves N^2 here (salinity dominates drho/dz) but gets the SIGN of any
# horizontal T contrast wrong.
if eos_choice === :teos10
    seawater_buoyancy = SeawaterBuoyancy(equation_of_state=TEOS10EquationOfState(reference_density=ρ₀))
elseif eos_choice === :linear
    seawater_buoyancy = SeawaterBuoyancy()
else
    error("eos_choice must be :teos10 or :linear; got $(eos_choice)")
end
@info "Equation of state ($(eos_choice)):" seawater_buoyancy

# Tracer advection: plain WENO, or bounded by the initial profile's range.
if BOUNDED_TRACERS
    zs_ = range(-params.Lz, 0, length=2001)
    T_range = extrema(T_south_pwl.(zs_, T_south_v1))
    S_lo, S_hi = extrema(S_south_pwl.(zs_, S_south_v1))
    if INNER_ON   # the blend is convex: its range is the union of the two water masses'
        T_range = (min(T_range[1], minimum(T_inner.(zs_))), max(T_range[2], maximum(T_inner.(zs_))))
        S_lo, S_hi = min(S_lo, minimum(S_inner.(zs_))), max(S_hi, maximum(S_inner.(zs_)))
    end
    S_range = (S_lo - abs(FRONT_DS), S_hi)                # the optional front only freshens
    # maximum_courant_number 0.45 (< 1/2): the limiter's guarantee holds for a
    # summed Courant number below it; above, it still limits, more weakly.
    tracer_advection = (T=STRAT_SCALE_T == 0 && !INNER_ON ? WENO(order=5) : WENO(order=5, bounds=T_range, maximum_courant_number=0.45),
                        S=STRAT_SCALE_S == 0 && FRONT_DS == 0 && !INNER_ON ? WENO(order=5) : WENO(order=5, bounds=S_range, maximum_courant_number=0.45))
    @info "Bounded tracer advection: T in $(round.(T_range, digits=3)) C, S in $(round.(S_range, digits=3)) psu"
else
    tracer_advection = WENO(order=5)
end

if CAPE_DYE
    CAPE_BATHY && open_y ||
        error("The cape dye experiment needs diamond or capeprofile bathymetry and open y boundaries.")
    # Label water supplied inshore of the jet edge. Start with zero dye in
    # the domain and zero in the offshore and downstream reservoirs.
    @inline dye_supply(x, z, t) = sigmoidal_s2(x)
    @inline dye_target(x, y, z, t) = dye_supply(x, z, t)
    Cy = (south=ValueBoundaryCondition(dye_supply; scheme=reservoir),
          north=ValueBoundaryCondition(0.0; scheme=reservoir))
    dye_bcs = open_east ? FieldBoundaryConditions(; east=ValueBoundaryCondition(0.0; scheme=reservoir), Cy...) :
                          FieldBoundaryConditions(; Cy...)          # wall: no dye flux
    dye_nudging = Relaxation(; rate=1 / global_params.τ_in, mask=inflow_mask, target=dye_target)
    bcs = (; bcs..., dye=dye_bcs)
    forcings = (; forcings..., dye=dye_nudging)
    tracers = (tracers..., :dye)
    dye_advection = WENO(order=5, bounds=(0.0, 1.0), maximum_courant_number=0.45)
    tracer_advection = BOUNDED_TRACERS ? (; tracer_advection..., dye=dye_advection) :
                       (T=tracer_advection, S=tracer_advection, dye=dye_advection)
end

model = HydrostaticFreeSurfaceModel(ib_grid;
    momentum_advection=WENO(order=5),
    tracer_advection=tracer_advection,
    free_surface=SplitExplicitFreeSurface(ib_grid; cfl=0.7),
    tracers=tracers,
    buoyancy=seawater_buoyancy,
    coriolis=coriolis,
    closure=closure,
    boundary_conditions=bcs,
    forcing=forcings
)

@info "" model

# Check for environment variable SWEEP_PICKUP or local checkpoint files
sweep_pickup_env = get(ENV, "SWEEP_PICKUP", "")
if !isempty(sweep_pickup_env) && isfile(sweep_pickup_env)
    pickup = sweep_pickup_env
    sim_runtime = 100days
    @info "Picking up from specified checkpoint: $(pickup). Setting runtime to 100 days."
else
    checkpoint_files = filter(f -> startswith(f, "checkpoint_") && endswith(f, ".jld2"), readdir("."))
    if !isempty(checkpoint_files)
        pickup = last(sort(checkpoint_files))
        sim_runtime = 100days
        @info "Found local checkpoint: $(pickup). Setting runtime to 100 days."
    else
        pickup = false
        sim_runtime = sweep_sim_days * days
        @info "No checkpoint found. Running $(sweep_sim_days)-day run."
    end
end
overwrite_files = (pickup === false)

# initial_Δt was 5 minutes with NO max_Δt cap. flow_over_shoals_hydrostatic.jl
# uses 1 minute and caps at 10 minutes. The unbalanced start plus a radiative
# east boundary makes the first few hundred steps the riskiest phase, and an
# uncapped wizard can walk Δt up while the barotropic substep count follows it.
#
# max_Δt MUST scale with Δh. The 10 min ceiling is a CFL number tuned at
# Δh = 500 m -- hydrostatic.jl says so outright: "only limited by the CFL and
# the time-step wizard's tuning" -- and advective CFL is u Δt / Δx. Frozen at
# 600 s it means:
#
#     Δh = 500 m, |u| = 0.3 m/s  ->  CFL = 0.36   (headroom)
#     Δh = 250 m, |u| = 0.3 m/s  ->  CFL = 0.72   (already past the target)
#
# so a 250 m run has far less reserve than its 500 m twin. Scaling holds the
# CFL ceiling fixed instead of the second count.
#
# This ceiling did NOT cause the R250_Zs15 blow-up -- res250_6.log shows Δt
# peaking at 305.8 s, never near 600 s, so the wizard was already CFL-limited
# well below the cap and this scaling would have changed nothing. It is kept
# because a resolution-blind CFL ceiling is wrong on its own terms in a sweep
# that varies Δx. The real cause was vertical: see min_change below.
max_Δt = 10minutes * (Δh / 500)

simulation = Simulation(model, Δt=1minutes, stop_time=sim_runtime)
# Schedule 5, not the default 10, and min_change 0.2, not the default 0.5.
#
# min_change is what killed R250_Zs15 at t = 0.497 d. Δz = Lz/Nz = 1 m while
# Δx = 250 m, an aspect ratio of 250:1, so |w|/Δz enters the advective CFL on
# equal terms with |u|/Δx even though w is ~250x smaller than u. From the log:
#
#   iter 200:  |w|=1.14e-3  ->  vertical share of the CFL budget = 35%
#   iter 225:  |w|=1.49e-2  ->  vertical share = 88%,  required Δt = 41 s
#
# The wizard had Δt = 168.2 s and needed 41 s. With min_change = 0.5 the most
# it could do was 84 s, then 42 s -- ten more iterations away, by which time w
# had grown again. It was chasing a runaway it could not catch. min_change =
# 0.2 lets one check cover that whole descent.
#
# min_change only binds when the wizard wants to cut by more than 2x, which a
# healthy run never does, so the finished R500 runs stay comparable.
#
# For context on whether that w is physics: u|dh/dx| = 0.25 * 0.00346 =
# 8.7e-4 m/s, which is the ambient w in the log. 1.49e-2 is 17x that, so the
# spike is grid-scale noise, not a resolved vertical velocity.
conjure_time_step_wizard!(simulation, IterationInterval(5),
    cfl=0.7, max_Δt=max_Δt, min_change=0.2)
@info @sprintf("Time step: initial 60 s, max %.0f s  (Δh = %.0f m -> CFL = %.2f at |u| = 0.3 m/s)",
    max_Δt, Δh, 0.3 * max_Δt / Δh)

# Drag limit on Δt (partial cells with drag). The bottom drag is explicit and
# acts on the bottom cell alone, damping it at C_d |u| / h_cell; on a thin
# partial cell that can outrun the advective Δt the wizard picks (the channel
# tests blew up this way, src/test_bottom_cells.jl). Cap Δt at
# 0.5 h_min / (C_d,max u_max) after each wizard step, h_min the thinnest
# fluid cell (MIN_FRAC Δz), u_max the domain's largest |u| or |v| (an upper
# bound on the bottom speed; AB2 is stable for damping rate x Δt < 1). The
# channel tests used 0.3; 0.5 keeps the rough members affordable (z0 = 2.5e-2
# at Δz = 1 m: ~28 s at |u| = 0.3 m/s).
if PARTIAL_CELLS && !FREE_SLIP
    h_min_cell = MIN_FRAC * Oceananigans.Grids.minimum_zspacing(grid, Center(), Center(), Center())
    Cd_max_cell = DRAG_PER_CELL ? (κᵛᵏ / log(h_min_cell / 2 / z₀))^2 : c_dz
    function drag_dt_limit!(sim)
        u, v = sim.model.velocities.u, sim.model.velocities.v
        umax = max(maximum(abs, u), maximum(abs, v), 1e-3)
        sim.Δt = min(sim.Δt, 0.5 * h_min_cell / (Cd_max_cell * umax))
        return nothing
    end
    simulation.callbacks[:drag_dt_limit] = Callback(drag_dt_limit!, IterationInterval(5))
    @info @sprintf("Drag limit on Δt: h_min %.3f m, C_d,max %.2e (Δt <= %.0f s at |u| = 0.3 m/s)",
                   h_min_cell, Cd_max_cell, 0.5 * h_min_cell / (Cd_max_cell * 0.3))
end

# Progress line: Oceanostics' TimedMessenger (iteration, % done, model time, Δt,
# wall time, wall time per step, max |u|,|v|,|w|, advective and diffusive CFL,
# max viscosity).
progress = TimedMessenger()
simulation.callbacks[:progress] = Callback(progress, TimeInterval(callback_interval))

# ═══════════════════════════════════════════════════════════════════════════
# Health check
# ═══════════════════════════════════════════════════════════════════════════
# Without this a blow-up surfaces as `InexactError: Int64(NaN)` from
# calculate_substeps, deep inside the free-surface substepping. That only says
# Δt had already become NaN — not which field failed, where, or when. This
# reports the offending field and the cross-shore column it first appears in.
# Checked every 10 iterations; the info line below prints once per model hour.
const health_last_print = Ref(-Inf)
function report_health(sim)
    m = sim.model
    flds = (u=m.velocities.u, v=m.velocities.v, w=m.velocities.w,
        T=m.tracers.T, S=m.tracers.S)
    bad = String[]
    for (name, f) in pairs(flds)
        colmax = Array(vec(maximum(abs, interior(f), dims=(2, 3))))
        if !all(isfinite, colmax)
            i = findfirst(!isfinite, colmax)
            xkm = round((i - 0.5) * params.Lx / params.Nx / 1e3, digits=1)
            push!(bad, string(name, " first at i=", i, " (x ≈ ", xkm, " km)"))
        end
    end
    if !isempty(bad)
        error(string("BLOW-UP, not a solver bug.",
            "\n  iteration = ", iteration(sim),
            ", t = ", round(time(sim) / 3600, digits=2), " h",
            ", Δt = ", round(sim.Δt, digits=1), " s",
            "\n  non-finite: ", join(bad, "; "),
            "\n  run_label = ", sweep_run_label,
            ", tau = ", sweep_wind_stress,
            ", Zs = ", sweep_Zs,
            ", Ls = ", sweep_shoal_length,
            ", Zsh = ", sweep_Zsh))
    end
    time(sim) - health_last_print[] < 3600 && return nothing
    health_last_print[] = time(sim)
    # Where w lives, and how the advective CFL budget splits. Δz = 1 m against
    # Δx = 250 m means |w|/Δz can dominate the CFL while |w| itself still looks
    # negligible next to |u| -- which is exactly how R250_Zs15 died, and the
    # old one-line health report could not show it. The columnwise reduction
    # is a GPU reduction plus an Nx-element transfer, so it is cheap.
    umax = maximum(abs, interior(m.velocities.u))
    vmax = maximum(abs, interior(m.velocities.v))
    wcol = Array(vec(maximum(abs, interior(m.velocities.w), dims=(2, 3))))
    wmax, iw = findmax(wcol)
    xw = (iw - 0.5) * params.Lx / params.Nx / 1e3

    tx = umax / Δh
    ty = vmax / Δh
    tz = wmax / (params.Lz / params.Nz)
    tot = tx + ty + tz

    # Co-located upper bound: the three maxima need not share a cell, so this
    # brackets the wizard's own measurement from above rather than matching it.
    @info @sprintf("health: iter %6d | t = %7.3f d | Δt = %6.1f s | max|u| = %.4f | max|v| = %.4f | max|w| = %.2e at x = %5.1f km | CFL <= %.2f (vert %2.0f%%)",
        iteration(sim), time(sim) / 86400, sim.Δt,
        umax, vmax, wmax, xw, sim.Δt * tot, 100 * tz / tot)
end
simulation.callbacks[:health] = Callback(report_health, IterationInterval(10))

u, v, w = model.velocities
T = model.tracers.T
S = model.tracers.S
# Oceanostics diagnostics, at cell centres:
#   Ro = ζ / f,  KE = (u² + v²) / 2,  PV = (f + ∇×u) ⋅ ∇b
b_op = Oceananigans.Models.buoyancy_operation(model)
Ro = @at (Center, Center, Center) RossbyNumber(model)
KE = KineticEnergy(model)
PV = @at (Center, Center, Center) ErtelPotentialVorticity(model, u, v, w, b_op, model.coriolis)

# Centered velocities for consistency
u_c = @at (Center, Center, Center) u
v_c = @at (Center, Center, Center) v
w_c = @at (Center, Center, Center) w

# Cross-correlations for EKE and Fluxes
# EKE = 0.5 * (⟨uu⟩ - ⟨u⟩² + ⟨vv⟩ - ⟨v⟩² + ⟨ww⟩ - ⟨w⟩²)  — computed in post-processing from tavg_fields
uu = Field(u_c * u_c)
vv = Field(v_c * v_c)
ww = Field(w_c * w_c)
uT = Field(u_c * T)
uS = Field(u_c * S)
vT = Field(v_c * T)
vS = Field(v_c * S)
wT = Field(w_c * T)
wS = Field(w_c * S)

# Reynolds stresses for the eddy energy budget (tools/energy_conversion.jl):
# shear production -<u'v'> dV/dx etc. (barotropic) against <w'b'> (baroclinic)
uv = Field(u_c * v_c)
uw = Field(u_c * w_c)
vw = Field(v_c * w_c)

# Buoyancy and its square for the eddy available potential energy
# (tools/paper/ps_energy_maps.m: EAPE = (<bb> - <b>^2) / (2 N0^2)); <T'T'> etc.
# are not saved, so without these only the mean-state APE can be computed.
# The model's own buoyancy (its equation of state, linear by default). Absent
# in runs before 2026-12-14.
b = Field(b_op)
bb = Field(b_op * b_op)

slice_fields = (; u_c, v_c, w_c, T, S, Ro, KE, PV)
tavg_fields = (; u_c, v_c, w_c, uu, vv, ww, uv, uw, vw, T, S, uT, uS, vT, vS, wT, wS, b, bb)

# (1) 2D snapshots (every 1 day)
# Surface XY slice (top layer)
simulation.output_writers[:surface_slice] = NetCDFWriter(model, slice_fields,
    filename="top_$(run_tag).nc",
    schedule=TimeInterval(snapshot_interval),
    indices=(:, :, params.Nz),
    overwrite_files=overwrite_files)

# Mid-y XZ slice (cross-shore transect at domain center)
simulation.output_writers[:midy_slice] = NetCDFWriter(model, slice_fields,
    filename="midy_$(run_tag).nc",
    schedule=TimeInterval(snapshot_interval),
    # Through the shoal's centre line (shoal_y0), not the domain centre: they
    # differ once shoal_y0 != Ly/2. Same index as before when they coincide.
    indices=(:, clamp(round(Int, params.Ny * sweep_shoal_y0 / params.Ly), 1, params.Ny), :),
    overwrite_files=overwrite_files)

# Mid-x YZ slice (along-shore transect at domain center)
simulation.output_writers[:midx_slice] = NetCDFWriter(model, slice_fields,
    filename="midx_$(run_tag).nc",
    schedule=TimeInterval(snapshot_interval),
    indices=(round(Int, params.Nx / 5), :, :),
    overwrite_files=overwrite_files)

# (3) 3D time averages. Match the flux and storage windows for the cape pilot.
averaging_interval = CAPE_DYE ? 5days : 10days
simulation.output_writers[:time_avg_3d] = NetCDFWriter(model, tavg_fields,
    filename="time_avg_3d_$(run_tag).nc",
    schedule=AveragedTimeInterval(averaging_interval, window=averaging_interval),
    overwrite_files=overwrite_files)

if CAPE_DYE
    include(joinpath(@__DIR__, "cape_dye_output.jl"))
    add_cape_dye_output!(simulation, JET_XS, params.Ls; overwrite_files, interval=averaging_interval)
end

# ── Save sweep metadata to a small NetCDF file for postprocessing ──────
using NCDatasets
NCDatasets.Dataset("sweep_metadata_$(run_tag).nc", "c") do ds
    ds.attrib["run_label"] = sweep_run_label
    ds.attrib["run_index"] = sweep_run_index
    ds.attrib["Zs"] = sweep_Zs
    ds.attrib["bathy"] = BATHY
    ds.attrib["jet_xs"] = JET_XS
    if CAPE_BATHY
        ds.attrib["tip_depth"] = DS_TIP_DEPTH
        ds.attrib["taper_length"] = DS_TAPER_LENGTH
        ds.attrib["shoreface_width"] = DS_SHOREFACE_WIDTH
        ds.attrib["break_distance"] = DS_BREAK_DISTANCE
        ds.attrib["cape_length"] = DS_CAPE_LENGTH
    end
    if BATHY == "capeprofile"
        ds.attrib["shoreface_L"] = CP_SHOREFACE_L
        ds.attrib["cape_angle"] = CP_CAPE_ANGLE
        ds.attrib["shoulder_length"] = CP_SHOULDER_LENGTH
        ds.attrib["shelf_profile"] = CP_SHELF_PROFILE
    end
    ds.attrib["shoal_length"] = CAPE_BATHY ?
        DS_CAPE_LENGTH + (sweep_crest_length > 0 ? sweep_crest_length : 17e3) :
        sweep_crest_length > 0 ?
        shoal_crest_start(sweep_Zs, sweep_Zsh, sweep_shelf_break_end, sweep_rise_mid, sweep_rise_width, sweep_h_deep) + sweep_crest_length :
        sweep_shoal_length                                # where the crest ENDS (derived if crest_length set)
    ds.attrib["crest_length"] = sweep_crest_length        # 0 = not declared; length = shoal_length - crest_start
    isnan(SWEEP_L_S) || (ds.attrib["L_s"] = SWEEP_L_S)     # shoal length from the ramp's centre
    ds.attrib["crest_start"] = CAPE_BATHY ? DS_CAPE_LENGTH :
        shoal_crest_start(sweep_Zs, sweep_Zsh, sweep_shelf_break_end, sweep_rise_mid, sweep_rise_width, sweep_h_deep)
    ds.attrib["Ly"] = sweep_Ly
    ds.attrib["shoal_y0"] = sweep_shoal_y0
    ds.attrib["sigma"] = sweep_sigma
    ds.attrib["shoal_start"] = sweep_shoal_start
    ds.attrib["shoal_inner_width"] = sweep_shoal_inner_width
    ds.attrib["Zsh"] = sweep_Zsh
    ds.attrib["shelf_break_end"] = sweep_shelf_break_end
    ds.attrib["rise_mid"] = CAPE_BATHY ? JET_XS : sweep_rise_mid   # the shelf break
    ds.attrib["rise_width"] = sweep_rise_width
    ds.attrib["h_deep"] = sweep_h_deep
    ds.attrib["Lz"] = sweep_Lz
    ds.attrib["dx"] = sweep_dx
    ds.attrib["wind_stress"] = sweep_wind_stress          # peak for pulsed/reversing
    ds.attrib["wind_mode"] = WIND_MODE_NAME
    ds.attrib["wind_period_days"] = WIND_PERIOD_DAYS
    ds.attrib["wind_duty"] = WIND_DUTY
    ds.attrib["wind_stress_mean"] = sweep_wind_stress * WIND_MEAN_FACTOR
    ds.attrib["front_ds"] = FRONT_DS
    ds.attrib["front_x"] = FRONT_X
    ds.attrib["front_width"] = FRONT_W
    ds.attrib["front_depth"] = FRONT_H
    ds.attrib["front_dt"] = FRONT_DT
    ds.attrib["front_tw"] = Int(FRONT_TW)
    ds.attrib["front_alpha"] = FRONT_ALPHA
    ds.attrib["front_beta"] = FRONT_BETA
    ds.attrib["inner_water"] = INNER_WATER
    ds.attrib["inner_sfrac"] = INNER_SFRAC
    ds.attrib["inner_tw"] = INNER_TW_REF
    ds.attrib["v0"] = sweep_v0
    ds.attrib["open_y"] = Int(open_y)
    ds.attrib["inflow_noise"] = INFLOW_NOISE
    ds.attrib["offshore_free_slip"] = Int(OFFSHORE_FREE_SLIP)
    # the bottom drag law, for diagnostics that need C_d (tools/ape_budget.m)
    ds.attrib["z0"] = SWEEP_Z0
    ds.attrib["free_slip"] = Int(FREE_SLIP)
    ds.attrib["drag_per_cell"] = Int(DRAG_PER_CELL)
    ds.attrib["nu4"] = NU4
    ds.attrib["kappa4"] = KAPPA4
    ds.attrib["partial_cells"] = Int(PARTIAL_CELLS)
    ds.attrib["min_frac"] = MIN_FRAC
    ds.attrib["outflow_sponge"] = Int(open_y && OUTFLOW_SPONGE)
    ds.attrib["outflow_sponge_v"] = Int(open_y && OUTFLOW_SPONGE && OUTFLOW_SPONGE_V)
    ds.attrib["outflow_sponge_hours"] = OUTFLOW_SPONGE_HOURS
    ds.attrib["north_ts_hours"] = NORTH_TS_HOURS
    ds.attrib["east_ekman"] = Int(open_east && EAST_EKMAN)
    ds.attrib["east_ekman_depth"] = EAST_EKMAN_DEPTH
    ds.attrib["east_u_clamp"] = Int(open_east && EAST_U_CLAMP)
    ds.attrib["east_ekman_slab"] = Int(open_east && EAST_EKMAN_SLAB)
    ds.attrib["east_u_gradient"] = Int(open_east && EAST_U_GRADIENT)
    ds.attrib["east_ts_gradient"] = Int(open_east && EAST_TS_GRADIENT)
    ds.attrib["gs_v"] = GS_V
    ds.attrib["gs_x"] = GS_X
    ds.attrib["gs_w"] = GS_W
    ds.attrib["east_eta_geo"] = Int(open_east && open_y && EAST_ETA_GEO)
    ds.attrib["open_east"] = Int(open_east)
    ds.attrib["inflow_tau_hours"] = INFLOW_TAU_HOURS
    ds.attrib["east_sponge_width"] = EAST_SPONGE_WIDTH
    ds.attrib["east_sponge_days"] = EAST_SPONGE_DAYS
    ds.attrib["east_sponge_u"] = Int(EAST_SPONGE_U)
    ds.attrib["east_sponge_v"] = Int(EAST_SPONGE_V)
    ds.attrib["east_sponge_shape"] = EAST_SPONGE_SHAPE
    ds.attrib["east_sponge_visc"] = EAST_SPONGE_VISC
    ds.attrib["east_sponge_nudge"] = Int(EAST_SPONGE_NUDGE)
    ds.attrib["east_u_inflow_days"] = EAST_U_INFLOW_DAYS
    ds.attrib["east_v_radiation"] = Int(open_east && EAST_V_RADIATION)
    # ape_wedge.m rebuilds the initial T/S profile (T_south_pwl/S_south_pwl)
    # as a fixed reference for g'_h, and the tail below the last breakpoint
    # depends on this. Absent in older files, which all ran with 0.
    ds.attrib["deep_strat_frac"] = DEEP_STRAT_FRAC
    ds.attrib["strat_scale_T"] = STRAT_SCALE_T
    ds.attrib["strat_scale_S"] = STRAT_SCALE_S
    ds.attrib["bounded_tracers"] = Int(BOUNDED_TRACERS)
    ds.attrib["cape_dye"] = Int(CAPE_DYE)
end

# initial conditions
if pickup === false
    @info "Setting initial conditions"
    if sigmoid_ic
        v_init = (x, y, z) -> v∞(x, z, 0, params)
    else
        v_init = v₀
    end

    if gradient_IC
        @inline α_lin(y) = clamp(y / global_params.Ly, 0.0, 1.0)
        @inline blend(a, b, α) = (1 - α) * a + α * b
        @inline Tᵢ(x, y, z) = blend(T_south_pwl(z, global_params.T_south_v1), T_north_pwl(z, global_params.T_north_v1), α_lin(y)) + T_front(x, z)
        @inline Sᵢ(x, y, z) = blend(S_south_pwl(z, global_params.S_south_v1), S_north_pwl(z, global_params.S_north_v1), α_lin(y)) + S_front(x, z)
    else
        @inline Tᵢ(x, y, z) = T_south_pwl(z, global_params.T_south_v1) + T_front(x, z) + T_mass(x, z)
        @inline Sᵢ(x, y, z) = S_south_pwl(z, global_params.S_south_v1) + S_front(x, z) + S_mass(x, z)
    end

    if closure_choice === :catke
        set!(model, u=0.0, v=v_init, T=Tᵢ, S=Sᵢ, e=1e-6)
        open_y && set!(model, η=(x, y, z) -> η_geo(x))   # start in balance with the boundary η
    else
        set!(model, u=0.0, v=v_init, T=Tᵢ, S=Sᵢ)
        open_y && set!(model, η=(x, y, z) -> η_geo(x))
    end
else
    @info "Skipping initial conditions setup — loading fields from checkpoint $(pickup)."
end

# run simulation
@info """
════════════════════════════════════════════════════════
 SWEEP SIMULATION: $(run_tag)
════════════════════════════════════════════════════════
 Run label:       $(sweep_run_label)
 Run index:       $(sweep_run_index)
 Runtime:         $(sim_runtime)
 Architecture:    $(arch)
 Domain:          $(params.Lx/1e3) x $(params.Ly/1e3) km x $(params.Lz) m
 Grid:            $(params.Nx) x $(params.Ny) x $(params.Nz)  (Δx = Δy = $(params.Lx/params.Nx) m, Δz = $(params.Lz/params.Nz) m)
 max_Δt:          $(max_Δt) s  (scaled from 600 s at Δh = 500 m)
 EOS:             $(eos_choice) (ρ_ref = $(ρ₀))
 east boundary:   $(open_east ? "radiative (NormalRadiation, target_transport=0)" : (EAST_SPONGE_WIDTH > 0 ? "wall + nudging strip" : "wall + 50 km sponge"))
 snapshot every:  $(snapshot_interval/3600) h  (inertial period 20.74 h)

 ── Sweep Parameters ──
 Zs (shoal_depth):$(sweep_Zs) m
 shoal_length:    $(sweep_shoal_length) m
 Zsh (shelf_depth):$(sweep_Zsh) m
 shelf_break_end: $(sweep_shelf_break_end) m
 rise_mid:        $(sweep_rise_mid) m  (shelf $(round((sweep_rise_mid - sweep_shelf_break_end)/1e3, digits=1)) km)
 wind_stress:     $(sweep_wind_stress) N/m^2
 v0:              $(sweep_v0) m/s

 ── Switches ──
 LES:             $(LES)
 mass_flux:       $(mass_flux)
 periodic_y:      $(periodic_y)   (open_y = $(open_y))
 outflow_sponge:  $(open_y && OUTFLOW_SPONGE)$(open_y && OUTFLOW_SPONGE ? (OUTFLOW_SPONGE_V ? " (u and v)" : " (u only: v free)") * ", $(OUTFLOW_SPONGE_HOURS) h" : "")
 gulf_stream:     $(GS_V == 0 ? "none" : "$(GS_V) m/s at $(GS_X / 1e3) km, width $(GS_W / 1e3) km")
 east_eta_geo:    $(open_east && open_y && EAST_ETA_GEO)
 east_sponge:     $(EAST_SPONGE_WIDTH > 0 ? "$(EAST_SPONGE_WIDTH / 1e3) km, $(EAST_SPONGE_NUDGE ? "" : "NO nudging, ")1/$(EAST_SPONGE_DAYS) d, $(EAST_SPONGE_SHAPE)$(EAST_SPONGE_U ? "" : ", u free")$(EAST_SPONGE_V ? "" : ", v free")$(EAST_SPONGE_VISC > 0 ? ", viscosity $(EAST_SPONGE_VISC) m^2/s" : "")" : "none")
 east_u_inflow:   $(EAST_U_INFLOW_DAYS) d
 east_ekman:      $(open_east && EAST_EKMAN ? "exterior u = Ekman profile, d = $(EAST_EKMAN_DEPTH) m" : "false (exterior u = 0)")
 east_v_radiation: $(open_east && EAST_V_RADIATION)
 east_u_clamp:    $(open_east && EAST_U_CLAMP)$(open_east && EAST_EKMAN_SLAB ? " (slab Ekman)" : "")
 east_gradient:   u $(open_east && EAST_U_GRADIENT), T/S $(open_east && EAST_TS_GRADIENT)
 gradient_IC:     $(gradient_IC)
 sigmoid_v_bc:    $(sigmoid_v_bc)
 sigmoid_ic:      $(sigmoid_ic)
 sigmoid_wind:    $(sigmoid_wind)
 is_coriolis:     $(is_coriolis)
 shoal_bath:      $(shoal_bath)
 open_east:       $(open_east)
════════════════════════════════════════════════════════
"""
run!(simulation, pickup=pickup)

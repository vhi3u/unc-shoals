"""
Diamond Shoals-shaped bathymetry, optionally with a land cape.

A separate bathymetry from dshoal_vn_param.jl, built from measurements of the
real shoal (MATLAB/shoal_stuff/diamond_shoals_geometry.m on GEBCO 2026; see
diamond_shoals_model_domain.m for the comparison figures). Selected in
flow_over_shoals_sweep.jl with SWEEP_BATHY = "diamond" (`bathy = "diamond"`
in a sweep table).

COORDINATES. x is cross-shore (the coast, or the cape's tip, is where the
shoal starts) and y along-shore, as in every run. The shoal runs out along x
from the cape tip at x = cape_length, centred on y = y0.

THE COAST.
  cape_length = 0   a straight coast at x = 0 (the domain wall), as in
                    dshoal_vn_param.jl.
  cape_length > 0   a land CAPE: the coast is x = 0 far from the shoal, and
                    within cape_length / tan(cape_angle) of y0 it comes out
                    at cape_angle to the y axis to a point at
                    (x, y) = (cape_length, y0). The shoal starts at that
                    point. At Cape Hatteras the shoal axis bisects a 90 degree
                    corner of the coast, so each coast makes 45 degrees with
                    it: cape_angle = 45.
                    Land is bottom = 0 (the whole column immersed).

THE BACKGROUND follows the distance d to the NEAREST coast, not x: a
shoreface ramp from -5 m at the coast to Zsh over ~shoreface_width, then the
flat shelf, then the shelf break at x = cape_length + break_distance (an
absolute x, the same everywhere along the coast). With a cape, the shelf is
therefore narrow at the tip (break_distance) and wide far from it
(cape_length + break_distance): Diamond Shoals' shelf is ~22 km wide along
the shoal and ~45 km wide north of Hatteras.

THE SHOAL, with s = x - cape_length the distance along it from the tip:
  crest target    Zs at s = 0, sloping linearly to tip_depth at
                  s = crest_length (Diamond Shoals: -1 to -3 m at the cape,
                  -13 m at the end; the model keeps every water column at
                  least 5 m deep)
  offshore end    a cosine ramp over taper_length (3 km: the real shoal stops
                  at the shelf break; dshoal_vn_param.jl's fixed 15 km cannot)
  inshore of tip  (cape only) the same ramp, so the shoal does not fill the
                  corners of the bay beside the cape
  along-shore     Gaussian, sigma (measured 4.6 km)
The shoal fills the background up to the crest target, as in
dshoal_vn_param.jl, so it never makes the bottom deeper.

Every water column is at least |h_coast| deep (default 5 m, as in
dshoal_vn_param.jl); h_coast is also the depth at the shoreline. The LES
(src/les_shoal.jl) scales it with the rest of the vertical.
"""

# ── helpers (GPU-safe scalar code) ──────────────────────────────────────

@inline ds_step(x, x0, w) = 0.5 * (1.0 + tanh((x - x0) / w))

# distance from (x, y) to the segment (ax, ay)-(bx, by)
@inline function ds_segment_distance(x, y, ax, ay, bx, by)
    dx, dy = bx - ax, by - ay
    t = clamp(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0.0, 1.0)
    return hypot(x - (ax + t * dx), y - (ay + t * dy))
end

# x of the coast at y (the land is x < coast_x)
@inline ds_coast_x(y, y0, cape_length, half_base) =
    cape_length <= 0 ? 0.0 : max(0.0, cape_length * (1.0 - abs(y - y0) / half_base))

# distance to the nearest coast, for a point in the water
@inline function ds_coast_distance(x, y, y0, cape_length, half_base)
    cape_length <= 0 && return x
    d_left  = ds_segment_distance(x, y, 0.0, y0 - half_base, cape_length, y0)
    d_right = ds_segment_distance(x, y, 0.0, y0 + half_base, cape_length, y0)
    # the straight coast x = 0 beyond the cape's base
    d_wall = abs(y - y0) >= half_base ? x : hypot(x, abs(y - y0) - half_base)
    return min(d_left, d_right, d_wall)
end

# shoreface: h_coast at the coast (exactly, at d = 0), Zsh by ~shoreface_width
@inline function ds_shoreface(d, Zsh, shoreface_width, h_coast)
    mid, w = 0.5 * shoreface_width, shoreface_width / 5.6
    s0 = ds_step(0.0, mid, w)
    s = (ds_step(d, mid, w) - s0) / (1.0 - s0)
    return h_coast + (Zsh - h_coast) * s
end

@inline function ds_background(x, y, y0, cape_length, half_base, Zsh, shoreface_width,
                               x_break, rise_width, h_deep, h_coast)
    d = ds_coast_distance(x, y, y0, cape_length, half_base)
    return ds_shoreface(d, Zsh, shoreface_width, h_coast) + (h_deep - Zsh) * ds_step(x, x_break, rise_width)
end

@inline function _ds_bottom(x, y, y0, cape_length, half_base, Zs, tip_depth, crest_length,
                            taper_length, sigma, Zsh, shoreface_width, x_break, rise_width, h_deep, h_coast)
    # land
    x < ds_coast_x(y, y0, cape_length, half_base) && return 0.0

    hw = ds_background(x, y, y0, cape_length, half_base, Zsh, shoreface_width, x_break, rise_width, h_deep, h_coast)

    s = x - cape_length                                  # along the shoal from the tip
    # crest target: Zs at the tip, tip_depth at the end, held under the taper
    frac = clamp(s / crest_length, 0.0, 1.0)
    target = Zs + (tip_depth - Zs) * frac

    # offshore taper beyond the crest; with a cape, the same taper inshore of
    # the tip (beside the cape, where the water is the bay, not the shoal)
    if s <= crest_length
        taper_off = 1.0
    elseif s >= crest_length + taper_length
        taper_off = 0.0
    else
        taper_off = 0.5 * (1.0 + cos(π * (s - crest_length) / taper_length))
    end
    if cape_length <= 0 || s >= 0.0
        taper_in = 1.0
    elseif s <= -taper_length
        taper_in = 0.0
    else
        taper_in = 0.5 * (1.0 + cos(π * s / taper_length))
    end

    gauss_y = exp(-((y - y0)^2) / (2 * sigma^2))
    potential = max(0.0, target - hw)
    return min(h_coast, hw + potential * taper_off * taper_in * gauss_y)
end

"""
    dshoal_diamond_bottom(Ly; kwargs...)

`bottom(x, y)` for GridFittedBottom. Keywords (defaults = GEBCO 2026
measurements of Diamond Shoals):

  Zs = -5.0               crest depth at the cape tip (model floor -5 m)
  tip_depth = -13.0       crest depth at the end of the crest
  crest_length = 17e3     length of the crest from the tip
  taper_length = 3e3      cosine ramp from the crest's end down to the shelf
  sigma = 4.6e3           along-shore Gaussian width
  Zsh = -24.0             shelf depth
  shoreface_width = 10e3  the coast-to-shelf ramp (-5 m to Zsh)
  break_distance = 22e3   shelf break, measured from the cape tip along x
  rise_width = 2e3        width of the break (tanh scale)
  h_deep = -50.0          depth offshore of the break (the domain floor)
  cape_length = 0.0       0: straight coast. > 0: a land cape this far out
  cape_angle = 45.0       angle of the cape's coasts to the y axis (degrees)
  h_coast = -5.0          depth at the shoreline, and the shallowest water anywhere
  shoal_y0 = Ly / 2       along-shore centre of the shoal (and the cape)
"""
function dshoal_diamond_bottom(Ly;
    Zs=-5.0, tip_depth=-13.0, crest_length=17e3, taper_length=3e3, sigma=4.6e3,
    Zsh=-24.0, shoreface_width=10e3, break_distance=22e3, rise_width=2e3, h_deep=-50.0,
    cape_length=0.0, cape_angle=45.0, h_coast=-5.0, shoal_y0=nothing)

    y0 = isnothing(shoal_y0) ? Ly / 2 : Float64(shoal_y0)
    cape_length = Float64(cape_length)
    half_base = cape_length > 0 ? cape_length / tand(cape_angle) : 1.0
    x_break = cape_length + break_distance

    cape_length > 0 && (y0 - half_base < 0 || y0 + half_base > Ly) &&
        error("the cape's base ($(2 * half_base / 1e3) km wide at y0 = $(y0 / 1e3) km) does not fit in Ly = $(Ly / 1e3) km")
    crest_length + taper_length > break_distance + 2 * rise_width &&
        @warn "the shoal's taper ends past the shelf break"

    bottom(x, y) = _ds_bottom(x, y, y0, cape_length, half_base, Float64(Zs), Float64(tip_depth),
                              Float64(crest_length), Float64(taper_length), Float64(sigma),
                              Float64(Zsh), Float64(shoreface_width), x_break, Float64(rise_width),
                              Float64(h_deep), Float64(h_coast))
    return bottom
end

"""
    diamond_shelf_break_x(; break_distance=22e3, cape_length=0.0)

Absolute x of the shelf break, for placing the inflow jet's offshore edge.
"""
diamond_shelf_break_x(; break_distance=22e3, cape_length=0.0) = cape_length + break_distance

# ═════════════════════════════════════════════════════════════════════════
# CAPE PROFILE bathymetry (SWEEP_BATHY = "capeprofile", 2026-12-07): the same
# cape and shoal, built so the land runs into the shelf with no step.
#
# Every y-transect is ONE offshore profile in x, starting at that transect's
# coast x_coast(y) (the cape: cape_length at y0, back to 0 at y0 +- half_base,
# half_base = cape_length / tan(cape_angle)):
#   shelf     Zsh (1 - exp(-xi / shoreface_L)), xi = x - x_coast(y): 0 m at the
#             coast, steepest there (the GEBCO shoreface; no minimum depth)
#   break     (h_deep - Zsh) (1 + tanh((x - x_break) / rise_width)) / 2, at
#             x_break = cape_length + break_distance
#   shoal     lifts the bottom toward the crest line, Gaussian across (sigma):
#             crest(s) = [Zs + (tip_depth - Zs) s / crest_length] (1 - exp(-s / shoulder_length))
#             for 0 <= s <= crest_length (s = x - cape_length), so the crest
#             leaves the point at 0 m and reaches Zs within ~shoulder_length;
#             cosine taper over taper_length beyond the crest, and over
#             taper_length inshore of the point; never deepens the bottom.
#             Zs = tip_depth = h_deep: no shoal (the cape-only twin).
# shelf_profile = "param" (2026-12-17; cape_length 0 only): the shelf and
# break are dshoal_vn_param.jl's instead (param_background_depth: -5 to -7 m
# coastal ramp over 0-5 km, the slope to Zsh by shelf_break_end, the break a
# tanh at x_break = break_distance of half-width rise_width, the same form as
# here), with this shoal on top: the old reference domain (SR_Zs5_Ls40k_v010)
# with the new shoal.
# shelf_profile = "tanh" (2026-12-18): Zsh tanh(xi / shoreface_L), 0 m at the
# coast and steepest there, within 0.5 % of Zsh by 3 shoreface_L, then the
# flat shelf and the same tanh break: the old reference's shelf (flat to the
# break) without its -5 m coastal cap.
# shelf_profile = "step" (2026-12-18): the coastal ramp a tanh STEP from 0 m
# at the coast to Zsh, ds_shoreface with shoreface_L as its full width
# (centre shoreface_L / 2, half-width shoreface_L / 5.6): a shallow lip at
# the coast, the steepest drop mid-ramp, flat into the shelf, like the old
# reference's ramp (-5 to -7 m, then down to Zsh by 12 km) but from 0 m.
# Defaults: least-squares fit to GEBCO with the crest and coast at 0 m
# (tools/hatteras_ideal_3d.m; rms 4.0 m over the real shelf). cape_angle is
# the coasts' angle to the y axis (34 deg = 56 deg to the shoal axis; the
# "diamond" bathymetry used 45).
# ═════════════════════════════════════════════════════════════════════════

@inline function _cp_bottom(x, y, y0, cape_length, half_base, Zs, tip_depth, crest_length, shoulder_length,
                            taper_length, sigma, Zsh, shoreface_L, x_break, rise_width, h_deep, shoal,
                            param_shelf=false, shelf_break_end=12e3, tanh_shelf=false, step_shelf=false)
    xc = ds_coast_x(y, y0, cape_length, half_base)
    xi = x - xc
    xi < 0 && return 0.0                                  # land

    zb = param_shelf ? param_background_depth(x, Zsh, shelf_break_end, x_break, rise_width, h_deep) :
         tanh_shelf ? Zsh * tanh(xi / shoreface_L) + (h_deep - Zsh) * ds_step(x, x_break, rise_width) :
         step_shelf ? ds_shoreface(xi, Zsh, shoreface_L, 0.0) + (h_deep - Zsh) * ds_step(x, x_break, rise_width) :
         Zsh * (1 - exp(-xi / shoreface_L)) + (h_deep - Zsh) * ds_step(x, x_break, rise_width)
    shoal || return zb

    s = x - cape_length
    sc = clamp(s, 0.0, crest_length)
    crest = (Zs + (tip_depth - Zs) * sc / crest_length) * (1 - exp(-max(s, 0.0) / shoulder_length))
    t = if s > crest_length
        u = min((s - crest_length) / taper_length, 1.0)
        0.5 * (1 + cos(π * u))
    elseif s < 0
        u = min(-s / taper_length, 1.0)
        0.5 * (1 + cos(π * u))
    else
        1.0
    end
    return zb + max(0.0, crest - zb) * t * exp(-((y - y0)^2) / (2 * sigma^2))
end

"""
    dshoal_capeprofile_bottom(Ly; kwargs...)

`bottom(x, y)` for the "capeprofile" bathymetry (see the block above). Keywords:

  Zs = 0.0                crest depth just off the cape point (reached over ~shoulder_length)
  tip_depth = -14.8       crest depth at the end of the crest
  crest_length = 17e3     length of the crest from the point
  shoulder_length = 1e3   e-folding length of the crest's drop from 0 m at the point
  taper_length = 5.6e3    cosine taper beyond the crest (and inshore of the point)
  sigma = 4.4e3           along-shore Gaussian width
  Zsh = -26.3             shelf depth far from the coast
  shoreface_L = 4.7e3     shoreface e-folding distance (along x, from each coast)
  break_distance = 21.7e3 shelf break centre, from the cape point
  rise_width = 5.7e3      tanh half-width of the break
  h_deep = -50.0          below the break (the domain floor)
  cape_length = 25e3      how far the cape's point stands out from x = 0
  cape_angle = 34.0       the coasts' angle to the y axis (deg)
  shoal_y0 = Ly / 2       along-shore centre of the shoal and the cape
  shelf_profile = "capeprofile"   or "param": dshoal_vn_param.jl's shelf (needs cape_length = 0);
                  or "tanh": Zsh tanh(xi / shoreface_L) from 0 m at the coast;
                  or "step": a tanh step from 0 m to Zsh over shoreface_L
  shelf_break_end = 12e3  "param" shelf: where the inner slope reaches Zsh
"""
function dshoal_capeprofile_bottom(Ly;
    Zs=0.0, tip_depth=-14.8, crest_length=17e3, shoulder_length=1e3, taper_length=5.6e3, sigma=4.4e3,
    Zsh=-26.3, shoreface_L=4.7e3, break_distance=21.7e3, rise_width=5.7e3, h_deep=-50.0,
    cape_length=25e3, cape_angle=34.0, shoal_y0=nothing, shelf_profile="capeprofile", shelf_break_end=12e3)

    y0 = isnothing(shoal_y0) ? Ly / 2 : Float64(shoal_y0)
    cape_length = Float64(cape_length)
    half_base = cape_length > 0 ? cape_length / tand(cape_angle) : 1.0
    x_break = cape_length + break_distance
    shoal = !(Zs <= h_deep && tip_depth <= h_deep)
    shelf_profile in ("capeprofile", "param", "tanh", "step") || error("shelf_profile must be capeprofile, param, tanh or step, got $shelf_profile")
    param_shelf = shelf_profile == "param"
    tanh_shelf = shelf_profile == "tanh"
    step_shelf = shelf_profile == "step"
    param_shelf && cape_length > 0 && error("shelf_profile = param needs cape_length = 0")

    cape_length > 0 && (y0 - half_base < 0 || y0 + half_base > Ly) &&
        error("the cape's base ($(round(2 * half_base / 1e3, digits=1)) km wide at y0 = $(y0 / 1e3) km) does not fit in Ly = $(Ly / 1e3) km")
    shoal && crest_length + taper_length > break_distance + 2 * rise_width &&
        @warn "the shoal's taper ends past the shelf break"

    bottom(x, y) = _cp_bottom(x, y, y0, cape_length, half_base, Float64(Zs), Float64(tip_depth),
                              Float64(crest_length), Float64(shoulder_length), Float64(taper_length),
                              Float64(sigma), Float64(Zsh), Float64(shoreface_L), x_break,
                              Float64(rise_width), Float64(h_deep), shoal, param_shelf, Float64(shelf_break_end), tanh_shelf, step_shelf)
    return bottom
end

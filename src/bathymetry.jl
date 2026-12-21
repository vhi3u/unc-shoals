# ═══════════════════════════════════════════════════════════════════════════
# bathymetry.jl -- the model's bottom: a shelf (coastal ramp, flat shelf, shelf
# break) with a shoal on it, and an optional land cape.
#
#   z_shelf(x) = Zsh R(x) + (h_deep - Zsh) S(x; x_break, rise_width)
#   z_b(x, y)  = z_shelf + max(0, crest - z_shelf) T(x) exp(-(y - y0)^2 / 2 sigma^2)
#
#   S(x; x0, w) = [1 + tanh((x - x0) / w)] / 2
#   R(x)   the coastal ramp: S centred at ramp_width / 2 with half-width
#          ramp_width / 5.6, rescaled to be exactly 0 at the coast
#   crest  Zs (1 - exp(-x / shoulder_length)): flat at Zs past the first ~2 km
#   T(x)   1 along the crest, then a half cosine to 0 over the last
#          taper_length of the shoal
#
# L_s is the shoal's length from the ramp's centre to the end of its taper.
# x is measured from the cape's point for the shoal and the break, and from the
# local coast for the ramp; with cape_length = 0 the coast is x = 0.
#
# tools/capeprofile_bottom.m is the same formula for the figures (its
# crest_length = ramp_width / 2 + L_s - taper_length): change both together.
# GPU-safe: scalar arithmetic only.
# ═══════════════════════════════════════════════════════════════════════════

@inline tanh_step(x, x0, w) = 0.5 * (1.0 + tanh((x - x0) / w))

# x of the coast at y: a triangular cape centred at y0 (the land is x < coast_x)
@inline coast_x(y, y0, cape_length, half_base) =
    cape_length <= 0 ? 0.0 : max(0.0, cape_length * (1.0 - abs(y - y0) / half_base))

@inline function coastal_ramp(d, Zsh, ramp_width)
    mid, w = 0.5 * ramp_width, ramp_width / 5.6
    s0 = tanh_step(0.0, mid, w)
    return Zsh * ((tanh_step(d, mid, w) - s0) / (1.0 - s0))
end

@inline function shoal_taper(s, crest_end, taper_length)
    d = s > crest_end ? s - crest_end : max(-s, 0.0)      # beyond the crest, or inshore of a cape's point
    return 0.5 * (1 + cos(π * min(d / taper_length, 1.0)))
end

"""
    shoal_bottom(; Zs, L_s, Zsh, h_deep, ramp_width, break_distance, rise_width,
                   taper_length, shoulder_length, sigma, y0, cape_length = 0, cape_angle = 34)

`bottom(x, y)` (m, negative down; 0 on land). Lengths in m; `break_distance` is
from the coast, or from the cape's point; `cape_angle` (deg) is the cape's
coasts to the y axis. `Zs = h_deep` gives the same shelf without a shoal.
"""
function shoal_bottom(; Zs, L_s, Zsh, h_deep, ramp_width, break_distance, rise_width,
                        taper_length, shoulder_length, sigma, y0, cape_length=0.0, cape_angle=34.0)
    crest_end = ramp_width / 2 + L_s - taper_length
    crest_end > 0 || error("L_s = $(L_s) m leaves no crest (taper_length $(taper_length) m)")
    half_base = cape_length / tand(cape_angle)
    x_break = cape_length + break_distance
    Zs > h_deep && crest_end + taper_length > break_distance + 2 * rise_width &&
        @warn "the shoal ends past the shelf break"

    @inline function bottom(x, y)
        d = x - coast_x(y, y0, cape_length, half_base)
        d < 0 && return 0.0                                # land
        z_shelf = coastal_ramp(d, Zsh, ramp_width) + (h_deep - Zsh) * tanh_step(x, x_break, rise_width)
        s = x - cape_length
        crest = Zs * (1 - exp(-max(s, 0.0) / shoulder_length))
        return z_shelf + max(0.0, crest - z_shelf) * shoal_taper(s, crest_end, taper_length) *
                         exp(-((y - y0)^2) / (2 * sigma^2))
    end
    return bottom
end

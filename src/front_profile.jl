"""
Cross-shelf front and the thermal-wind flow that balances it.

Pure scalar functions (GPU-safe, no Oceananigans), so the model and
tools/test_front_thermal_wind.jl use exactly the same code.

THE FRONT. An anomaly confined inshore of x = X, a tanh of half-width W,
surface-trapped with e-folding depth H (or full depth when H = 0):
    T'(x, z) = -ΔT xshape(x) G(z)        ΔT > 0: inshore COLDER
    S'(x, z) = -ΔS xshape(x) G(z)        ΔS > 0: inshore FRESHER
    xshape(x) = (1 - tanh((x - X) / W)) / 2,   G(z) = exp(z / H)
With b = g (α T - β S) linearized about the surface water mass,
    b'(x, z) = g Γ xshape(x) G(z),      Γ = β ΔS - α ΔT.

THERMAL WIND (needs H > 0). f ∂v/∂z = ∂b/∂x, with v → 0 at depth:
    v_tw(x, z) = (g / f) Γ xshape'(x) H exp(z / H)
Its column transport over depth h, and the surface elevation that holds
it in geostrophic balance (g ∂η/∂x = f v_tw(x, 0)):
    V_tw(x, h) = (g / f) Γ xshape'(x) H² (1 - exp(-h / H))
    η_tw(x)    = H Γ xshape(x)

SIGN, with the coast at x = 0 (west) and f > 0. xshape' < 0, so
    ΔT > 0 (warm offshore, Gulf Stream side)  → Γ < 0 → v_tw > 0, northward
    ΔS > 0 (fresh inshore, buoyant coastal current) → Γ > 0 → v_tw < 0, southward
"""

@inline front_xshape(x, X, W) = 0.5 * (1 - tanh((x - X) / W))
@inline front_dxshape(x, X, W) = -0.5 / W * sech((x - X) / W)^2
@inline front_zshape(z, H) = ifelse(H > 0, exp(z / max(H, 1e-6)), one(z))

# Γ = β ΔS - α ΔT: b' = g Γ xshape G
@inline front_gamma(ΔT, ΔS, α, β) = β * ΔS - α * ΔT

@inline front_tw_v(x, z, X, W, H, Γ, g, f) = g / f * Γ * front_dxshape(x, X, W) * H * exp(z / H)
@inline front_tw_V(x, h, X, W, H, Γ, g, f) = g / f * Γ * front_dxshape(x, X, W) * H^2 * (1 - exp(-h / H))
@inline front_tw_η(x, X, W, H, Γ) = H * Γ * front_xshape(x, X, W)
